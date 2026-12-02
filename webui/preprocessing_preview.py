"""Interactive preprocessing and augmentation preview service for the web UI."""

from __future__ import annotations

import threading
from collections.abc import Mapping
from dataclasses     import asdict
from pathlib         import Path
from typing          import Any

import numpy as np

from configuration.data.general      import AugmentationConfig, DatasetConfig, PhysicsConfig
from configuration.shared            import IoNames
from pipelines.dataset.augmentation  import Augmentation
from pipelines.dataset.parquet_store import ParquetEventReader
from pipelines.shared.store_geometry import CacheGeometryStamp
from webui.project_paths             import ProjectPaths
from webui.server_logger             import ServerLogger
from webui.subprocess_runner         import SubprocessRunner


class PreprocessingPreview:
    """Applies interactive readout physics and augmentation stages to cached raw events."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes preview caches, geometry arrays, and loader status.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths  = paths
        self.logger = logger
        self.runner = SubprocessRunner(paths, logger)
        self.lock   = threading.Lock()

        self.loaded = False
        self.status : dict[str, str] = {"state": "idle", "stage": "", "error": ""}

        self.geometry     : np.ndarray | None = None
        self.light_matrix : np.ndarray | None = None
        self.octant_base  : np.ndarray | None = None
        self.octant_signs : np.ndarray | None = None
        self.octant_gt    : np.ndarray | None = None
        self.octant_tags  : np.ndarray | None = None
        self.bounds_min   : list[float]       = [0.0, 0.0, 0.0]
        self.bounds_max   : list[float]       = [0.0, 0.0, 0.0]

    def _set_stage(self, stage: str) -> None:
        """Updates the current background loading stage under the state lock."""
        with self.lock:
            self.status["stage"] = stage

    def _load_arrays(self, cache: Path) -> None:
        """Loads Parquet octant metadata and the raw-light NPZ archive into memory.

        Args:
            cache : Path to the raw-light cache NPZ file.
        """
        reader = ParquetEventReader(DatasetConfig().data.parquet_store_dir).load_store()
        frame  = reader.octant_frame

        with np.load(cache, allow_pickle=False) as archive:
            CacheGeometryStamp.require(archive, cache, reader.geometry_fingerprint)
            geometry = archive["geometry_positions"].astype(np.float32)
            light    = archive["light_matrix"]

        with self.lock:
            self.geometry     = geometry
            self.light_matrix = light
            self.octant_base  = frame["base_event_id"].values.astype(np.int64)
            self.octant_signs = frame[["sign_x", "sign_y", "sign_z"]].values.astype(np.float32)
            self.octant_gt    = frame[["target_x", "target_y", "target_z"]].values.astype(np.float32)
            self.octant_tags  = frame["octant"].values.astype(str)
            self.bounds_min   = self.octant_gt.min(axis=0).tolist()
            self.bounds_max   = self.octant_gt.max(axis=0).tolist()

    def _load_worker(self) -> None:
        """Background worker that materializes and loads the raw-light preview arrays."""
        try:
            cache = self.paths.explorer_cache_dir / IoNames.raw_light_cache_file
            if not cache.is_file():
                self._set_stage("building the raw-light cache")
                self.runner.spawn(self.paths.main_dir / IoNames.raw_light_script, [], IoNames.raw_light_export_log, cache)

            self._set_stage("loading caches")
            self._load_arrays(cache)

            with self.lock:
                self.loaded = True
                self.status = {"state": "ready", "stage": "ready", "error": ""}

            assert self.octant_gt is not None
            self.logger.ok(f"preprocessing preview ready: {self.octant_gt.shape[0]} octant events")
        except Exception as error:
            with self.lock:
                self.loaded = False
                self.status = {"state": "error", "stage": "", "error": str(error)}

            self.logger.error(f"preprocessing preview load failed: {error}")

    def start_load(self) -> dict[str, Any]:
        """Triggers asynchronous loading of the raw-light preview cache if needed."""
        with self.lock:
            if self.status["state"] == "loading":
                return {"ok": False, "error": "already loading the raw-light source"}
            if self.loaded:
                return {"ok": True}
            self.status = {"state": "loading", "stage": "preparing", "error": ""}

        threading.Thread(target=self._load_worker, daemon=True).start()
        return {"ok": True}

    def load_status(self) -> dict[str, Any]:
        """Returns the current preview loader status and defaults once ready."""
        with self.lock:
            payload : dict[str, Any] = dict(self.status)
            if payload["state"] == "ready":
                payload["defaults"] = self.defaults()
        return payload

    def events(self) -> dict[str, Any]:
        """Returns the loaded octant vertex positions, spatial bounds, and defaults."""
        with self.lock:
            if not self.loaded:
                return {"ok": False, "error": "preview source not loaded"}
            assert self.octant_gt is not None and self.geometry is not None
            return {
                "ok"           : True,
                "count"        : int(self.octant_gt.shape[0]),
                "gt"           : self.octant_gt.tolist(),
                "bounds_min"   : self.bounds_min,
                "bounds_max"   : self.bounds_max,
                "detector_min" : self.geometry.min(axis=0).tolist(),
                "detector_max" : self.geometry.max(axis=0).tolist(),
                "defaults"     : self.defaults(),
            }

    def defaults(self) -> dict[str, Any]:
        """Returns default scaling, efficiency, and augmentation parameter dictionaries."""
        physics = PhysicsConfig()
        return {
            "scaling"      : {"scale_factor": physics.scale_factor},
            "efficiency"   : {"detection_efficiency": physics.detection_efficiency, "efficiency_seed": physics.efficiency_seed},
            "augmentation" : asdict(AugmentationConfig()),
        }

    def _scaled(self, raw_row: np.ndarray, scaling: Mapping[str, Any]) -> np.ndarray:
        """Applies multiplicative light scaling and non-negative integer rounding."""
        scale = float(scaling["scale_factor"])
        return np.maximum(np.round(np.asarray(raw_row, dtype=np.float64) * scale), 0.0)

    def _detected(self, scaled: np.ndarray, base_event_id: int, efficiency: Mapping[str, Any]) -> np.ndarray:
        """Samples binomial photon detection counts seeded by base event identifier."""
        generator = np.random.default_rng(int(efficiency["efficiency_seed"]) + int(base_event_id))
        counts    = np.asarray(scaled, dtype=np.int64)
        return generator.binomial(counts, float(efficiency["detection_efficiency"])).astype(np.float64)

    def _augmentation_config(self, augmentation: Mapping[str, Any]) -> AugmentationConfig:
        """Constructs an AugmentationConfig dataclass from a JSON request mapping.

        Args:
            augmentation : Mapping of augmentation field names to requested values.

        Returns:
            Populated AugmentationConfig instance.
        """
        return AugmentationConfig(
            enabled                         = bool(augmentation["enabled"]),
            seed                            = int(augmentation["seed"]),
            sensor_dropout_enabled          = bool(augmentation["sensor_dropout_enabled"]),
            sensor_dropout_probability      = float(augmentation["sensor_dropout_probability"]),
            spurious_activation_enabled     = bool(augmentation["spurious_activation_enabled"]),
            spurious_activation_probability = float(augmentation["spurious_activation_probability"]),
            spurious_activation_max_light   = float(augmentation["spurious_activation_max_light"]),
            light_noise_enabled             = bool(augmentation["light_noise_enabled"]),
            light_noise_sigma               = float(augmentation["light_noise_sigma"]),
            light_noise_mode                = str(augmentation["light_noise_mode"]),
            photon_thinning_enabled         = bool(augmentation["photon_thinning_enabled"]),
            photon_thinning_survival        = float(augmentation["photon_thinning_survival"]),
            gain_jitter_enabled             = bool(augmentation["gain_jitter_enabled"]),
            gain_jitter_sigma               = float(augmentation["gain_jitter_sigma"]),
        )

    def _augmented(self, detected: np.ndarray, index: int, augmentation: Mapping[str, Any]) -> np.ndarray:
        """Applies configured sensor augmentations to detected photon counts."""
        config = self._augmentation_config(augmentation)
        if not config.enabled:
            return np.asarray(detected, dtype=np.float64)

        engine    = Augmentation(config)
        generator = np.random.default_rng(config.seed + int(index))
        counts    = engine.apply_to_counts(np.asarray(detected, dtype=np.float32), generator)
        light     = engine.apply_to_light(counts, generator)
        return light.astype(np.float64)

    def _stage_payload(self, name: str, positions: np.ndarray, light: np.ndarray) -> dict[str, Any]:
        """Serializes active sensor positions, intensities, and totals for one stage.

        Args:
            name      : Stage identifier string.
            positions : Full detector sensor coordinate array.
            light     : Per-sensor light values for the stage.

        Returns:
            Stage summary dictionary containing active coordinates and light values.
        """
        light  = np.asarray(light, dtype=np.float64)
        active = np.nonzero(light > 0.0)[0]
        pos    = positions[active].astype(np.float32)
        lit    = light[active].astype(np.float32)

        return {
            "name"        : name,
            "positions"   : pos.tolist(),
            "light"       : lit.tolist(),
            "n_active"    : int(active.size),
            "total_light" : float(lit.sum()),
        }

    def _stages(self, positions: np.ndarray, raw_row: np.ndarray, base_event_id: int, index: int, config: Mapping[str, Any]) -> list[dict[str, Any]]:
        """Executes raw, scaled, detected, and augmented stages for one event.

        Args:
            positions     : Octant-reflected sensor positions array.
            raw_row       : Raw simulated light vector for the base event.
            base_event_id : Base event identifier used for detection seeding.
            index         : Octant event index used for augmentation seeding.
            config        : Nested parameter mapping for scaling, efficiency, and augmentation.

        Returns:
            Ordered list of four stage payload dictionaries.
        """
        scaled    = self._scaled(raw_row, config["scaling"])
        detected  = self._detected(scaled, base_event_id, config["efficiency"])
        augmented = self._augmented(detected, index, config["augmentation"])

        return [
            self._stage_payload("raw",       positions, raw_row),
            self._stage_payload("scaled",    positions, scaled),
            self._stage_payload("detected",  positions, detected),
            self._stage_payload("augmented", positions, augmented),
        ]

    def preview(self, index: int, config: Mapping[str, Any]) -> dict[str, Any]:
        """Computes all preprocessing stages for an octant event under the supplied settings.

        Args:
            index  : Zero-based octant event index.
            config : Parameter mapping containing scaling, efficiency, and augmentation sections.

        Returns:
            Preview payload containing ground truth, bounding box, and per-stage active sensors.
        """
        with self.lock:
            if not self.loaded:
                return {"ok": False, "error": "preview source not loaded"}

        assert self.octant_base is not None and self.octant_signs is not None and self.geometry is not None and self.light_matrix is not None and self.octant_tags is not None and self.octant_gt is not None

        if index < 0 or index >= self.octant_base.shape[0]:
            return {"ok": False, "error": f"index {index} out of range [0, {self.octant_base.shape[0]})"}

        base_event_id = int(self.octant_base[index])
        signs         = self.octant_signs[index]
        positions     = self.geometry * signs[None, :]
        raw_row       = self.light_matrix[base_event_id].astype(np.float64)

        stages = self._stages(positions, raw_row, base_event_id, index, config)

        active     = np.nonzero(raw_row > 0.0)[0]
        framed     = positions[active] if active.size else positions
        bounds_min = framed.min(axis=0).astype(np.float32).tolist()
        bounds_max = framed.max(axis=0).astype(np.float32).tolist()

        return {
            "ok"            : True,
            "index"         : index,
            "base_event_id" : base_event_id,
            "octant"        : str(self.octant_tags[index]),
            "gt"            : self.octant_gt[index].tolist(),
            "stages"        : stages,
            "bounds_min"    : bounds_min,
            "bounds_max"    : bounds_max,
        }
