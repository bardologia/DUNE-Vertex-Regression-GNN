"""Event explorer cache management and per-event query service for the web UI."""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from datetime        import datetime
from pathlib         import Path
from typing          import Any

import numpy as np

from configuration.data.general      import DatasetConfig
from configuration.shared            import IoNames
from configuration.webui.general     import EventExplorerSettings
from pipelines.dataset.parquet_store import ParquetEventReader
from pipelines.shared.store_geometry import CacheGeometryStamp, StoreGeometryRecord
from webui.project_paths             import ProjectPaths
from webui.server_logger             import ServerLogger
from webui.subprocess_runner         import SubprocessRunner


class EventExplorer:
    """Loads cached dataset and prediction archives and serves event payloads to the UI."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes the event explorer state, lock, and export runner.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths  = paths
        self.logger = logger
        self.runner = SubprocessRunner(paths, logger)
        self.lock   = threading.Lock()
        self.loaded : dict[str, Any] | None = None
        self.status : dict[str, Any]        = {"state": "idle", "kind": None, "name": None, "split": None, "stage": "", "error": ""}

    def _model_name(self, run_directory: Path) -> str:
        """Reads the model architecture name recorded in a run's resolved configuration."""
        config_path = run_directory / IoNames.metadata_dir / IoNames.resolved_config_file
        return str(json.loads(config_path.read_text(encoding="utf-8"))["model_name"])

    def _list_runs(self) -> list[dict[str, Any]]:
        """Lists completed runs with checkpoints and reports which splits are cached."""
        if not self.paths.runs_dir.is_dir():
            return []

        runs : list[dict[str, Any]] = []
        for directory in sorted(self.paths.runs_dir.iterdir(), key=lambda entry: entry.stat().st_mtime, reverse=True):
            if not directory.is_dir():
                continue
            if not (directory / IoNames.checkpoints_dir / IoNames.best_model_file).is_file():
                continue
            if not (directory / IoNames.metadata_dir / IoNames.resolved_config_file).is_file():
                continue

            cached = [split for split in EventExplorerSettings.splits if (directory / IoNames.analysis_dir / split / IoNames.event_explorer_cache_file).is_file()]
            runs.append({"run": directory.name, "model": self._model_name(directory), "cached": cached})

        return runs

    def list_sources(self) -> dict[str, Any]:
        """Lists all available dataset and run sources along with their cache status."""
        datasets : list[dict[str, Any]] = []
        for dataset in EventExplorerSettings.datasets:
            cached = (self.paths.explorer_cache_dir / f"{dataset['name']}{IoNames.npz_suffix}").is_file()
            datasets.append({"name": dataset["name"], "label": dataset["label"], "cached": cached})

        return {"ok": True, "datasets": datasets, "runs": self._list_runs()}

    def _run_directory(self, run: str) -> Path | None:
        """Resolves and validates a run directory containing a best model checkpoint."""
        if not run:
            return None

        run_directory = (self.paths.runs_dir / run).resolve()
        if not run_directory.is_relative_to(self.paths.runs_dir.resolve()):
            return None
        if not (run_directory / IoNames.checkpoints_dir / IoNames.best_model_file).is_file():
            return None
        return run_directory

    def _set_stage(self, stage: str) -> None:
        """Updates the current background loading stage text under the state lock."""
        with self.lock:
            self.status["stage"] = stage

    def _run_dataset_export(self, name: str, cache: Path) -> None:
        """Invokes the dataset explorer export script to materialize a dataset NPZ cache."""
        script    = self.paths.main_dir / IoNames.dataset_export_script
        argv_tail = ["--kind", name]
        self.runner.spawn(script, argv_tail, IoNames.dataset_export_log.format(kind=name), cache)

    def _read_dataset_cache(self, cache: Path, name: str, fingerprint: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Loads and validates a cached dataset NPZ archive.

        Args:
            cache       : Path to the dataset NPZ file.
            name        : Dataset source identifier.
            fingerprint : Expected Parquet store geometry fingerprint.

        Returns:
            Pair of array dictionary and metadata summary dictionary.
        """
        with np.load(cache, allow_pickle=False) as archive:
            CacheGeometryStamp.require(archive, cache, fingerprint)
            data = {key: archive[key] for key in archive.files}

        meta = {"kind": "dataset", "name": name, "split": "all", "has_prediction": False, **self._extent_meta(cache, data["gt"], data["base_positions"])}
        return data, meta

    def _run_export(self, run_directory: Path, cache: Path) -> None:
        """Invokes the event explorer export script to generate predictions for a run."""
        script    = self.paths.main_dir / IoNames.event_export_script
        argv_tail = ["--run_directory", str(run_directory)]
        self.runner.spawn(script, argv_tail, IoNames.event_export_log.format(run=run_directory.name), cache)

    def _read_run_cache(self, cache: Path, name: str, split: str, fingerprint: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Loads and validates a cached prediction NPZ archive for a training run.

        Args:
            cache       : Path to the split NPZ archive.
            name        : Run directory name.
            split       : Dataset split name.
            fingerprint : Expected Parquet store geometry fingerprint.

        Returns:
            Pair of array dictionary and metadata summary dictionary.

        Raises:
            ValueError : When the archive predates per-axis scored masks.
        """
        with np.load(cache, allow_pickle=False) as archive:
            CacheGeometryStamp.require(archive, cache, fingerprint)
            data = {key: archive[key] for key in archive.files}

        if "scored" not in data:
            raise ValueError(f"{cache} predates per-axis scored masks; delete it so the event explorer rebuilds the split cache.")

        error = data["error"]
        meta  = {
            "kind"           : "run",
            "name"           : name,
            "split"          : split,
            "has_prediction" : True,
            **self._extent_meta(cache, data["gt"], data["sensor_positions"]),
            "error_mean"     : float(error.mean()) if error.size else 0.0,
            "error_median"   : float(np.median(error)) if error.size else 0.0,
            "error_p90"      : float(np.percentile(error, EventExplorerSettings.error_percentile)) if error.size else 0.0,
        }
        return data, meta

    def _extent_meta(self, cache: Path, gt: np.ndarray, positions: np.ndarray) -> dict[str, Any]:
        """Computes event count, timestamp, vertex bounds, and detector bounds metadata.

        Args:
            cache     : Path to the loaded NPZ archive.
            gt        : Ground-truth vertex coordinates array.
            positions : Sensor positions array.

        Returns:
            Metadata dictionary describing spatial bounds and archive timestamp.
        """
        return {
            "count"        : int(gt.shape[0]),
            "generated"    : datetime.fromtimestamp(cache.stat().st_mtime).isoformat(timespec="seconds"),
            "bounds_min"   : gt.min(axis=0).tolist() if gt.size else [0.0, 0.0, 0.0],
            "bounds_max"   : gt.max(axis=0).tolist() if gt.size else [0.0, 0.0, 0.0],
            "detector_min" : positions.min(axis=0).tolist() if positions.size else [0.0, 0.0, 0.0],
            "detector_max" : positions.max(axis=0).tolist() if positions.size else [0.0, 0.0, 0.0],
        }

    def _load_dataset(self, name: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Materializes if needed and reads the cached dataset archive."""
        fingerprint = ParquetEventReader(DatasetConfig().data.parquet_store_dir).load_geometry().geometry_fingerprint
        cache       = self.paths.explorer_cache_dir / f"{name}{IoNames.npz_suffix}"
        if not cache.is_file():
            self._set_stage("building the dataset cache")
            self._run_dataset_export(name, cache)

        self._set_stage("loading event cache")
        return self._read_dataset_cache(cache, name, fingerprint)

    def _load_run(self, name: str, split: str) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
        """Materializes if needed and reads the cached prediction archive for a run."""
        run_directory = self._run_directory(name)
        if run_directory is None:
            raise FileNotFoundError(f"unknown run: {name}")
        fingerprint = StoreGeometryRecord(run_directory / IoNames.metadata_dir).recorded()["geometry_fingerprint"]
        cache       = run_directory / IoNames.analysis_dir / split / IoNames.event_explorer_cache_file
        if not cache.is_file():
            self._set_stage("running the model over every split")
            self._run_export(run_directory, cache)

        self._set_stage("loading event cache")
        return self._read_run_cache(cache, name, split, fingerprint)

    def _load_worker(self, kind: str, name: str, split: str) -> None:
        """Background worker that builds any missing cache and loads arrays into memory.

        Args:
            kind  : Source kind, either dataset or run.
            name  : Dataset name or run folder name.
            split : Split name for run sources or all for dataset sources.
        """
        try:
            data, meta = self._load_dataset(name) if kind == "dataset" else self._load_run(name, split)

            with self.lock:
                self.loaded = {"kind": kind, "name": name, "split": split, "data": data, "meta": meta}
                self.status = {"state": "ready", "kind": kind, "name": name, "split": split, "stage": "ready", "error": ""}

            self.logger.ok(f"event explorer ready: {kind}:{name} / {split} ({meta['count']} events)")
        except Exception as error:
            with self.lock:
                self.loaded = None
                self.status = {"state": "error", "kind": kind, "name": name, "split": split, "stage": "", "error": str(error)}

            self.logger.error(f"event explorer load failed: {kind}:{name} / {split}: {error}")

    def start_load(self, kind: str, name: str, split: str) -> dict[str, Any]:
        """Validates a requested source and starts asynchronous loading if not already ready.

        Args:
            kind  : Source kind, either dataset or run.
            name  : Dataset identifier or run directory name.
            split : Dataset split name for run sources.

        Returns:
            Status dictionary indicating acceptance or validation error.
        """
        if kind == "dataset":
            if name not in [dataset["name"] for dataset in EventExplorerSettings.datasets]:
                return {"ok": False, "error": f"unknown dataset: {name}"}
            split = "all"
        elif kind == "run":
            if split not in EventExplorerSettings.splits:
                return {"ok": False, "error": f"unknown split: {split}"}
            if self._run_directory(name) is None:
                return {"ok": False, "error": f"unknown run: {name}"}
        else:
            return {"ok": False, "error": f"unknown source kind: {kind}"}

        with self.lock:
            if self.status["state"] == "loading":
                return {"ok": False, "error": f"already loading {self.status['name']} / {self.status['split']}"}
            if self.status["state"] == "ready" and self._is_loaded(kind, name, split):
                return {"ok": True}

            self.loaded = None
            self.status = {"state": "loading", "kind": kind, "name": name, "split": split, "stage": "preparing", "error": ""}

        threading.Thread(target=self._load_worker, args=(kind, name, split), daemon=True).start()
        return {"ok": True}

    def load_status(self) -> dict[str, Any]:
        """Returns the current loader state and metadata when ready."""
        with self.lock:
            payload = dict(self.status)
            if payload["state"] == "ready" and self.loaded is not None:
                payload["meta"] = self.loaded["meta"]
        return payload

    def events(self, kind: str, name: str, split: str) -> dict[str, Any]:
        """Returns the vectorized overview arrays for the currently loaded event source.

        Args:
            kind  : Loaded source kind.
            name  : Loaded dataset or run name.
            split : Loaded split name.

        Returns:
            Payload with ground truth, active sensor counts, and optional predictions.
        """
        with self.lock:
            if not self._is_loaded(kind, name, split):
                return {"ok": False, "error": "source not loaded"}
            assert self.loaded is not None
            data = self.loaded["data"]
            meta = self.loaded["meta"]

        payload : dict[str, Any] = {
            "ok"             : True,
            "meta"           : meta,
            "has_prediction" : meta["has_prediction"],
            "gt"             : data["gt"].tolist(),
            "n_active"       : data["n_active"].tolist(),
        }
        if meta["has_prediction"]:
            payload["pred"]   = data["pred"].tolist()
            payload["error"]  = data["error"].tolist()
            payload["scored"] = data["scored"].tolist()
        return payload

    def _run_detail(self, data: Mapping[str, np.ndarray], index: int) -> dict[str, Any]:
        """Builds the detailed sensor and prediction payload for a single run event.

        Args:
            data  : Loaded run archive arrays.
            index : Zero-based event index.

        Returns:
            Detailed event dictionary including prediction errors and active sensors.
        """
        start = int(data["offsets"][index])
        end   = int(data["offsets"][index + 1])

        error = float(data["error"][index])
        rank  = float((data["error"] < error).mean())

        return {
            "ok"             : True,
            "index"          : index,
            "has_prediction" : True,
            "gt"             : data["gt"][index].tolist(),
            "pred"           : data["pred"][index].tolist(),
            "error"          : error,
            "error_xyz"      : data["error_xyz"][index].tolist(),
            "scored"         : data["scored"][index].tolist(),
            "base_event_id"  : int(data["base_event_id"][index]),
            "signs"          : data["signs"][index].tolist(),
            "n_active"       : int(data["n_active"][index]),
            "total_light"    : float(data["total_light"][index]),
            "error_rank"     : rank,
            "sensors"        : {
                "positions" : data["sensor_positions"][start:end].tolist(),
                "light"     : data["sensor_light"][start:end].tolist(),
            },
        }

    def _dataset_detail(self, data: Mapping[str, np.ndarray], index: int) -> dict[str, Any]:
        """Builds the detailed sensor and ground-truth payload for a dataset event.

        Args:
            data  : Loaded dataset archive arrays.
            index : Zero-based event index.

        Returns:
            Detailed event dictionary including reflected sensor positions and light.
        """
        base_event_id = int(data["base_event_id"][index])
        start         = int(data["base_offsets"][base_event_id])
        end           = int(data["base_offsets"][base_event_id + 1])

        signs     = data["signs"][index].astype(np.float32)
        positions = data["base_positions"][start:end] * signs[None, :]
        light     = data["base_light"][start:end]

        return {
            "ok"             : True,
            "index"          : index,
            "has_prediction" : False,
            "gt"             : data["gt"][index].tolist(),
            "base_event_id"  : base_event_id,
            "signs"          : data["signs"][index].tolist(),
            "octant"         : str(data["octant"][index]),
            "n_active"       : int(data["n_active"][index]),
            "total_light"    : float(data["total_light"][index]),
            "sensors"        : {
                "positions" : positions.tolist(),
                "light"     : light.tolist(),
            },
        }

    def detail(self, kind: str, name: str, split: str, index: int) -> dict[str, Any]:
        """Returns full per-sensor details for a single event from the loaded source.

        Args:
            kind  : Loaded source kind.
            name  : Loaded dataset or run name.
            split : Loaded split name.
            index : Zero-based event index to inspect.

        Returns:
            Detailed event payload, or an error response if unloaded or out of range.
        """
        with self.lock:
            if not self._is_loaded(kind, name, split):
                return {"ok": False, "error": "source not loaded"}
            assert self.loaded is not None
            data = self.loaded["data"]
            meta = self.loaded["meta"]

        count = int(meta["count"])
        if index < 0 or index >= count:
            return {"ok": False, "error": f"index {index} out of range [0, {count})"}

        if meta["has_prediction"]:
            return self._run_detail(data, index)
        return self._dataset_detail(data, index)

    def _is_loaded(self, kind: str, name: str, split: str) -> bool:
        """Checks whether the requested source matches the currently loaded archive."""
        return self.loaded is not None and self.loaded["kind"] == kind and self.loaded["name"] == name and self.loaded["split"] == split
