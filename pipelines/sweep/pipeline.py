"""Orchestration for evaluating a trained checkpoint over a physics sweep grid."""

from __future__ import annotations

import json
from datetime import datetime
from pathlib  import Path
from typing   import Any

import numpy as np
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.entry             import TrainEntryConfig
from configuration.shared            import IoNames
from configuration.sweep.general     import EnergyEfficiencySweepConfig, SweepMetrics
from models                          import get_model
from pipelines.dataset.normalization import NormalizationStats
from pipelines.dataset.pipeline      import DatasetPipeline
from pipelines.inference.scoring     import InferenceMetrics, Predictor
from pipelines.shared.store_geometry import StoreGeometryRecord
from pipelines.sweep.grid            import SweepGrid
from pipelines.sweep.report          import SweepPlots, SweepReport
from tools.monitoring.logger         import Logger
from tools.runtime.config_cli        import ConfigCli


class EnergyEfficiencySweepPipeline:
    """Evaluate one trained run across a grid of scale factors and detection efficiencies.

    Attributes:
        config           : Sweep grid, device, split, and output configuration.
        run_directory    : Directory of the trained model run being evaluated.
        geometry_record  : Validated store-geometry record read from the run metadata.
        logger           : Logger for cell progress and artifact summaries.
        device           : Compute device string used for model inference.
        split            : Dataset split evaluated at every grid cell.
        batch_size       : Evaluation DataLoader batch size.
        entry            : Loaded training entry configuration of the run.
        stats            : Reused training-split normalization statistics.
        split_base_ids   : Persisted split event-ID membership loaded from the run.
        baseline         : Original ``(scale_factor, detection_efficiency)`` pair from training.
        efficiency_seed  : Base binomial realization seed stored in the training config.
        predictor        : Prepared checkpoint predictor used for all cells.
        dataset_pipeline : Evaluation-mode dataset pipeline reused across cells.
        grid             : Constructed ``SweepGrid`` spanning scale and efficiency axes.
        records          : Collected per-cell metric records after ``_run_grid``.
        output_directory : Directory receiving sweep plots, CSV, JSON, and Markdown outputs.
    """

    def __init__(self, config: EnergyEfficiencySweepConfig, logger: Logger | None = None) -> None:
        """Validate run geometry and initialize sweep execution state.

        Args:
            config : Sweep configuration specifying run directory, split, and grid axes.
            logger : Optional pre-configured logger; one is opened in the run directory if omitted.
        """
        self.config          = config
        self.run_directory   = Path(config.run_directory)
        self.geometry_record = StoreGeometryRecord.for_run(self.run_directory)
        self.logger          = logger if logger is not None else Logger(log_dir=str(self.run_directory / IoNames.logs_dir), name=IoNames.sweep_log)
        self.device          = config.device
        self.split           = config.split
        self.batch_size      = config.batch_size

        self.entry            : TrainEntryConfig | None            = None
        self.stats            : NormalizationStats | None          = None
        self.split_base_ids   : dict[str, list[int]] | None        = None
        self.baseline         : tuple[float, float] | None         = None
        self.efficiency_seed  : int | None                         = None
        self.predictor        : Predictor | None                   = None
        self.dataset_pipeline : DatasetPipeline | None             = None
        self.grid             : SweepGrid | None                   = None
        self.records          : list[dict[str, Any]] | None        = None
        self.output_directory : Path | None                        = None

    def _resolve_output_directory(self) -> None:
        """Create a timestamped output directory under the run's sweeps folder."""
        stamp                 = datetime.now().strftime(IoNames.run_tag_format)
        label                 = IoNames.named_energy_efficiency_dir.format(run=self.config.run_name, stamp=stamp) if self.config.run_name else IoNames.energy_efficiency_dir.format(stamp=stamp)
        directory             = self.run_directory / IoNames.sweeps_dir / label
        directory.mkdir(parents=True, exist_ok=True)
        self.output_directory = directory

    def _load_run(self) -> None:
        """Load the run's resolved configuration, normalization stats, and split membership."""
        resolved_path       = self.run_directory / IoNames.metadata_dir / IoNames.resolved_config_file
        self.entry          = ConfigCli.load_resolved(TrainEntryConfig(), resolved_path)
        self.stats          = NormalizationStats.load(self.run_directory / IoNames.metadata_dir)
        self.split_base_ids = json.loads((self.run_directory / IoNames.metadata_dir / IoNames.split_base_ids_file).read_text(encoding="utf-8"))

        self.baseline        = (self.entry.dataset.physics.scale_factor, self.entry.dataset.physics.detection_efficiency)
        self.efficiency_seed = self.entry.dataset.physics.efficiency_seed

        self.logger.kv_table({
            "Run directory" : str(self.run_directory),
            "Model"         : self.entry.model_name,
            "Device"        : self.device,
            "Split"         : self.split,
            "Batch size"    : self.batch_size,
            "Output"        : str(self.output_directory),
        }, title="Energy/Efficiency Sweep")

    def _build_predictor(self) -> None:
        """Instantiate the trained model architecture and load its checkpoint."""
        model, _        = get_model(self.entry.model_name, **self.entry.model_overrides)
        checkpoint_path = self.run_directory / IoNames.checkpoints_dir / self.entry.training.io.checkpoint_name
        self.predictor  = Predictor(model, checkpoint_path, self.stats, self.device, self.logger).prepare()

    def _prepare_dataset_pipeline(self) -> None:
        """Load base event samples, verify store geometry, and construct the sweep grid."""
        self.dataset_pipeline = DatasetPipeline(self.entry.dataset, self.logger, stats=self.stats, evaluation_mode=True)
        self.dataset_pipeline.prepare_samples()
        self.geometry_record.require(self.dataset_pipeline.store_geometry())

        self.grid = SweepGrid(self.config.scale, self.config.efficiency)

    def _evaluate_cell(self, scale_factor: float, detection_efficiency: float) -> dict[str, Any]:
        """Re-realize the evaluation split at one physics point and compute metrics.

        Args:
            scale_factor         : Prompt-light scale factor for the cell.
            detection_efficiency : Binomial photon detection efficiency for the cell.

        Returns:
            Cell dictionary recording ``scale_factor``, ``detection_efficiency``, and ``metrics``.
        """
        self.entry.dataset.physics.scale_factor         = scale_factor
        self.entry.dataset.physics.detection_efficiency = detection_efficiency

        dataset                      = self.dataset_pipeline.build_evaluation_split(self.split_base_ids, self.split)
        loader                       = GraphDataLoader(dataset, batch_size=self.batch_size, shuffle=False)
        predictions, targets, scored = self.predictor.predict(loader)

        metrics = InferenceMetrics(self.logger).compute(predictions, targets, scored, stage=f"scale={scale_factor:g} eff={detection_efficiency:g}")
        return {"scale_factor": float(scale_factor), "detection_efficiency": float(detection_efficiency), "metrics": metrics}

    def _run_grid(self) -> None:
        """Evaluate every ``(scale_factor, detection_efficiency)`` cell in the grid."""
        cells        = self.grid.cells()
        self.records = []
        for index, (scale_factor, detection_efficiency) in enumerate(cells, start=1):
            self.logger.section(f"[Sweep cell {index}/{len(cells)}] scale={scale_factor:g} efficiency={detection_efficiency:g}")
            self.records.append(self._evaluate_cell(scale_factor, detection_efficiency))

    def _metric_grids(self) -> dict[str, np.ndarray]:
        """Reshape per-cell summary metrics into two-dimensional grids matching ``self.grid``."""
        rows, columns = self.grid.shape()
        grids         : dict[str, np.ndarray] = {}
        for key in SweepMetrics.grid_keys:
            values     = np.array([record["metrics"][key] for record in self.records], dtype=np.float64)
            grids[key] = values.reshape(rows, columns)
        return grids

    def _axes_context(self) -> list[dict[str, Any]]:
        """Serialize sweep-axis bounds, steps, and point arrays for report metadata."""
        return [
            {"name": self.grid.scale_axis.name,      "minimum": self.grid.scale_axis.minimum,      "maximum": self.grid.scale_axis.maximum,      "step": self.grid.scale_axis.step,      "count": int(self.grid.shape()[1]), "values": self.grid.scale_values().tolist()},
            {"name": self.grid.efficiency_axis.name, "minimum": self.grid.efficiency_axis.minimum, "maximum": self.grid.efficiency_axis.maximum, "step": self.grid.efficiency_axis.step, "count": int(self.grid.shape()[0]), "values": self.grid.efficiency_values().tolist()},
        ]

    def _build_outputs(self) -> None:
        """Generate all sweep plots and write JSON, CSV, and Markdown sweep reports."""
        metric_grids = self._metric_grids()

        plots = SweepPlots(self.output_directory / IoNames.plots_dir, self.logger).run(
            self.grid.scale_values(),
            self.grid.efficiency_values(),
            metric_grids,
            self.baseline,
            self.config.annotate,
        )

        context = {
            "run_directory"       : str(self.run_directory),
            "model_name"          : self.entry.model_name,
            "checkpoint"          : self.entry.training.io.checkpoint_name,
            "split"               : self.split,
            "split_event_count"   : len(self.split_base_ids[self.split]),
            "baseline_scale"      : self.baseline[0],
            "baseline_efficiency" : self.baseline[1],
            "efficiency_seed"     : self.efficiency_seed,
            "grid_cells"          : len(self.records),
            "axes"                : self._axes_context(),
        }

        SweepReport(self.output_directory, self.logger).build(context, self.records, plots)

    def run(self) -> list[dict[str, Any]]:
        """Execute the full energy-efficiency sweep and return all per-cell records.

        Returns:
            List of evaluated cell dictionaries ordered by the sweep grid.
        """
        self.logger.section("[Energy and Efficiency Sweep]")
        self._resolve_output_directory()
        self._load_run()
        self._build_predictor()
        self._prepare_dataset_pipeline()
        self._run_grid()
        self._build_outputs()
        self.logger.ok(f"Sweep complete: {len(self.records)} cells in {self.output_directory}")
        return self.records
