"""K-fold lattice-plane cross-validation pipeline and aggregate report generator."""

from __future__ import annotations

import copy
import json
from collections.abc import Collection, Mapping, Sequence
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path
from typing          import Any

import numpy as np
import torch
from torch_geometric.loader import DataLoader

from configuration.cross_validation.general import CrossValidationConfig, CrossValidationReportFields
from configuration.data.general             import SplitConfig
from configuration.entry                    import CrossValidationEntryConfig, TrainEntryConfig
from configuration.shared                   import IoNames
from configuration.training.general         import TrainingConfig
from models                                 import get_model
from tools.monitoring.logger                import Logger
from tools.reporting.markdown               import MarkdownDoc, MarkdownTable, ScalarFormatter
from tools.runtime.reproducibility          import Reproducibility

from pipelines.dataset.graph_dataset import SampleColumns
from pipelines.dataset.normalization import NormalizationStats
from pipelines.dataset.pipeline      import DatasetPipeline
from pipelines.dataset.splitting     import LatticePlanes, PlaneSplitter
from pipelines.inference.scoring     import InferenceMetrics, Predictor
from pipelines.shared.run_metadata   import TrainingRunMetadata
from pipelines.training.trainer      import OptimizerOverrideApplier, Trainer


@dataclass(frozen=True)
class _CrossValidationConstants:
    """Fixed formatting, column, regime, and runtime labels for cross-validation."""

    heading_level     : int             = 2
    align_left        : str             = "left"
    align_right       : str             = "right"
    aggregate_columns : tuple[str, ...] = ("Metric", "Mean", "Std", "Min", "Max")
    fold_column       : str             = "Fold"
    regime_column     : str             = "Regime"
    interior_regime   : str             = "interior"
    boundary_regime   : str             = "boundary"
    train_split       : str             = "train"
    cpu_device        : str             = "cpu"
    test_stage_name   : str             = "cross_validation_test"
    text_encoding     : str             = "utf-8"


class CrossValidationReport:
    """Aggregates held-out fold metrics and writes JSON and Markdown cross-validation reports.

    Attributes:
        output_directory : Root cross-validation directory where outputs are written.
        logger           : Logger receiving the summary tables and output paths.
        config           : Cross-validation fold count and random seed settings.
    """

    def __init__(self, output_directory: Path | str, logger: Logger, cross_validation_config: CrossValidationConfig) -> None:
        """Bind output directory, logger, and cross-validation configuration.

        Args:
            output_directory        : Directory where metrics JSON and Markdown report are saved.
            logger                  : Logger for reporting aggregated fold metrics.
            cross_validation_config : Configuration recording fold count and random seed.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger
        self.config           = cross_validation_config

    def _aggregate(self, fold_metrics: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        """Compute mean, population std, min, and max for every numeric metric shared across folds.

        Args:
            fold_metrics : Sequence of per-fold held-out metric dictionaries.

        Returns:
            Mapping from metric name to summary statistics dictionary, or empty dict when no folds are supplied.
        """
        if not fold_metrics:
            return {}

        shared_keys = set(fold_metrics[0])
        for metrics in fold_metrics[1:]:
            shared_keys &= set(metrics)

        aggregate: dict[str, dict[str, float]] = {}
        for key in sorted(shared_keys):
            values = [metrics[key] for metrics in fold_metrics]
            if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
                continue

            array          = np.array(values, dtype=np.float64)
            aggregate[key] = {
                "mean" : float(array.mean()),
                "std"  : float(array.std(ddof=0)),
                "min"  : float(array.min()),
                "max"  : float(array.max()),
            }

        return aggregate

    def _write_json(
        self,
        fold_records       : Sequence[Mapping[str, Any]],
        aggregate          : Mapping[str, Mapping[str, float]],
        aggregate_interior : Mapping[str, Mapping[str, float]],
        aggregate_boundary : Mapping[str, Mapping[str, float]],
    ) -> Path:
        """Serialize fold records and overall/regime aggregate statistics to ``cross_validation_metrics.json``."""
        payload = {
            "n_folds"            : self.config.n_folds,
            "random_state"       : self.config.random_state,
            "folds"              : list(fold_records),
            "aggregate"          : aggregate,
            "aggregate_interior" : aggregate_interior,
            "aggregate_boundary" : aggregate_boundary,
        }

        metrics_path = self.output_directory / IoNames.cv_metrics_file
        metrics_path.write_text(json.dumps(payload, indent=IoNames.json_indent), encoding=_CrossValidationConstants.text_encoding)
        return metrics_path

    def _build_markdown(
        self,
        fold_records       : Sequence[Mapping[str, Any]],
        aggregate          : Mapping[str, Mapping[str, float]],
        aggregate_interior : Mapping[str, Mapping[str, float]],
        aggregate_boundary : Mapping[str, Mapping[str, float]],
    ) -> Path:
        """Render per-fold, extrapolated-plane, and regime-separated aggregate tables into ``cross_validation_report.md``.

        Args:
            fold_records       : Sequence of per-fold result records with regime and held-out metrics.
            aggregate          : Aggregated statistics across all folds.
            aggregate_interior : Aggregated statistics across interior folds.
            aggregate_boundary : Aggregated statistics across boundary folds.

        Returns:
            Path to the written Markdown report.
        """
        val_stride = fold_records[0]["val_stride"] if fold_records else LatticePlanes.cv_split_config(self.config.n_folds, 0, self.config.random_state).val_stride
        document   = MarkdownDoc(title = "Cross-Validation Report")
        document.bold_kv("Folds", self.config.n_folds)
        document.bold_kv("Fold layout", f"fold k holds test planes index % {self.config.n_folds} == k and disjoint interior validation planes (val_stride = {val_stride}); each axis is scored only on its held-out coordinates, with 100% out-of-fold test coverage across folds")
        document.blank()

        right          = _CrossValidationConstants.align_right
        left           = _CrossValidationConstants.align_left
        columns        = [_CrossValidationConstants.fold_column, _CrossValidationConstants.regime_column, *CrossValidationReportFields.summary_metrics]
        per_fold_table = MarkdownTable(columns, align=[right, left] + [right] * len(CrossValidationReportFields.summary_metrics))
        for record in fold_records:
            metrics = record["metrics"]
            cells   = [ScalarFormatter.format_scalar(metrics.get(key)) for key in CrossValidationReportFields.summary_metrics]
            per_fold_table.add_row(record["fold"], record["regime"], *cells)

        document.heading("Held-out test metrics per fold", level=_CrossValidationConstants.heading_level)
        document.table(per_fold_table)

        boundary_folds = [record for record in fold_records if record["regime"] == _CrossValidationConstants.boundary_regime]
        if boundary_folds:
            document.heading("Extrapolated boundary planes", level=_CrossValidationConstants.heading_level)
            for record in boundary_folds:
                extrapolated = record["extrapolated_planes"]
                plane_parts  = [f"{axis}={', '.join(f'{value:g}' for value in values)}" for axis, values in extrapolated.items() if values]
                description  = "; ".join(plane_parts) if plane_parts else "none"
                document.raw(f"- Fold {record['fold']}: {description}")
            document.blank()

        if aggregate_interior:
            document.heading("Aggregate across interior folds", level=_CrossValidationConstants.heading_level)
            document.table(self._aggregate_table(aggregate_interior))

        if aggregate_boundary:
            document.heading("Aggregate across boundary folds", level=_CrossValidationConstants.heading_level)
            document.table(self._aggregate_table(aggregate_boundary))

        if aggregate:
            document.heading("Aggregate across all folds", level=_CrossValidationConstants.heading_level)
            document.table(self._aggregate_table(aggregate))

        report_path = self.output_directory / IoNames.cv_report_file
        return document.save(report_path)

    def _aggregate_table(self, aggregate: Mapping[str, Mapping[str, float]]) -> MarkdownTable:
        """Build a Markdown summary table for one aggregate metric mapping."""
        left  = _CrossValidationConstants.align_left
        right = _CrossValidationConstants.align_right
        table = MarkdownTable(list(_CrossValidationConstants.aggregate_columns), align=[left, right, right, right, right])
        for key in CrossValidationReportFields.summary_metrics:
            if key not in aggregate:
                continue

            statistics = aggregate[key]
            table.add_row(
                key,
                ScalarFormatter.format_scalar(statistics["mean"]),
                ScalarFormatter.format_scalar(statistics["std"]),
                ScalarFormatter.format_scalar(statistics["min"]),
                ScalarFormatter.format_scalar(statistics["max"]),
            )

        return table

    def _log_summary(
        self,
        aggregate          : Mapping[str, Mapping[str, float]],
        aggregate_interior : Mapping[str, Mapping[str, float]],
        aggregate_boundary : Mapping[str, Mapping[str, float]],
    ) -> None:
        """Emit interior, boundary, and all-fold aggregate metric tables to the logger."""
        self._log_aggregate_table("Cross-Validation Aggregate (interior folds)", aggregate_interior)
        self._log_aggregate_table("Cross-Validation Aggregate (boundary folds)", aggregate_boundary)
        self._log_aggregate_table("Cross-Validation Aggregate (all folds)",      aggregate)

    def _log_aggregate_table(self, title: str, aggregate: Mapping[str, Mapping[str, float]]) -> None:
        """Emit one non-empty aggregate metric table to the logger."""
        if not aggregate:
            return

        rows = []
        for key in CrossValidationReportFields.summary_metrics:
            if key not in aggregate:
                continue

            statistics = aggregate[key]
            rows.append({"Metric": key, "Mean": statistics["mean"], "Std": statistics["std"], "Min": statistics["min"], "Max": statistics["max"]})

        self.logger.metrics_table(rows, list(_CrossValidationConstants.aggregate_columns), title=title)

    def build(self, fold_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Aggregate fold metrics across all, interior, and boundary regimes and persist reports.

        Args:
            fold_records : Sequence of per-fold result dictionaries containing ``fold``, ``regime``, ``extrapolated_planes``, and ``metrics``.

        Returns:
            Dictionary with ``aggregate``, ``aggregate_interior``, ``aggregate_boundary``, ``metrics_path``, and ``report_path``.
        """
        self.logger.section("[Cross-Validation Aggregation]")
        aggregate          = self._aggregate([record["metrics"] for record in fold_records])
        aggregate_interior = self._aggregate([record["metrics"] for record in fold_records if record["regime"] == _CrossValidationConstants.interior_regime])
        aggregate_boundary = self._aggregate([record["metrics"] for record in fold_records if record["regime"] == _CrossValidationConstants.boundary_regime])

        metrics_path = self._write_json(fold_records, aggregate, aggregate_interior, aggregate_boundary)
        report_path  = self._build_markdown(fold_records, aggregate, aggregate_interior, aggregate_boundary)
        self._log_summary(aggregate, aggregate_interior, aggregate_boundary)

        self.logger.subsection(f"Aggregate metrics written to {metrics_path}")
        self.logger.subsection(f"Report written to {report_path}")
        return {
            "aggregate"          : aggregate,
            "aggregate_interior" : aggregate_interior,
            "aggregate_boundary" : aggregate_boundary,
            "metrics_path"       : str(metrics_path),
            "report_path"        : str(report_path),
        }


class CrossValidationPipeline:
    """Runs K-fold lattice-plane cross-validation and aggregates held-out test metrics.

    Attributes:
        entry            : Cross-validation entry configuration.
        training_config  : Training hyperparameter block cloned per fold.
        cross_validation : Fold count and random seed settings.
        external_logger  : Optional external logger overriding run-local file logging.
        explicit_paths   : Dotted CLI config paths preserved over model defaults.
    """

    def __init__(
        self,
        entry_config   : CrossValidationEntryConfig,
        logger         : Logger | None          = None,
        explicit_paths : Collection[str] | None = None,
    ) -> None:
        """Store entry configuration, optional logger, and explicit CLI override paths.

        Args:
            entry_config   : Resolved cross-validation entry configuration.
            logger         : Optional caller-supplied logger.
            explicit_paths : Dotted CLI config paths preserved over architecture defaults.
        """
        self.entry            = entry_config
        self.training_config  = entry_config.training
        self.cross_validation = entry_config.cross_validation
        self.external_logger  = logger
        self.explicit_paths   = explicit_paths

    def _prepare_run(self) -> None:
        """Seed RNGs, create the root cross-validation directory, and bind the logger."""
        Reproducibility.seed_everything(self.entry.seed)

        stamp              = datetime.now().strftime(IoNames.run_stamp_format)
        resolved_name      = self.entry.run_name if self.entry.run_name else stamp
        self.run_directory = Path(self.training_config.io.log_base_dir) / IoNames.cv_run_dir.format(model=self.entry.model_name, run=resolved_name)
        self.run_directory.mkdir(parents=True, exist_ok=True)

        self.logger = self.external_logger if self.external_logger is not None else Logger(log_dir=str(self.run_directory / IoNames.logs_dir), name=IoNames.cv_log.format(model=self.entry.model_name))
        self.logger.section("[Cross-Validation Pipeline]")
        self.logger.subsection(f"Model={self.entry.model_name} | folds={self.cross_validation.n_folds} | output={self.run_directory}")

    def _prepare_folds(self) -> None:
        """Load dataset sample table and construct base-event-grouped lattice-plane folds."""
        self.dataset_pipeline = DatasetPipeline(self.entry.dataset, self.logger)
        self.samples          = self.dataset_pipeline.prepare_samples()

        present_base_ids, target_dataframe = self.dataset_pipeline.base_event_targets(self.samples)
        targets                            = target_dataframe.to_numpy(dtype=np.float32)
        settings                           = self.cross_validation
        augment_octants                    = self.entry.dataset.data.augment_octants

        self.fold_configs      : list[SplitConfig]                               = [LatticePlanes.cv_split_config(settings.n_folds, fold_index, settings.random_state) for fold_index in range(settings.n_folds)]
        self.fold_extrapolated : list[dict[str, list[float]]]                    = []
        self.fold_regimes      : list[str]                                       = []
        event_folds            : list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []

        for fold_config in self.fold_configs:
            event_folds.append(PlaneSplitter(self.logger, fold_config).split(targets))
            masks        = LatticePlanes.masks(targets, fold_config)
            extrapolated = LatticePlanes.extrapolated_planes(targets, masks.train, masks.test_held, augment_octants)
            regime       = _CrossValidationConstants.boundary_regime if any(extrapolated.values()) else _CrossValidationConstants.interior_regime
            self.fold_extrapolated.append(extrapolated)
            self.fold_regimes.append(regime)

        self.folds = self._expand_event_folds(present_base_ids, event_folds)

        self.logger.subsection(f"Samples: {len(self.samples)} | Base events: {len(present_base_ids)} | Folds: {len(self.folds)}")

    def _expand_event_folds(
        self,
        present_base_ids : np.ndarray,
        event_folds      : Sequence[tuple[np.ndarray, np.ndarray, np.ndarray]],
    ) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Map base-event fold splits onto sample row indices across octant augmentations.

        Args:
            present_base_ids : Sorted unique base event IDs aligned with ``event_folds``.
            event_folds      : Per-fold tuples of ``(train, val, test)`` positions into ``present_base_ids``.

        Returns:
            Per-fold tuples of ``(train_indices, validation_indices, test_indices)`` into ``self.samples``.
        """
        sample_base_ids = self.samples[:, SampleColumns.base_event_id].astype(np.int64)

        expanded_folds: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        for train_positions, validation_positions, test_positions in event_folds:
            train_indices      = np.where(np.isin(sample_base_ids, present_base_ids[train_positions]))[0]
            validation_indices = np.where(np.isin(sample_base_ids, present_base_ids[validation_positions]))[0]
            test_indices       = np.where(np.isin(sample_base_ids, present_base_ids[test_positions]))[0]
            expanded_folds.append((train_indices, validation_indices, test_indices))

        return expanded_folds

    def _run_folds(self) -> None:
        """Train and evaluate every cross-validation fold sequentially."""
        self.fold_records: list[dict[str, Any]] = []
        for fold_index, (train_indices, validation_indices, test_indices) in enumerate(self.folds):
            self.logger.section(f"[Fold {fold_index + 1}/{self.cross_validation.n_folds}]")
            self.fold_records.append(self._train_fold(fold_index, train_indices, validation_indices, test_indices))

    def _train_fold(
        self,
        fold_index         : int,
        train_indices      : np.ndarray,
        validation_indices : np.ndarray,
        test_indices       : np.ndarray,
    ) -> dict[str, Any]:
        """Train a fresh model on one fold and evaluate its best checkpoint on held-out test data.

        Args:
            fold_index         : Zero-based fold number.
            train_indices      : Sample row indices assigned to training.
            validation_indices : Sample row indices assigned to validation.
            test_indices       : Sample row indices assigned to held-out testing.

        Returns:
            Fold result record containing fold index, regime, extrapolated planes, split metadata, run directory, test metrics, and summary.
        """
        fold_seed = self.entry.seed + fold_index
        Reproducibility.seed_everything(fold_seed)

        fold_config        = self.fold_configs[fold_index]
        split              = self.entry.dataset.split
        split.mode         = fold_config.mode
        split.plane_stride = fold_config.plane_stride
        split.plane_offset = fold_config.plane_offset
        split.val_stride   = fold_config.val_stride
        split.val_offset   = fold_config.val_offset
        split.gap_width    = fold_config.gap_width
        split.random_state = fold_config.random_state

        fold_training_config = copy.deepcopy(self.training_config)

        datasets, stats                              = self.dataset_pipeline.run_with_indices(train_indices, validation_indices, test_indices)
        loop                                         = fold_training_config.loop
        train_loader, validation_loader, test_loader = DatasetPipeline.build_loaders(datasets, loop.batch_size, num_workers=loop.num_workers, pin_memory=loop.pin_memory, persistent_workers=loop.persistent_workers, seed=fold_seed, logger=self.logger)

        self.entry.model_overrides = self.dataset_pipeline.resolve_model_overrides(self.entry.model_name, self.entry.model_overrides, datasets[_CrossValidationConstants.train_split])

        run_metadata = TrainingRunMetadata(fold_training_config, self.entry.model_name, self.run_directory, run_name=IoNames.fold_run.format(index=fold_index))
        run_metadata.save_store_geometry(self.dataset_pipeline.store_geometry())
        run_metadata.save_normalization_stats(stats)
        run_metadata.save_split(self.dataset_pipeline.split_base_ids)

        model, model_config = get_model(self.entry.model_name, **self.entry.model_overrides)
        OptimizerOverrideApplier(fold_training_config, model_config, self.explicit_paths, run_metadata.logger).run()
        run_metadata.save_resolved_config(self._fold_entry_config(fold_training_config))

        trainer = Trainer(model, stats, fold_training_config, run_metadata)
        summary = trainer.train(train_loader, validation_loader)

        metrics = self._evaluate_fold(trainer.model, run_metadata, stats, test_loader, fold_training_config)
        run_metadata.close()

        return {
            "fold"                : fold_index,
            "regime"              : self.fold_regimes[fold_index],
            "extrapolated_planes" : self.fold_extrapolated[fold_index],
            "val_stride"          : fold_config.val_stride,
            "val_offset"          : fold_config.val_offset,
            "run_directory"       : str(run_metadata.run_directory),
            "metrics"             : metrics,
            "summary"             : summary,
        }

    def _fold_entry_config(self, training_config: TrainingConfig) -> TrainEntryConfig:
        """Build a standalone ``TrainEntryConfig`` snapshot for persisting fold metadata."""
        entry                 = TrainEntryConfig()
        entry.model_name      = self.entry.model_name
        entry.model_overrides = self.entry.model_overrides
        entry.seed            = self.entry.seed
        entry.dataset         = self.entry.dataset
        entry.training        = training_config
        return entry

    def _evaluate_fold(
        self,
        model           : torch.nn.Module,
        run_metadata    : TrainingRunMetadata,
        stats           : NormalizationStats,
        test_loader     : DataLoader,
        training_config : TrainingConfig,
    ) -> dict[str, Any]:
        """Load the fold's best checkpoint and compute held-out test metrics."""
        device          = training_config.loop.device if torch.cuda.is_available() else _CrossValidationConstants.cpu_device
        checkpoint_path = run_metadata.checkpoint_path
        predictor       = Predictor(model, checkpoint_path, stats, device, run_metadata.logger).prepare()

        predictions, targets, scored = predictor.predict(test_loader)
        return InferenceMetrics(run_metadata.logger, run_metadata.tracker).compute(predictions, targets, scored, stage=_CrossValidationConstants.test_stage_name)

    def _aggregate(self) -> dict[str, Any]:
        """Build and persist the aggregate cross-validation report across all folds."""
        report = CrossValidationReport(self.run_directory, self.logger, self.cross_validation)
        return report.build(self.fold_records)

    def run(self) -> dict[str, Any]:
        """Execute all cross-validation folds and return per-fold and aggregated summaries.

        Returns:
            Dictionary containing ``run_directory``, ``folds``, ``aggregate``, ``aggregate_interior``, ``aggregate_boundary``, ``metrics_path``, and ``report_path``.
        """
        self._prepare_run()
        self._prepare_folds()
        self._run_folds()
        aggregate_summary = self._aggregate()

        return {
            "run_directory"      : str(self.run_directory),
            "folds"              : self.fold_records,
            "aggregate"          : aggregate_summary["aggregate"],
            "aggregate_interior" : aggregate_summary["aggregate_interior"],
            "aggregate_boundary" : aggregate_summary["aggregate_boundary"],
            "metrics_path"       : aggregate_summary["metrics_path"],
            "report_path"        : aggregate_summary["report_path"],
        }
