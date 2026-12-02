"""K-fold lattice-plane cross-validation pipeline and aggregate report generator."""

from __future__ import annotations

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
from configuration.entry                    import CrossValidationEntryConfig, TrainEntryConfig
from configuration.shared                   import IoNames
from models                                 import get_model
from tools.monitoring.logger                import Logger
from tools.reporting.markdown               import MarkdownDoc, MarkdownTable, ScalarFormatter
from tools.runtime.reproducibility          import Reproducibility

from pipelines.dataset.graph_dataset import SampleColumns
from pipelines.dataset.normalization import NormalizationStats
from pipelines.dataset.pipeline      import DatasetPipeline
from pipelines.dataset.splitting     import PlaneSplitter
from pipelines.inference.scoring     import InferenceMetrics, Predictor
from pipelines.shared.run_metadata   import TrainingRunMetadata
from pipelines.training.trainer      import OptimizerOverrideApplier, Trainer


@dataclass(frozen=True)
class _CrossValidationConstants:
    """Fixed formatting, column, and runtime labels for cross-validation."""

    heading_level     : int             = 2
    align_left        : str             = "left"
    align_right       : str             = "right"
    aggregate_columns : tuple[str, ...] = ("Metric", "Mean", "Std", "Min", "Max")
    fold_column       : str             = "Fold"
    train_split       : str             = "train"
    cpu_device        : str             = "cpu"
    test_stage_name   : str             = "cross_validation_test"
    text_encoding     : str             = "utf-8"


class CrossValidationReport:
    """Aggregates held-out fold metrics and writes JSON and Markdown cross-validation reports.

    Attributes:
        output_directory : Root cross-validation directory where outputs are written.
        logger           : Logger receiving the summary table and output paths.
        config           : Cross-validation fold count and split settings.
    """

    def __init__(self, output_directory: Path | str, logger: Logger, cross_validation_config: CrossValidationConfig) -> None:
        """Bind output directory, logger, and cross-validation configuration.

        Args:
            output_directory        : Directory where metrics JSON and Markdown report are saved.
            logger                  : Logger for reporting aggregated fold metrics.
            cross_validation_config : Configuration recording fold count, val share, and seed.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger
        self.config           = cross_validation_config

    def _aggregate(self, fold_metrics: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, float]]:
        """Compute mean, population std, min, and max for every numeric metric shared across folds.

        Args:
            fold_metrics : Sequence of per-fold held-out metric dictionaries.

        Returns:
            Mapping from metric name to summary statistics dictionary.
        """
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

    def _write_json(self, fold_records: Sequence[Mapping[str, Any]], aggregate: Mapping[str, Mapping[str, float]]) -> Path:
        """Serialize fold records and aggregate statistics to ``cross_validation_metrics.json``."""
        payload = {
            "n_folds"      : self.config.n_folds,
            "val_share"    : self.config.val_share,
            "random_state" : self.config.random_state,
            "folds"        : list(fold_records),
            "aggregate"    : aggregate,
        }

        metrics_path = self.output_directory / IoNames.cv_metrics_file
        metrics_path.write_text(json.dumps(payload, indent=IoNames.json_indent), encoding=_CrossValidationConstants.text_encoding)
        return metrics_path

    def _build_markdown(self, fold_records: Sequence[Mapping[str, Any]], aggregate: Mapping[str, Mapping[str, float]]) -> Path:
        """Render per-fold and aggregated tables into ``cross_validation_report.md``.

        Args:
            fold_records : Sequence of per-fold result records with held-out metrics.
            aggregate    : Aggregated mean, std, min, and max statistics keyed by metric name.

        Returns:
            Path to the written Markdown report.
        """
        document = MarkdownDoc(title="Cross-Validation Report")
        document.bold_kv("Folds", self.config.n_folds)
        document.bold_kv("Validation share", self.config.val_share)
        document.bold_kv("Fold layout", f"fold k holds out the lattice planes whose index along each axis is k modulo {self.config.n_folds}; each axis is scored on its held-out coordinates")
        document.blank()

        right          = _CrossValidationConstants.align_right
        left           = _CrossValidationConstants.align_left
        per_fold_table = MarkdownTable([_CrossValidationConstants.fold_column, *CrossValidationReportFields.summary_metrics], align=[right] + [right] * len(CrossValidationReportFields.summary_metrics))
        for record in fold_records:
            metrics = record["metrics"]
            cells   = [ScalarFormatter.format_scalar(metrics.get(key)) for key in CrossValidationReportFields.summary_metrics]
            per_fold_table.add_row(record["fold"], *cells)

        document.heading("Held-out test metrics per fold", level=_CrossValidationConstants.heading_level)
        document.table(per_fold_table)

        aggregate_table = MarkdownTable(list(_CrossValidationConstants.aggregate_columns), align=[left, right, right, right, right])
        for key in CrossValidationReportFields.summary_metrics:
            if key not in aggregate:
                continue

            statistics = aggregate[key]
            aggregate_table.add_row(
                key,
                ScalarFormatter.format_scalar(statistics["mean"]),
                ScalarFormatter.format_scalar(statistics["std"]),
                ScalarFormatter.format_scalar(statistics["min"]),
                ScalarFormatter.format_scalar(statistics["max"]),
            )

        document.heading("Aggregate across folds", level=_CrossValidationConstants.heading_level)
        document.table(aggregate_table)

        report_path = self.output_directory / IoNames.cv_report_file
        return document.save(report_path)

    def _log_summary(self, aggregate: Mapping[str, Mapping[str, float]]) -> None:
        """Emit the aggregated cross-validation metric table to the logger."""
        rows = []
        for key in CrossValidationReportFields.summary_metrics:
            if key not in aggregate:
                continue

            statistics = aggregate[key]
            rows.append({"Metric": key, "Mean": statistics["mean"], "Std": statistics["std"], "Min": statistics["min"], "Max": statistics["max"]})

        self.logger.metrics_table(rows, list(_CrossValidationConstants.aggregate_columns), title="Cross-Validation Aggregate (held-out test)")

    def build(self, fold_records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Aggregate fold metrics, write JSON and Markdown outputs, and log the summary.

        Args:
            fold_records : Sequence of per-fold result dictionaries containing ``fold`` and ``metrics``.

        Returns:
            Dictionary with ``aggregate``, ``metrics_path``, and ``report_path``.
        """
        self.logger.section("[Cross-Validation Aggregation]")
        fold_metrics = [record["metrics"] for record in fold_records]
        aggregate    = self._aggregate(fold_metrics)

        metrics_path = self._write_json(fold_records, aggregate)
        report_path  = self._build_markdown(fold_records, aggregate)
        self._log_summary(aggregate)

        self.logger.subsection(f"Aggregate metrics written to {metrics_path}")
        self.logger.subsection(f"Report written to {report_path}")
        return {"aggregate": aggregate, "metrics_path": str(metrics_path), "report_path": str(report_path)}


class CrossValidationPipeline:
    """Runs K-fold lattice-plane cross-validation and aggregates held-out test metrics.

    Attributes:
        entry            : Cross-validation entry configuration.
        training_config  : Training hyperparameter block shared across folds.
        cross_validation : Fold count, validation share, and random seed settings.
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
        event_folds                        = [PlaneSplitter(self.logger, settings.n_folds, fold_index, settings.val_share, settings.random_state).split(targets) for fold_index in range(settings.n_folds)]
        self.folds                         = self._expand_event_folds(present_base_ids, event_folds)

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
            Fold result record containing fold index, run directory, test metrics, and summary.
        """
        Reproducibility.seed_everything(self.entry.seed + fold_index)

        split              = self.entry.dataset.split
        split.plane_stride = self.cross_validation.n_folds
        split.plane_offset = fold_index
        split.val_share    = self.cross_validation.val_share
        split.random_state = self.cross_validation.random_state

        datasets, stats                              = self.dataset_pipeline.run_with_indices(train_indices, validation_indices, test_indices)
        loop                                         = self.training_config.loop
        train_loader, validation_loader, test_loader = DatasetPipeline.build_loaders(datasets, loop.batch_size, num_workers=loop.num_workers, pin_memory=loop.pin_memory, persistent_workers=loop.persistent_workers, logger=self.logger)

        self.entry.model_overrides = self.dataset_pipeline.resolve_model_overrides(self.entry.model_name, self.entry.model_overrides, datasets[_CrossValidationConstants.train_split])

        run_metadata = TrainingRunMetadata(self.training_config, self.entry.model_name, self.run_directory, run_name=IoNames.fold_run.format(index=fold_index))
        run_metadata.save_store_geometry(self.dataset_pipeline.store_geometry())
        run_metadata.save_normalization_stats(stats)
        run_metadata.save_split(self.dataset_pipeline.split_base_ids)

        model, model_config = get_model(self.entry.model_name, **self.entry.model_overrides)
        OptimizerOverrideApplier(self.training_config, model_config, self.explicit_paths, run_metadata.logger).run()
        run_metadata.save_resolved_config(self._fold_entry_config())

        trainer = Trainer(model, stats, self.training_config, run_metadata)
        summary = trainer.train(train_loader, validation_loader)

        metrics = self._evaluate_fold(trainer.model, run_metadata, stats, test_loader)
        run_metadata.close()

        return {"fold": fold_index, "run_directory": str(run_metadata.run_directory), "metrics": metrics, "summary": summary}

    def _fold_entry_config(self) -> TrainEntryConfig:
        """Build a standalone ``TrainEntryConfig`` snapshot for persisting fold metadata."""
        entry                 = TrainEntryConfig()
        entry.model_name      = self.entry.model_name
        entry.model_overrides = self.entry.model_overrides
        entry.seed            = self.entry.seed
        entry.dataset         = self.entry.dataset
        entry.training        = self.training_config
        return entry

    def _evaluate_fold(
        self,
        model        : torch.nn.Module,
        run_metadata : TrainingRunMetadata,
        stats        : NormalizationStats,
        test_loader  : DataLoader,
    ) -> dict[str, Any]:
        """Load the fold's best checkpoint and compute held-out test metrics."""
        device          = self.training_config.loop.device if torch.cuda.is_available() else _CrossValidationConstants.cpu_device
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
            Dictionary containing ``run_directory``, ``folds``, ``aggregate``, ``metrics_path``, and ``report_path``.
        """
        self._prepare_run()
        self._prepare_folds()
        self._run_folds()
        aggregate_summary = self._aggregate()

        return {
            "run_directory" : str(self.run_directory),
            "folds"         : self.fold_records,
            "aggregate"     : aggregate_summary["aggregate"],
            "metrics_path"  : aggregate_summary["metrics_path"],
            "report_path"   : aggregate_summary["report_path"],
        }
