"""Resumable execution stages for the model-zoo benchmark pipeline."""

from __future__ import annotations

import json
import time
import traceback
from collections.abc import Iterable, Mapping, Sequence
from copy            import deepcopy
from dataclasses     import asdict, dataclass
from pathlib         import Path
from typing          import Any

import numpy as np
import torch
from torch.utils.data       import Dataset, Subset
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.benchmark.general import BenchmarkConfig
from configuration.data.general      import CoordinateAxes
from configuration.entry             import TrainEntryConfig
from configuration.shared            import IoNames
from configuration.training.general  import TrainingConfig
from models                          import get_model
from pipelines.benchmark.results     import ComparisonReport, TrialCollector
from pipelines.benchmark.sizing      import MaxBatchProbe, ModelSizer
from pipelines.dataset.normalization import NormalizationStats
from pipelines.dataset.pipeline      import DatasetPipeline
from pipelines.inference.scoring     import InferenceMetrics, Predictor
from pipelines.shared.run_metadata   import LightweightRunContext, TrainingRunMetadata
from pipelines.training.trainer      import OptimizerOverrideApplier, Trainer
from tools.monitoring.logger         import Logger
from tools.training.scheduling       import LearningRateScaler


@dataclass(frozen=True)
class _StageStatus:
    """Status labels and fallback device literal shared across benchmark stages."""

    passed          : str = "PASS"
    failed          : str = "FAIL"
    done            : str = "DONE"
    training_failed : str = "FAILED"
    cpu_device      : str = "cpu"


class BenchmarkStage:
    """Base resumable per-model benchmark stage backed by a JSON ledger.

    Attributes:
        config             : Full benchmark configuration.
        run_directory      : Root directory of the benchmark run.
        pipeline_directory : Subdirectory holding stage JSON ledgers and state.
        logger             : Logger instance for stage progress and diagnostics.
        models             : Ordered list of architecture names processed by the stage.
        model_overrides    : Base per-model instantiation kwargs.
        explicit_paths     : CLI-overridden config keys protected from model defaults.
        size_records       : Capacity-matching records providing width overrides when active.
        stats              : Normalization statistics assigned by training-aware subclasses.
    """

    RESULT_FILE : str | None = None

    def __init__(self, config: BenchmarkConfig, run_directory: Path | str, pipeline_directory: Path | str, logger: Logger, models: Sequence[str], model_overrides: Mapping[str, Mapping[str, Any]], explicit_paths: Iterable[str] | None) -> None:
        """Initialize shared benchmark stage paths, models, and override mappings.

        Args:
            config             : Benchmark configuration object.
            run_directory      : Root output directory for the benchmark run.
            pipeline_directory : Directory containing stage JSON result files.
            logger             : Logger for stage banners and model logs.
            models             : Ordered sequence of architecture names.
            model_overrides    : Per-model base keyword overrides for ``get_model``.
            explicit_paths     : Explicit user CLI config paths preserved during overrides.
        """
        self.config             = config
        self.run_directory      = Path(run_directory)
        self.pipeline_directory = Path(pipeline_directory)
        self.logger             = logger
        self.models             = list(models)
        self.model_overrides    = {model_name: dict(overrides) for model_name, overrides in model_overrides.items()}
        self.explicit_paths     = set(explicit_paths) if explicit_paths is not None else set()

        self.size_records : Mapping[str, Mapping[str, Any]] = {}
        self.stats        : NormalizationStats | None       = None

    def _prepare(self) -> None:
        """Initialize stage-specific state prior to iterating over models."""
        return None

    def _load_existing(self) -> dict[str, dict[str, Any]]:
        """Load persisted stage records from disk when resuming is enabled."""
        path = self._result_path()
        if self.config.resume and path.exists():
            return json.loads(path.read_text(encoding="utf-8"))
        return {}

    def _reusable(self, record: Mapping[str, Any]) -> bool:
        """Return whether a cached per-model record can be reused on resume."""
        return True

    def _compute(self, model_name: str) -> dict[str, Any]:
        """Compute and return the stage record for one model architecture."""
        raise NotImplementedError

    def _save(self, records: Mapping[str, Mapping[str, Any]]) -> None:
        """Persist the current stage records dictionary to disk."""
        self._result_path().write_text(json.dumps(records, indent=IoNames.json_indent), encoding="utf-8")

    def _result_path(self) -> Path:
        """Return the ledger JSON file path for this stage."""
        return self.pipeline_directory / self.RESULT_FILE

    def _build_trainer(self, model_name: str, training_config: TrainingConfig, run_context: LightweightRunContext | TrainingRunMetadata) -> Trainer:
        """Instantiate ``model_name``, apply architecture optimizer defaults, and return a ``Trainer``."""
        model, model_config = get_model(model_name, **self._overrides(model_name))
        OptimizerOverrideApplier(training_config, model_config, self.explicit_paths, self.logger).run()
        return Trainer(model, self.stats, training_config, run_context)

    def _overrides(self, model_name: str) -> dict[str, Any]:
        """Merge base dataset overrides with size-matched width overrides when available."""
        size_overrides = self.size_records[model_name]["overrides"] if model_name in self.size_records else {}
        return {**self.model_overrides[model_name], **size_overrides}

    def run(self) -> dict[str, dict[str, Any]]:
        """Execute the stage across all models, reusing valid cached entries on resume.

        Returns:
            Mapping from model name to its completed stage record.
        """
        self._prepare()

        records = {model_name: record for model_name, record in self._load_existing().items() if self._reusable(record)}
        for model_name in self.models:
            if model_name in records:
                self.logger.info(f"{model_name}: cached result reused")
                continue

            records[model_name] = self._compute(model_name)
            self._save(records)

        return records


class SizeMatchStage(BenchmarkStage):
    """Benchmark stage matching every candidate architecture to the reference parameter budget."""

    RESULT_FILE : str = IoNames.size_match_file

    def _prepare(self) -> None:
        """Construct ``ModelSizer`` and measure the reference architecture parameter count."""
        self.sizer  = ModelSizer(self.config, self.logger, self.model_overrides)
        self.target = self.sizer.reference_count()
        self.logger.section("[Benchmark | Capacity Matching]")
        self.logger.subsection(f"Reference '{self.config.size_match.reference_model}': {self.target:,} parameters")

    def _compute(self, model_name: str) -> dict[str, Any]:
        """Match ``model_name`` against ``self.target`` and log parameter deviation and flags."""
        if model_name == self.config.size_match.reference_model:
            parameters = self.target
            result     = {"model": model_name, "width": None, "overrides": dict(self.sizer.model_overrides[model_name]), "parameters": parameters, "target": self.target, "deviation_pct": 0.0, "iterations": 0, "flags": []}
            self.logger.subsection(f"{model_name}: reference ({parameters:,} parameters)")
            return result

        result = asdict(self.sizer.match(model_name, self.target))
        self.logger.subsection(f"{model_name}: {result['parameters']:,} parameters (width {result['width']}, dev {result['deviation_pct']:+.2f} %)")
        for flag in result["flags"]:
            self.logger.warning(f"{model_name}: {flag}")
        return result


class OverfitGateStage(BenchmarkStage):
    """Benchmark gate verifying each architecture can overfit a tiny training subset.

    Attributes:
        dataset : Full training dataset from which the tiny subset is sliced.
        stats   : Normalization statistics used by the trainer.
        gate    : Overfit-gate sample count, epoch count, and convergence settings.
    """

    RESULT_FILE : str = IoNames.overfit_results_file

    def __init__(self, config: BenchmarkConfig, run_directory: Path | str, pipeline_directory: Path | str, logger: Logger, models: Sequence[str], model_overrides: Mapping[str, Mapping[str, Any]], explicit_paths: Iterable[str] | None, dataset: Dataset[Any], stats: NormalizationStats, size_records: Mapping[str, Mapping[str, Any]]) -> None:
        """Initialize the overfit-gate stage with training dataset and size records.

        Args:
            config             : Benchmark configuration containing ``overfit`` settings.
            run_directory      : Root benchmark run directory.
            pipeline_directory : Pipeline state and stage ledger directory.
            logger             : Logger instance.
            models             : Ordered sequence of architecture names.
            model_overrides    : Base per-model instantiation overrides.
            explicit_paths     : User CLI config overrides.
            dataset            : Training graph dataset.
            stats              : Fitted normalization statistics.
            size_records       : Output records from ``SizeMatchStage``.
        """
        super().__init__(config, run_directory, pipeline_directory, logger, models, model_overrides, explicit_paths)
        self.dataset      = dataset
        self.stats        = stats
        self.size_records = size_records
        self.gate         = config.overfit

    def _prepare(self) -> None:
        """Build the tiny training subset and deterministic data loader."""
        self.logger.section("[Benchmark | Overfit Gate]")
        subset_size = min(self.gate.sample_count, len(self.dataset))
        self.subset = Subset(self.dataset, list(range(subset_size)))
        self.loader = GraphDataLoader(self.subset, batch_size=self.gate.batch_size, shuffle=True)

    def _reusable(self, record: Mapping[str, Any]) -> bool:
        """Reuse only previously passing overfit-gate records."""
        return record["status"] == _StageStatus.passed

    def _train_tiny(self, model_name: str) -> float | None:
        """Train ``model_name`` on the tiny subset and return its final training loss.

        Args:
            model_name : Architecture name to train on the overfit subset.

        Returns:
            Final epoch training loss, or ``None`` if zero epochs ran.
        """
        training_config                  = deepcopy(self.config.training)
        training_config.loop.epochs      = self.gate.epochs
        training_config.loop.batch_size  = self.gate.batch_size
        training_config.loop.tuning_mode = True
        training_config.loop.use_amp     = False

        LearningRateScaler(training_config.optimizer, training_config.loop).pin_to_effective_batch()

        context = LightweightRunContext(self.logger, self.run_directory / IoNames.benchmark_overfit_dir / model_name / IoNames.best_model_file)
        trainer = self._build_trainer(model_name, training_config, context)

        final_loss: float | None = None
        for epoch in range(self.gate.epochs):
            trainer.scheduler.step(epoch)
            trainer._apply_learning_rates()
            final_loss = trainer.train_epoch(self.loader, epoch)
            trainer.scheduler.step_metric(final_loss)

        return final_loss

    def _compute(self, model_name: str) -> dict[str, Any]:
        """Run the overfit check for ``model_name`` and record pass or failure details.

        Args:
            model_name : Architecture name evaluated by the overfit gate.

        Returns:
            Stage record capturing final loss, convergence flag, status, and any error.
        """
        record: dict[str, Any] = {"model": model_name, "status": None, "final_loss": None, "converged": None, "threshold": self.gate.stop_threshold, "error": None}

        try:
            final_loss           = self._train_tiny(model_name)
            record["final_loss"] = float(final_loss) if final_loss is not None else None
            record["converged"]  = bool(record["final_loss"] is not None and record["final_loss"] <= self.gate.stop_threshold)

            if record["final_loss"] is None:
                record["status"] = _StageStatus.failed
                record["error"]  = "overfit gate produced no final loss"
            elif self.gate.require_convergence and not record["converged"]:
                record["status"] = _StageStatus.failed
                record["error"]  = f"final loss {record['final_loss']:.3e} above threshold {self.gate.stop_threshold:.0e}"
            else:
                record["status"] = _StageStatus.passed
        except Exception:
            record["status"] = _StageStatus.failed
            record["error"]  = traceback.format_exc().strip().splitlines()[-1]
            self.logger.error(f"{model_name}: overfit gate failed ({record['error']})")

        status_message = f"{model_name}: {record['status']}"
        if record["final_loss"] is not None:
            status_message += f" (final loss {record['final_loss']:.3e})"
        self.logger.subsection(status_message)
        return record

    def passed(self, records: Mapping[str, Mapping[str, Any]]) -> bool:
        """Return whether every benchmarked model passed the overfit gate."""
        return all(records[model_name]["status"] == _StageStatus.passed for model_name in self.models)


class MaxBatchStage(BenchmarkStage):
    """Benchmark stage probing the maximum fitting VRAM batch size per model.

    Attributes:
        dataset : Training dataset sampled for memory measurement.
        stats   : Normalization statistics used by the probe loss.
    """

    RESULT_FILE : str = IoNames.max_batch_file

    def __init__(self, config: BenchmarkConfig, run_directory: Path | str, pipeline_directory: Path | str, logger: Logger, models: Sequence[str], model_overrides: Mapping[str, Mapping[str, Any]], explicit_paths: Iterable[str] | None, dataset: Dataset[Any], stats: NormalizationStats, size_records: Mapping[str, Mapping[str, Any]]) -> None:
        """Initialize the maximum-batch probe stage.

        Args:
            config             : Benchmark configuration containing ``max_batch`` limits.
            run_directory      : Root benchmark run directory.
            pipeline_directory : Pipeline state and stage ledger directory.
            logger             : Logger instance.
            models             : Ordered sequence of architecture names.
            model_overrides    : Base per-model instantiation overrides.
            explicit_paths     : User CLI config overrides.
            dataset            : Training graph dataset.
            stats              : Fitted normalization statistics.
            size_records       : Output records from ``SizeMatchStage``.
        """
        super().__init__(config, run_directory, pipeline_directory, logger, models, model_overrides, explicit_paths)
        self.dataset      = dataset
        self.stats        = stats
        self.size_records = size_records

    def _prepare(self) -> None:
        """Draw a seeded random subset of training graphs for VRAM batch probing."""
        self.logger.section("[Benchmark | Maximum Batch Size]")
        subset_size = min(self.config.max_batch.sample_count, len(self.dataset))
        selection   = np.random.default_rng(self.config.seed).choice(len(self.dataset), size=subset_size, replace=False)
        self.subset = Subset(self.dataset, selection.tolist())

    def _reusable(self, record: Mapping[str, Any]) -> bool:
        """Reuse only previously passing batch-probe records."""
        return record["status"] == _StageStatus.passed

    def _compute(self, model_name: str) -> dict[str, Any]:
        """Probe maximum batch size for ``model_name`` and log the outcome."""
        probe  = MaxBatchProbe(self.config, model_name, self.subset, self.stats, self.logger, overrides=self._overrides(model_name))
        result = probe.run()

        if result["status"] == _StageStatus.passed:
            self.logger.subsection(f"{model_name}: batch {result['batch_size']} (peak {result['peak_gb']:.2f} GB)")
        else:
            self.logger.subsection(f"{model_name}: {result['status']}")
        return result


class TrainingStage(BenchmarkStage):
    """Benchmark stage training every architecture and scoring it on the held-out test split.

    Attributes:
        datasets          : Train, validation, and test graph datasets.
        stats             : Fitted normalization statistics shared across all models.
        max_batch_records : Probe records supplying per-model batch sizes when enabled.
        split_base_ids    : Persisted base event identifiers per split.
        store_geometry    : Sensor store geometry metadata stamped onto every run.
    """

    RESULT_FILE : str = IoNames.training_results_file

    def __init__(self, config: BenchmarkConfig, run_directory: Path | str, pipeline_directory: Path | str, logger: Logger, models: Sequence[str], model_overrides: Mapping[str, Mapping[str, Any]], explicit_paths: Iterable[str] | None, datasets: Mapping[str, Dataset[Any]], stats: NormalizationStats, size_records: Mapping[str, Mapping[str, Any]], max_batch_records: Mapping[str, Mapping[str, Any]], split_base_ids: Mapping[str, Sequence[int]], store_geometry: Mapping[str, Any]) -> None:
        """Initialize the full benchmark training and evaluation stage.

        Args:
            config             : Benchmark configuration object.
            run_directory      : Root benchmark run directory.
            pipeline_directory : Pipeline state and stage ledger directory.
            logger             : Logger instance.
            models             : Ordered sequence of architecture names.
            model_overrides    : Base per-model instantiation overrides.
            explicit_paths     : User CLI config overrides.
            datasets           : Split-keyed train, validation, and test datasets.
            stats              : Fitted normalization statistics.
            size_records       : Output records from ``SizeMatchStage``.
            max_batch_records  : Output records from ``MaxBatchStage``.
            split_base_ids     : Mapping of split name to base event identifiers.
            store_geometry     : Sensor store geometry fingerprint and channel count.
        """
        super().__init__(config, run_directory, pipeline_directory, logger, models, model_overrides, explicit_paths)
        self.datasets          = datasets
        self.stats             = stats
        self.size_records      = size_records
        self.max_batch_records = max_batch_records
        self.split_base_ids    = split_base_ids
        self.store_geometry    = store_geometry

    def _prepare(self) -> None:
        """Resolve the benchmark training output root and active evaluation device."""
        self.logger.section("[Benchmark | Training]")
        self.training_directory = self.run_directory / IoNames.benchmark_training_dir
        self.device             = self.config.training.loop.device if torch.cuda.is_available() else _StageStatus.cpu_device

    def _reusable(self, record: Mapping[str, Any]) -> bool:
        """Reuse only completed training records that carry test evaluation metrics."""
        return record["status"] == _StageStatus.done and bool(record["metrics"])

    def _batch_size(self, model_name: str) -> int:
        """Resolve the training batch size from max-batch results or the default loop setting."""
        if self.config.benchmark_training.use_measured_batch and model_name in self.max_batch_records:
            record = self.max_batch_records[model_name]
            if record["status"] == _StageStatus.passed and record["batch_size"] is not None:
                return int(record["batch_size"])
        return self.config.training.loop.batch_size

    def _training_config(self, model_name: str) -> TrainingConfig:
        """Build a per-model ``TrainingConfig`` copy with benchmark epoch and batch limits."""
        training_config                 = deepcopy(self.config.training)
        training_config.loop.epochs     = self.config.benchmark_training.epochs
        training_config.loop.batch_size = self._batch_size(model_name)
        return training_config

    def _init_run_metadata(self, model_name: str, training_config: TrainingConfig) -> TrainingRunMetadata:
        """Create per-model run metadata and persist geometry, stats, and split membership."""
        run_metadata = TrainingRunMetadata(training_config, model_name, self.training_directory, run_name=IoNames.benchmark_training_run)
        run_metadata.save_store_geometry(dict(self.store_geometry))
        run_metadata.save_normalization_stats(self.stats)
        run_metadata.save_split({split: list(ids) for split, ids in self.split_base_ids.items()})
        return run_metadata

    def _entry_config(self, model_name: str, training_config: TrainingConfig) -> TrainEntryConfig:
        """Assemble a ``TrainEntryConfig`` snapshot for persisting resolved run settings."""
        entry                 = TrainEntryConfig()
        entry.model_name      = model_name
        entry.model_overrides = self._overrides(model_name)
        entry.seed            = self.config.seed
        entry.dataset         = self.config.dataset
        entry.training        = training_config
        return entry

    def _evaluate(self, model_name: str, run_directory: Path | str) -> dict[str, float | int]:
        """Load the best checkpoint for ``model_name`` and score the held-out test split."""
        checkpoint_path = Path(run_directory) / IoNames.checkpoints_dir / self.config.training.io.checkpoint_name

        model, _    = get_model(model_name, **self._overrides(model_name))
        predictor   = Predictor(model, checkpoint_path, self.stats, self.device, self.logger).prepare()
        test_loader = GraphDataLoader(self.datasets["test"], batch_size=self.config.training.loop.batch_size, shuffle=False)

        predictions, targets, scored = predictor.predict(test_loader)
        return InferenceMetrics(self.logger).compute(predictions, targets, scored, stage=f"benchmark_{model_name}")

    def _write_metrics(self, run_directory: Path | str, metrics: Mapping[str, float | int]) -> Path:
        """Write held-out test metrics into the model's run metadata directory."""
        metrics_path = Path(run_directory) / IoNames.metadata_dir / IoNames.metrics_file
        metrics_path.parent.mkdir(parents=True, exist_ok=True)
        metrics_path.write_text(json.dumps({"unit": CoordinateAxes.unit, "splits": {"test": metrics}}, indent=IoNames.json_indent), encoding="utf-8")
        return metrics_path

    def _train_and_evaluate(self, model_name: str, training_config: TrainingConfig, run_metadata: TrainingRunMetadata) -> dict[str, Any]:
        """Train ``model_name``, evaluate its best checkpoint on test, and return completed fields.

        Args:
            model_name      : Architecture name to train and evaluate.
            training_config : Resolved per-model training configuration.
            run_metadata    : Active metadata writer and run context.

        Returns:
            Dictionary of completion metrics and timing fields to merge into the stage record.
        """
        train_loader, validation_loader, _ = DatasetPipeline.build_loaders(self.datasets, training_config.loop.batch_size, num_workers=training_config.loop.num_workers, pin_memory=training_config.loop.pin_memory, persistent_workers=training_config.loop.persistent_workers, logger=self.logger)

        trainer = self._build_trainer(model_name, training_config, run_metadata)
        run_metadata.save_resolved_config(self._entry_config(model_name, training_config))

        started = time.perf_counter()
        summary = trainer.train(train_loader, validation_loader)
        elapsed = time.perf_counter() - started

        metrics = self._evaluate(model_name, summary["run_directory"])
        self._write_metrics(summary["run_directory"], metrics)
        self.logger.subsection(f"{model_name}: best val loss {summary['best_val_loss']:.4f} in {elapsed:.1f} s | test 3D RMS {metrics['rms_3d']:.4f} m")

        return {
            "status"        : _StageStatus.done,
            "best_val_loss" : summary["best_val_loss"],
            "best_epoch"    : summary["best_epoch"],
            "duration_s"    : float(elapsed),
            "batch_size"    : trainer.learning_rates.effective_batch_size,
            "lr_scale"      : trainer.learning_rates.factor,
            "run_directory" : summary["run_directory"],
            "metrics"       : metrics,
        }

    def _compute(self, model_name: str) -> dict[str, Any]:
        """Run isolated training and evaluation for ``model_name``, recording failures loudly.

        Args:
            model_name : Architecture name trained and scored in this benchmark stage.

        Returns:
            Stage record capturing training status, timing, metrics, and any error.
        """
        record       : dict[str, Any]             = {"model": model_name, "status": None, "best_val_loss": None, "best_epoch": None, "duration_s": None, "batch_size": None, "lr_scale": None, "run_directory": None, "metrics": {}, "error": None}
        run_metadata : TrainingRunMetadata | None = None

        try:
            torch.manual_seed(self.config.seed)
            training_config = self._training_config(model_name)
            run_metadata    = self._init_run_metadata(model_name, training_config)
            record.update(self._train_and_evaluate(model_name, training_config, run_metadata))
        except Exception:
            record["status"] = _StageStatus.training_failed
            record["error"]  = traceback.format_exc().strip().splitlines()[-1]
            self.logger.error(f"{model_name}: training FAILED ({record['error']})")
        finally:
            if run_metadata is not None:
                run_metadata.close()

        return record


class ComparisonStage(BenchmarkStage):
    """Benchmark stage aggregating stage ledgers into Markdown and JSON reports."""

    RESULT_FILE : str = IoNames.benchmark_summary_file

    def run(self) -> dict[str, Any]:
        """Collect all stage results and write the comparison leaderboard and summary files."""
        self.logger.section("[Benchmark | Comparison]")

        collector = TrialCollector(self.pipeline_directory, self.models, self.logger)
        records   = collector.collect()

        output_directory = self.run_directory / IoNames.comparison_dir
        report           = ComparisonReport(records, output_directory, self.config, self.logger)
        written          = report.write_all()

        self.logger.subsection(f"Report written to {written['report_path']}")
        return written
