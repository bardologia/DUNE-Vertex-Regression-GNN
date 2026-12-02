"""Top-level orchestration for the multi-architecture model-zoo benchmark."""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path
from typing          import Any

import numpy as np
import torch

from configuration.architectures     import ModelConfigRegistry
from configuration.benchmark.general import BenchmarkConfig
from configuration.shared            import IoNames, LogSettings
from pipelines.benchmark.stages      import ComparisonStage, MaxBatchStage, OverfitGateStage, SizeMatchStage, TrainingStage
from pipelines.dataset.pipeline      import DatasetPipeline
from pipelines.shared.store_geometry import StoreGeometryRecord
from tools.monitoring.logger         import Logger
from tools.runtime.config_cli        import ConfigCli


@dataclass(frozen=True)
class _PipelineStatus:
    """Stage identifiers and status strings written to benchmark state files."""

    stage_size_match : str = "size_match"
    stage_overfit    : str = "overfit"
    stage_max_batch  : str = "max_batch"
    stage_training   : str = "training"
    stage_comparison : str = "comparison"
    stage_pipeline   : str = "pipeline"
    completed        : str = "completed"
    failed           : str = "failed"
    aborted          : str = "aborted"
    training_done    : str = "DONE"


class BenchmarkPipeline:
    """Coordinate sizing, overfit gating, batch probing, training, and comparison.

    Attributes:
        config          : Resolved benchmark configuration.
        external_logger : Caller-supplied logger kept open across ``run`` when provided.
        explicit_paths  : CLI-overridden config keys protected from model optimizer defaults.
    """

    def __init__(self, config: BenchmarkConfig, logger: Logger | None = None, explicit_paths: Iterable[str] | None = None) -> None:
        """Initialize the benchmark orchestrator.

        Args:
            config         : Benchmark configuration specifying models and stage settings.
            logger         : Optional pre-configured logger; one is created on disk if omitted.
            explicit_paths : Optional iterable of dotted config paths explicitly set by the user.
        """
        self.config          = config
        self.external_logger = logger
        self.explicit_paths  = set(explicit_paths) if explicit_paths is not None else set()

    def _prepare_run(self) -> None:
        """Seed RNGs, verify resumed geometry, initialize logging, and resolve target models."""
        torch.manual_seed(self.config.seed)
        np.random.seed(self.config.seed)

        stamp                   = datetime.now().strftime(IoNames.run_stamp_format)
        resolved_name           = self.config.run_name if self.config.run_name else stamp
        self.run_directory      = Path(self.config.training.io.log_base_dir) / IoNames.benchmark_run_dir.format(run=resolved_name)
        self.pipeline_directory = self.run_directory / IoNames.benchmark_pipeline_dir

        if self._resumes_stage_results():
            StoreGeometryRecord(self.pipeline_directory).recorded()
        self.pipeline_directory.mkdir(parents=True, exist_ok=True)

        self.logger = self.external_logger if self.external_logger is not None else Logger(log_dir=str(self.run_directory / IoNames.logs_dir), name=IoNames.benchmark_log)
        self.state  = {"run_directory": str(self.run_directory), "stages": {}}

        ConfigCli.save_resolved(self.config, self.pipeline_directory / IoNames.resolved_config_file)

        self.models = [model_name for model_name in ModelConfigRegistry.by_name() if model_name not in set(self.config.skip_models)]

        self.logger.section("[Benchmark Pipeline]")
        self.logger.kv_table({
            "Models"          : len(self.models),
            "Reference"       : self.config.size_match.reference_model,
            "Training epochs" : self.config.benchmark_training.epochs,
            "Resume"          : self.config.resume,
            "Run directory"   : str(self.run_directory),
        }, title="Configuration")

    def _prepare_data(self) -> None:
        """Build shared dataset splits, normalization statistics, and per-model overrides."""
        self.dataset_pipeline     = DatasetPipeline(self.config.dataset, self.logger)
        self.datasets, self.stats = self.dataset_pipeline.run()
        self.store_geometry       = self.dataset_pipeline.store_geometry()

        base_overrides       = self.dataset_pipeline.inject_model_overrides({})
        self.model_overrides = {}
        for model_name in self.models:
            degree_histogram = self.dataset_pipeline.pna_degree_histogram(model_name, self.datasets["train"])
            extra            = {"degree_histogram": degree_histogram} if degree_histogram is not None else {}

            self.model_overrides[model_name] = {**base_overrides, **extra}

    def _record_store_geometry(self) -> None:
        """Verify matching geometry on resume and stamp ``store_geometry.json``."""
        record = StoreGeometryRecord(self.pipeline_directory)
        if self._resumes_stage_results():
            record.require(self.store_geometry)
        record.save(self.store_geometry)

    def _resumes_stage_results(self) -> bool:
        """Return whether resume is enabled and any prior stage result file exists."""
        stages  = (SizeMatchStage, OverfitGateStage, MaxBatchStage, TrainingStage, ComparisonStage)
        results = [self.pipeline_directory / stage.RESULT_FILE for stage in stages]
        return bool(self.config.resume) and any(path.is_file() for path in results)

    def _run_size_match(self) -> dict[str, dict[str, Any]]:
        """Execute the capacity-matching stage when enabled."""
        if not self.config.size_match.enabled:
            return {}

        records = SizeMatchStage(self.config, self.run_directory, self.pipeline_directory, self.logger, self.models, self.model_overrides, self.explicit_paths).run()
        self._mark_stage(_PipelineStatus.stage_size_match, _PipelineStatus.completed)
        return records

    def _run_overfit_gate(self) -> bool:
        """Execute the tiny-subset overfit gate and return whether all models passed."""
        if not self.config.overfit.enabled:
            return True

        stage   = OverfitGateStage(self.config, self.run_directory, self.pipeline_directory, self.logger, self.models, self.model_overrides, self.explicit_paths, self.datasets["train"], self.stats, self.size_records)
        records = stage.run()
        passed  = stage.passed(records)

        self._mark_stage(_PipelineStatus.stage_overfit, _PipelineStatus.completed if passed else _PipelineStatus.failed)
        return passed

    def _run_max_batch(self) -> dict[str, dict[str, Any]]:
        """Execute CUDA maximum-batch probing when enabled and a GPU is available."""
        if not self.config.max_batch.enabled or not torch.cuda.is_available():
            return {}

        records = MaxBatchStage(self.config, self.run_directory, self.pipeline_directory, self.logger, self.models, self.model_overrides, self.explicit_paths, self.datasets["train"], self.stats, self.size_records).run()
        self._mark_stage(_PipelineStatus.stage_max_batch, _PipelineStatus.completed)
        return records

    def _run_training(self) -> dict[str, dict[str, Any]]:
        """Execute full training and test evaluation for every benchmark model."""
        records = TrainingStage(self.config, self.run_directory, self.pipeline_directory, self.logger, self.models, self.model_overrides, self.explicit_paths, self.datasets, self.stats, self.size_records, self.max_batch_records, self.dataset_pipeline.split_base_ids, self.store_geometry).run()
        self._mark_stage(_PipelineStatus.stage_training, _PipelineStatus.completed)
        return records

    def _run_comparison(self) -> dict[str, Any]:
        """Collect all stage ledgers and write the benchmark comparison report."""
        written = ComparisonStage(self.config, self.run_directory, self.pipeline_directory, self.logger, self.models, self.model_overrides, self.explicit_paths).run()
        self._mark_stage(_PipelineStatus.stage_comparison, _PipelineStatus.completed)
        return written

    def _mark_stage(self, stage_name: str, status: str) -> None:
        """Record a timestamped stage transition in ``state.json``."""
        self.state["stages"][stage_name] = {"status": status, "timestamp": datetime.now().strftime(LogSettings.timestamp_format)}
        (self.pipeline_directory / IoNames.benchmark_state_file).write_text(json.dumps(self.state, indent=IoNames.json_indent), encoding="utf-8")

    def run(self) -> dict[str, Any]:
        """Execute all configured benchmark stages and return comparison artifact paths.

        Returns:
            Dictionary containing ``run_directory``, ``report_path``, ``summary_path``,
            and ``ranked`` model records.

        Raises:
            SystemExit : If the overfit gate fails while ``overfit.abort_on_fail`` is enabled.
        """
        self._prepare_run()
        try:
            self._prepare_data()
            self._record_store_geometry()

            self.size_records = self._run_size_match()

            gate_passed = self._run_overfit_gate()
            if not gate_passed and self.config.overfit.abort_on_fail:
                self._mark_stage(_PipelineStatus.stage_pipeline, _PipelineStatus.aborted)
                self.logger.error("Overfit gate failed, benchmark aborted. Inspect the overfit results before retrying.")
                raise SystemExit(1)

            self.max_batch_records = self._run_max_batch()
            self.training_records  = self._run_training()
            comparison             = self._run_comparison()

            self._mark_stage(_PipelineStatus.stage_pipeline, _PipelineStatus.completed)

            self.logger.section("[Benchmark Summary]")
            self.logger.kv_table({
                "Models"  : len(self.models),
                "Trained" : sum(1 for record in self.training_records.values() if record["status"] == _PipelineStatus.training_done),
                "Report"  : comparison["report_path"],
            }, title="Done")

            return {"run_directory": str(self.run_directory), "report_path": comparison["report_path"], "summary_path": comparison["summary_path"], "ranked": comparison["ranked"]}
        finally:
            if self.external_logger is None:
                self.logger.close()
