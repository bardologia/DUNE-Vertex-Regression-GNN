"""Orchestration of preflight batch-size discovery and DataLoader tuning probes."""

from __future__ import annotations

import gc
import json
from collections.abc import Callable
from dataclasses     import dataclass
from pathlib         import Path

import torch
import torch.nn as nn
from torch.utils.data import Dataset

from configuration.shared                    import IoNames
from configuration.training.general          import PretrainConfig, TrainingLoopConfig
from tools.monitoring.logger                 import Logger
from tools.training.pretraining.batch_finder import BatchSizeFinder
from tools.training.pretraining.loader_tuner import LoaderTuner


@dataclass
class PretrainContext:
    """Probe dataset, model, step callbacks, and device handed to preflight tuners."""

    dataset        : Dataset[object]
    model          : nn.Module
    to_model_input : Callable[[object, torch.device], object]
    forward_loss   : Callable[[nn.Module, object], torch.Tensor]
    trial_step     : Callable[[int], float]
    device         : torch.device
    use_amp        : bool                      = False
    context_gb     : float                     = 0.0
    on_oom         : Callable[[], None] | None = None


class TrainerFeed:
    """Adapter exposing trainer batch transfer and loss computation for loader benchmarks."""

    def __init__(self, trainer: object) -> None:
        """Bind the adapter to a trainer exposing a criterion attribute."""
        self.trainer = trainer

    @staticmethod
    def to_model_input(batch: object, device: torch.device) -> object:
        """Transfer a PyG batch onto device asynchronously."""
        return batch.to(device, non_blocking=True)

    def forward_loss(self, model: nn.Module, batch: object) -> torch.Tensor:
        """Run a forward pass through model and return the scalar total_loss tensor."""
        return self.trainer.criterion(model(batch), batch)["total_loss"]


class PretrainOrchestrator:
    """Coordinates enabled preflight probes, mutates loop config in place, and saves a JSON report."""

    def __init__(
        self,
        pretrain_config : PretrainConfig,
        training_config : TrainingLoopConfig,
        build_context   : Callable[[], PretrainContext],
        logger          : Logger,
        label           : str | None        = None,
        result_dir      : str | Path | None = None,
    ) -> None:
        """Initialize the preflight orchestrator.

        Args:
            pretrain_config : Flags and budgets controlling batch-size and loader probes.
            training_config : Training loop configuration updated with resolved settings.
            build_context   : Factory creating a fresh PretrainContext per probe stage.
            logger          : Logger receiving stage banners and resolved values.
            label           : Optional model identifier recorded in the report.
            result_dir      : Optional directory receiving pretrain_report.json.
        """
        self.pretrain   = pretrain_config
        self.training   = training_config
        self.build      = build_context
        self.logger     = logger
        self.label      = label
        self.result_dir : Path | None       = Path(result_dir) if result_dir is not None else None
        self.report     : dict[str, object] = {"model": label, "batch_size": None, "loader": None}

    def _enabled(self) -> bool:
        """Return whether at least one preflight probe stage is enabled."""
        return bool(self.pretrain.find_batch_size or self.pretrain.tune_loader)

    def _find_batch_size(self, context: PretrainContext) -> None:
        """Run BatchSizeFinder and store the largest fitting batch size onto self.training."""
        ceiling = min(self.pretrain.max_batch, len(context.dataset))
        if ceiling < self.pretrain.max_batch:
            self.logger.subsection(f"Ceiling lowered from {self.pretrain.max_batch} to {ceiling}: the dataset holds {len(context.dataset)} samples")

        finder = BatchSizeFinder(
            trial_step = context.trial_step,
            budget_gb  = self.pretrain.vram_budget_gb,
            ceiling    = ceiling,
            device     = context.device,
            logger     = self.logger,
            model_name = self.label,
            context_gb = context.context_gb,
            on_oom     = context.on_oom,
        )

        result = finder.run()

        if result["status"] != "PASS":
            raise SystemExit(f"max batch-size finder failed: {result['error']}")

        self.training.batch_size  = int(result["batch_size"])
        self.report["batch_size"] = result

        self.logger.subsection(f"Resolved batch size: {self.training.batch_size} (peak {result['peak_gb']:.2f} GB of the {result['budget_gb']:.2f} GB budget)")

    def _tune_loader(self, context: PretrainContext) -> None:
        """Run LoaderTuner at the resolved batch size and apply its settings onto self.training."""
        tuner = LoaderTuner(
            dataset          = context.dataset,
            model            = context.model,
            to_model_input   = context.to_model_input,
            forward_loss     = context.forward_loss,
            device           = context.device,
            logger           = self.logger,
            use_amp          = context.use_amp,
            seed             = self.pretrain.seed,
            warmup_batches   = self.pretrain.warmup_batches,
            timed_batches    = self.pretrain.timed_batches,
            worker_counts    = self.pretrain.worker_counts,
            prefetch_factors = self.pretrain.prefetch_factors,
            data_wait_target = self.pretrain.data_wait_target,
        )

        choice = tuner.run(self.training.batch_size)

        if choice is None:
            return

        self.training.num_workers     = int(choice["num_workers"])
        self.training.prefetch_factor = int(choice["prefetch_factor"])
        self.training.pin_memory      = bool(choice["pin_memory"])
        self.report["loader"]         = choice

        self.logger.subsection(f"Resolved loader: workers={self.training.num_workers} prefetch={self.training.prefetch_factor} pin_memory={self.training.pin_memory}")

    def _release_cache(self) -> None:
        """Collect Python garbage and empty the CUDA cache between probe stages."""
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _write_report(self) -> None:
        """Persist self.report as JSON when result_dir is configured."""
        if self.result_dir is None:
            return

        self.result_dir.mkdir(parents=True, exist_ok=True)
        (self.result_dir / IoNames.pretrain_report_file).write_text(json.dumps(self.report, indent=IoNames.json_indent), encoding="utf-8")

    def run(self) -> None:
        """Execute enabled batch-size and DataLoader probes and write the summary report."""
        if not self._enabled():
            return

        if self.pretrain.find_batch_size:
            self.logger.section("[Pretrain] Max batch-size finder")
            self.logger.subsection("Probe run: the dataset and model below belong to the batch-size probe, not the training run.")
            self._find_batch_size(self.build())
            self._release_cache()

        if self.pretrain.tune_loader:
            self.logger.section("[Pretrain] DataLoader tuner")
            self.logger.subsection("Probe run: the dataset and model below belong to the loader-timing probe, not the training run.")
            self._tune_loader(self.build())
            self._release_cache()

        self._write_report()
