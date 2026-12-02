"""Single-batch overfit sanity gate executed prior to full training."""

from __future__ import annotations

import copy
import json
import math
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses     import dataclass, fields
from pathlib         import Path
from typing          import Any

from torch_geometric.data import Batch

from configuration.shared           import IoNames
from configuration.training.general import OverfitCheckConfig, OverfitCheckSettings, TrainingConfig
from tools.monitoring.logger        import Logger
from tools.runtime.reproducibility  import RngSnapshot
from tools.training.scheduling      import LearningRateScaler


@dataclass(frozen=True)
class _OverfitGateConstants:
    """Fixed literal settings applied during the overfit sanity check."""

    scheduler_type : str = "constant"
    disabled_label : str = "disabled"
    text_encoding  : str = "utf-8"


class FixedEpochDataset:
    """Minimal dataset stub satisfying the trainer's ``set_epoch`` hook."""

    def set_epoch(self, epoch: int) -> None:
        """Ignore epoch updates because the gate repeats a single fixed batch."""
        return None


class RepeatedBatchLoader:
    """Yields the same collated graph batch for a fixed number of optimization steps.

    Attributes:
        batch   : Collated graph batch repeated every iteration.
        steps   : Number of steps yielded per epoch.
        dataset : Stub dataset exposing ``set_epoch``.
    """

    def __init__(self, batch: Batch, steps: int) -> None:
        """Bind a fixed batch and step count.

        Args:
            batch : Collated PyG batch to repeat.
            steps : Number of repetitions per epoch.
        """
        self.batch   = batch
        self.steps   = int(steps)
        self.dataset = FixedEpochDataset()

    def __len__(self) -> int:
        """Return the number of repeated steps per epoch."""
        return self.steps

    def __iter__(self) -> Iterator[Batch]:
        """Yield the fixed batch ``self.steps`` times."""
        for _ in range(self.steps):
            yield self.batch


class OverfitCheck:
    """Verifies that a model can overfit a tiny unregularized batch before training.

    Attributes:
        config             : Overfit check configuration.
        run_directory      : Root directory of the active training run.
        metadata_directory : Run metadata directory where ``overfit_report.json`` is saved.
        logger             : Logger receiving progress and verdict tables.
        work_directory     : Temporary working directory for gate checkpoints.
        report_path        : Destination path for ``overfit_report.json``.
        overrides          : Record of regularization settings disabled for the gate.
        rng                : RNG snapshot restored once the gate finishes, or ``None`` if disabled.
    """

    def __init__(
        self,
        config             : OverfitCheckConfig,
        run_directory      : Path | str,
        metadata_directory : Path | str,
        logger             : Logger,
    ) -> None:
        """Initialize the overfit gate and capture RNG state when enabled.

        Args:
            config             : Gate thresholds and step budget configuration.
            run_directory      : Run directory hosting the temporary work folder.
            metadata_directory : Metadata directory receiving the JSON report.
            logger             : Logger for gate diagnostics.
        """
        self.config             = config
        self.run_directory      = Path(run_directory)
        self.metadata_directory = Path(metadata_directory)
        self.logger             = logger

        self.work_directory = self.run_directory / IoNames.overfit_check_dir
        self.report_path    = self.metadata_directory / IoNames.overfit_report_file
        self.rng            = RngSnapshot() if config.enabled else None

        self.overrides : dict[str, object] = {}

    @property
    def enabled(self) -> bool:
        """Return whether the overfit check is enabled."""
        return bool(self.config.enabled)

    @property
    def epoch_steps(self) -> int:
        """Return the number of optimization steps executed per gate epoch."""
        return min(self.config.steps_per_epoch, self.config.max_steps)

    @property
    def planned_epochs(self) -> int:
        """Return the number of gate epochs required to cover ``max_steps``."""
        return math.ceil(self.config.max_steps / self.epoch_steps)

    def sanitized_training_config(self, training_config: TrainingConfig) -> TrainingConfig:
        """Return a deep copy of ``training_config`` with regularization and schedules disabled.

        Args:
            training_config : Full training configuration to sanitize for the gate.

        Returns:
            Sanitized ``TrainingConfig`` copy suitable for rapid overfitting.
        """
        config = copy.deepcopy(training_config)

        config.loop.epochs               = self.planned_epochs
        config.loop.validation_frequency = self.planned_epochs
        config.loop.use_ema              = False
        config.loop.resume               = False
        config.loop.tuning_mode          = True

        config.optimizer.weight_decay_regression_head = 0.0
        config.optimizer.weight_decay_pool            = 0.0
        config.optimizer.weight_decay_encoder         = 0.0

        config.warmup.warmup_enabled       = False
        config.scheduler.type              = _OverfitGateConstants.scheduler_type
        config.early_stopping.patience     = self.planned_epochs + 1
        config.early_stopping.restore_best = False
        config.resources.enabled           = False
        config.memory.reserve_vram         = False

        gate_batch = LearningRateScaler(config.optimizer, config.loop).pin_to_effective_batch()

        self.record("optimizer.weight_decay",         0.0)
        self.record("optimizer.reference_batch_size", gate_batch)
        self.record("loop.use_ema",                   False)
        self.record("warmup.warmup_enabled",          False)
        self.record("scheduler.type",                 _OverfitGateConstants.scheduler_type)
        self.record("early_stopping.restore_best",    False)

        return config

    def sanitized_model_overrides(self, model_config: object, model_overrides: Mapping[str, Any]) -> dict[str, Any]:
        """Return model overrides with every dropout and drop-path parameter zeroed.

        Args:
            model_config    : Dataclass instance defining architecture fields.
            model_overrides : Existing model keyword overrides.

        Returns:
            Copy of ``model_overrides`` with dropout-like fields set to ``0.0``.
        """
        overrides = dict(model_overrides)

        for field_definition in fields(model_config):
            if not field_definition.name.endswith(OverfitCheckSettings.dropout_suffixes):
                continue

            overrides[field_definition.name] = 0.0
            self.record(f"model.{field_definition.name}", 0.0)

        return overrides

    def _gate_batch(self, train_dataset: Any) -> tuple[Batch, list[int]]:
        """Sample evenly spaced training graphs with augmentation temporarily disabled.

        Args:
            train_dataset : Indexable training dataset (cached or live).

        Returns:
            Tuple of the collated ``Batch`` and the selected dataset indices.
        """
        parts = [train_dataset, getattr(train_dataset, "base_dataset", None)]
        saved = [(part, part.augmentation) for part in parts if getattr(part, "augmentation", None) is not None]

        for part, _augmentation in saved:
            part.augmentation = None

        try:
            n_examples = min(self.config.n_examples, len(train_dataset))
            indices    = [(index * len(train_dataset)) // n_examples for index in range(n_examples)]
            items      = [train_dataset[index] for index in indices]
        finally:
            for part, augmentation in saved:
                part.augmentation = augmentation

        self.record("augmentation", _OverfitGateConstants.disabled_label)

        return Batch.from_data_list(items), indices

    def record(self, key: str, value: object) -> None:
        """Record a sanitized setting override for inclusion in the gate report."""
        self.overrides[key] = value

    def _verdict(self, train_losses: Sequence[float]) -> dict[str, Any]:
        """Evaluate pass/fail statistics from the gate training loss curve.

        Args:
            train_losses : Sequence of per-epoch training losses recorded during the gate.

        Returns:
            Dictionary summarizing pass status, initial/best/final losses, and loss ratio.
        """
        initial = float(train_losses[0])
        best    = float(min(train_losses))
        final   = float(train_losses[-1])
        ratio   = best / initial if initial > 0 else 0.0
        passed  = best <= self.config.stop_threshold or ratio <= self.config.pass_loss_ratio

        return {
            "passed"       : passed,
            "initial_loss" : initial,
            "best_loss"    : best,
            "final_loss"   : final,
            "loss_ratio"   : ratio,
        }

    def _write_report(self, verdict: Mapping[str, Any], train_losses: Sequence[float], indices: Sequence[int], duration_s: float) -> None:
        """Write the structured overfit check report to ``self.report_path``.

        Args:
            verdict      : Verdict dictionary produced by ``_verdict``.
            train_losses : Per-epoch gate training losses.
            indices      : Dataset indices included in the fixed gate batch.
            duration_s   : Elapsed wall-clock time in seconds.
        """
        report = {
            **verdict,
            "n_examples"          : len(indices),
            "example_indices"     : list(indices),
            "max_steps"           : self.config.max_steps,
            "steps_per_epoch"     : self.epoch_steps,
            "epochs_run"          : len(train_losses),
            "steps_run"           : len(train_losses) * self.epoch_steps,
            "pass_loss_ratio"     : self.config.pass_loss_ratio,
            "stop_threshold"      : self.config.stop_threshold,
            "epoch_losses"        : [float(loss) for loss in train_losses],
            "sanitized_overrides" : self.overrides,
            "duration_s"          : duration_s,
        }

        self.report_path.parent.mkdir(parents=True, exist_ok=True)
        self.report_path.write_text(json.dumps(report, indent=IoNames.json_indent), encoding=_OverfitGateConstants.text_encoding)

    def _cleanup(self) -> None:
        """Delete temporary gate checkpoint artifacts and remove the work folder if empty."""
        for name in (IoNames.best_model_file, IoNames.trainer_state_file, IoNames.completion_file):
            (self.work_directory / name).unlink(missing_ok=True)

        if self.work_directory.is_dir() and not any(self.work_directory.iterdir()):
            self.work_directory.rmdir()

    def _emit(self, verdict: Mapping[str, Any]) -> None:
        """Log the overfit verdict table and abort training if the gate failed.

        Args:
            verdict : Verdict dictionary produced by ``_verdict``.

        Raises:
            RuntimeError : If ``verdict['passed']`` is ``False``.
        """
        self.logger.section("[Overfit Check Verdict]")
        self.logger.kv_table({
            "Passed"       : verdict["passed"],
            "Initial Loss" : f"{verdict['initial_loss']:.6f}",
            "Best Loss"    : f"{verdict['best_loss']:.6f}",
            "Loss Ratio"   : f"{verdict['loss_ratio']:.4f}",
            "Pass Ratio"   : self.config.pass_loss_ratio,
            "Report"       : str(self.report_path),
        })

        if not verdict["passed"]:
            raise RuntimeError(f"Overfit check failed: best loss {verdict['best_loss']:.6f} vs initial {verdict['initial_loss']:.6f} (ratio {verdict['loss_ratio']:.4f} > {self.config.pass_loss_ratio}); the model cannot fit {self.config.n_examples} examples with regularization disabled, so normal training was aborted.")

        self.logger.subsection("Overfit check passed; continuing with normal training.")

    def run(self, trainer: Any, train_dataset: Any) -> dict[str, Any]:
        """Run the overfit check on a sanitized trainer and restore RNG state afterward.

        Args:
            trainer       : Sanitized ``Trainer`` instance prepared for the gate.
            train_dataset : Training dataset from which the fixed batch is drawn.

        Returns:
            Verdict dictionary describing the gate outcome.

        Raises:
            RuntimeError : If the model fails to reach the configured overfit criteria.
        """
        self.work_directory.mkdir(parents=True, exist_ok=True)

        start          = time.perf_counter()
        batch, indices = self._gate_batch(train_dataset)
        loader         = RepeatedBatchLoader(batch, self.epoch_steps)

        self.logger.section("[Overfit Check]")
        self.logger.kv_table({
            "Examples"        : self.config.n_examples,
            "Max Steps"       : self.config.max_steps,
            "Steps per Epoch" : self.epoch_steps,
            "Pass Ratio"      : self.config.pass_loss_ratio,
            "Stop Threshold"  : self.config.stop_threshold,
            "Work Directory"  : str(self.work_directory),
            "Sanitized"       : ", ".join(sorted(self.overrides)),
        })

        try:
            summary = trainer.train(loader, loader)
        finally:
            if self.rng is not None:
                self.rng.restore()

        verdict = self._verdict(summary["train_losses"])

        self._write_report(verdict, summary["train_losses"], indices, time.perf_counter() - start)
        self._cleanup()
        self._emit(verdict)

        return verdict
