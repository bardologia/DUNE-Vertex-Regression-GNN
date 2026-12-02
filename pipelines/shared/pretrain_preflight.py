"""Pre-training batch-size and DataLoader preflight wrapper."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

import torch

from configuration.shared           import IoNames, LogSettings
from configuration.training.general import PretrainConfig, TrainingLoopConfig
from tools.monitoring.logger        import Logger
from tools.training.pretraining     import PretrainContext, PretrainOrchestrator, TrainStepMemoryProbe, TrainerFeed


@dataclass(frozen=True)
class _PreflightDevices:
    """Device names used when probing training memory and loader throughput."""

    cuda : str = "cuda"
    cpu  : str = "cpu"


class PretrainPreflight:
    """Runs optional batch-size discovery and DataLoader tuning before full training.

    Attributes:
        pretrain      : Pretrain probe settings.
        loop          : Training loop settings updated in place by the orchestrator.
        build_trainer : Factory returning ``(trainer, dataset, model)`` for a probe logger.
        run_directory : Run directory under which preflight artifacts are written.
        label         : Optional human-readable model label for reports.
    """

    def __init__(
        self,
        pretrain_config : PretrainConfig,
        loop_config     : TrainingLoopConfig,
        build_trainer   : Callable[[Logger], tuple[Any, object, torch.nn.Module]],
        run_directory   : Path | str,
        label           : str | None = None,
    ) -> None:
        """Initialize the preflight runner.

        Args:
            pretrain_config : Configuration controlling batch-size and loader probes.
            loop_config     : Training loop configuration receiving resolved settings.
            build_trainer   : Callable returning ``(trainer, dataset, model)`` for probing.
            run_directory   : Directory where preflight logs and reports are stored.
            label           : Optional model identifier recorded in the preflight report.
        """
        self.pretrain      = pretrain_config
        self.loop          = loop_config
        self.build_trainer = build_trainer
        self.run_directory = Path(run_directory)
        self.label         = label

    def _enabled(self) -> bool:
        """Return whether either batch-size discovery or loader tuning is enabled."""
        return bool(self.pretrain.find_batch_size or self.pretrain.tune_loader)

    def _build_context(self, logger: Logger, device: torch.device) -> PretrainContext:
        """Build a fresh trainer, dataset, model, and memory probe context.

        Args:
            logger : Logger bound to the preflight log directory.
            device : Torch device used for the probe steps.

        Returns:
            Populated ``PretrainContext`` for ``PretrainOrchestrator``.
        """
        trainer, dataset, model = self.build_trainer(logger)
        trainer.model.train()

        feed       = TrainerFeed(trainer)
        context_gb = TrainStepMemoryProbe.measure_context(device)

        return PretrainContext(
            dataset        = dataset,
            model          = model,
            to_model_input = feed.to_model_input,
            forward_loss   = feed.forward_loss,
            trial_step     = TrainStepMemoryProbe(trainer, dataset, self.pretrain.measure_steps, device, context_gb, self.pretrain.seed),
            device         = device,
            use_amp        = trainer.use_amp,
            context_gb     = context_gb,
            on_oom         = lambda: self._release(trainer),
        )

    def _release(self, trainer: Any) -> None:
        """Zero optimizer gradients and clear cached CUDA allocations after an OOM."""
        trainer.optimizer.zero_grad(set_to_none=True)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def run(self) -> None:
        """Execute enabled preflight probes and persist the resulting report."""
        if not self._enabled():
            return

        result_dir = self.run_directory / IoNames.pretrain_dir
        result_dir.mkdir(parents=True, exist_ok=True)

        logger = Logger(log_dir=str(result_dir / IoNames.logs_dir), name=IoNames.pretrain_log, level=LogSettings.level)
        device = torch.device(_PreflightDevices.cuda if torch.cuda.is_available() else _PreflightDevices.cpu)

        orchestrator = PretrainOrchestrator(
            pretrain_config = self.pretrain,
            training_config = self.loop,
            build_context   = lambda: self._build_context(logger, device),
            logger          = logger,
            label           = self.label,
            result_dir      = result_dir,
        )

        try:
            orchestrator.run()
        finally:
            logger.close()
