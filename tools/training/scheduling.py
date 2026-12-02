"""Step-wise warmup, epoch/plateau learning-rate scheduling, and batch-size LR scaling."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

from configuration.tools            import SchedulerSettings
from configuration.training.general import OptimizerConfig, TrainingConfig, TrainingLoopConfig
from tools.monitoring.logger        import Logger
from tools.monitoring.tracker       import Tracker


class Warmup:
    """Computes multiplicative learning-rate warmup factors over initial optimizer steps."""

    def __init__(self, config: TrainingConfig, logger: Logger, tracker: Tracker) -> None:
        """Initialize warmup state from training configuration and log active parameters.

        Args:
            config  : Training configuration containing warmup settings.
            logger  : Logger receiving warmup summary tables and completion notices.
            tracker : TensorBoard tracker retained for interface consistency.
        """
        self.config  = config
        self.logger  = logger
        self.tracker = tracker

        self.warmup_steps        = self.config.warmup.warmup_steps
        self.warmup_start_factor = self.config.warmup.warmup_start_factor
        self.enabled             = self.config.warmup.warmup_enabled
        self.mode                = self.config.warmup.warmup_mode
        self.poly_power          = self.config.warmup.warmup_poly_power

        self.reset()

        self.logger.section("[Warmup Scheduler]")
        self.logger.kv_table({
            "Enabled"      : self.enabled,
            "Steps"        : self.warmup_steps,
            "Mode"         : self.mode,
            "Start Factor" : self.warmup_start_factor,
        })

    def reset(self) -> None:
        """Reset step counter and completion flags to step zero."""
        self.current_step       : int  = 0
        self.warmup_finished    : bool = False
        self._logged_completion : bool = False

    def factor(self) -> float:
        """Return the current multiplicative warmup factor in [warmup_start_factor, 1.0]."""
        if not self.enabled or self.warmup_steps <= 0:
            return 1.0

        if self.current_step >= self.warmup_steps:
            return 1.0

        progress     = self.current_step / self.warmup_steps
        start_factor = self.warmup_start_factor

        if self.mode == "cosine":
            cosine_factor = (1.0 - math.cos(math.pi * progress)) / 2.0
            return start_factor + (1.0 - start_factor) * cosine_factor

        if self.mode == "exponential":
            if start_factor <= 0:
                return progress
            return start_factor ** (1.0 - progress)

        if self.mode == "polynomial":
            return start_factor + (1.0 - start_factor) * (progress ** self.poly_power)

        if self.mode == "linear":
            return start_factor + (1.0 - start_factor) * progress

        raise ValueError(f"Unknown warmup mode '{self.mode}'")

    def step(self) -> float:
        """Advance the warmup step counter by one and return the updated factor."""
        if not self.enabled or self.warmup_steps <= 0:
            self.warmup_finished = True
            return 1.0

        if self.warmup_finished:
            return 1.0

        self.current_step += 1
        factor             = self.factor()

        if self.current_step >= self.warmup_steps:
            self.warmup_finished = True
            if not self._logged_completion:
                self.logger.info(f"Warmup completed at step {self.current_step}.")
                self._logged_completion = True

        return factor

    def is_finished(self) -> bool:
        """Return whether warmup has completed or is disabled."""
        return self.warmup_finished or not self.enabled or self.warmup_steps <= 0

    def state_dict(self) -> dict[str, int | bool]:
        """Serialize warmup step counter and completion state."""
        return {
            "current_step"      : self.current_step,
            "warmup_finished"   : self.warmup_finished,
            "logged_completion" : self._logged_completion,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore warmup step counter and completion state from state."""
        self.current_step       = int(state["current_step"])
        self.warmup_finished    = bool(state["warmup_finished"])
        self._logged_completion = bool(state["logged_completion"])


class Scheduler:
    """Computes per-group learning rates across epoch-based and plateau-triggered schedules."""

    def __init__(self, base_lrs: Sequence[float], warmup: Warmup | None, config: TrainingConfig, logger: Logger, tracker: Tracker) -> None:
        """Initialize the learning-rate scheduler and log its resolved schedule parameters.

        Args:
            base_lrs : Initial per-group learning rates.
            warmup   : Optional Warmup controller applied multiplicatively while active.
            config   : Training configuration containing scheduler and loop settings.
            logger   : Logger receiving schedule tables and plateau reduction notices.
            tracker  : TensorBoard tracker retained for interface consistency.
        """
        self.config  = config
        self.warmup  = warmup
        self.logger  = logger
        self.tracker = tracker

        self.base_lrs       : list[float] = list(base_lrs)
        self.scheduler_type : str         = self.config.scheduler.type

        self.plateau_mode      = self.config.scheduler.mode
        self.plateau_factor    = float(self.config.scheduler.factor)
        self.plateau_patience  = int(self.config.scheduler.patience)
        self.plateau_threshold = float(self.config.scheduler.threshold)
        self.plateau_cooldown  = int(self.config.scheduler.cooldown)
        self.plateau_min_lr    = float(self.config.scheduler.min_lr)

        self.reset()
        self._log_scheduler_info()

    def reset(self, epoch_offset: int = 0) -> None:
        """Reset current learning rates, epoch offset, and plateau tracking counters."""
        self._epoch_offset    : int         = int(epoch_offset)
        self.current_lrs      : list[float] = list(self.base_lrs)
        self.best_metric      : float       = math.inf if self.plateau_mode == "min" else -math.inf
        self.num_bad_epochs   : int         = 0
        self.cooldown_counter : int         = 0

    def _log_scheduler_info(self) -> None:
        """Log active scheduler type, base learning rates, and mode-specific hyperparameters."""
        self.logger.section("[Learning Rate Scheduler]")
        info: dict[str, object] = {
            "Scheduler Type" : self.scheduler_type,
            "Base LRs"       : self.base_lrs,
        }

        if self.scheduler_type in ("cosine_annealing", "linear", "polynomial", "exponential", "step"):
            info["T_max"]   = max(1, int(self.config.loop.epochs))
            info["Eta Min"] = self.config.scheduler.eta_min

        if self.scheduler_type == "polynomial":
            info["Power"] = self.config.scheduler.power

        if self.scheduler_type == "step":
            info["Step Size"] = self.config.scheduler.step_size
            info["Gamma"]     = self.config.scheduler.gamma

        if self.scheduler_type == "reduce_on_plateau":
            info["Mode"]      = self.plateau_mode
            info["Factor"]    = self.plateau_factor
            info["Patience"]  = self.plateau_patience
            info["Threshold"] = self.plateau_threshold
            info["Cooldown"]  = self.plateau_cooldown
            info["Min LR"]    = self.plateau_min_lr

        info["Warmup Enabled"] = self.warmup.enabled if self.warmup is not None else False
        self.logger.kv_table(info)

    def _cosine_annealing(self, epoch: int) -> list[float]:
        """Evaluate cosine-annealed learning rates at epoch."""
        return self._decayed(0.5 * (1.0 + math.cos(math.pi * self._progress(epoch))))

    def _linear(self, epoch: int) -> list[float]:
        """Evaluate linearly decayed learning rates at epoch."""
        return self._decayed(1.0 - self._progress(epoch))

    def _polynomial(self, epoch: int) -> list[float]:
        """Evaluate polynomially decayed learning rates at epoch."""
        return self._decayed((1.0 - self._progress(epoch)) ** float(self.config.scheduler.power))

    def _decayed(self, factor: float) -> list[float]:
        """Interpolate every group learning rate between eta_min and base_lrs by factor."""
        eta_min = float(self.config.scheduler.eta_min)
        return [eta_min + (base_learning_rate - eta_min) * factor for base_learning_rate in self.base_lrs]

    def _exponential(self, epoch: int) -> list[float]:
        """Evaluate exponentially decayed learning rates targeting eta_min at the final epoch."""
        eta_min = float(self.config.scheduler.eta_min)
        ratio   = max(eta_min / max(self.base_lrs[0], SchedulerSettings.learning_rate_floor), SchedulerSettings.decay_ratio_floor)
        return [base_learning_rate * ratio ** self._progress(epoch) for base_learning_rate in self.base_lrs]

    def _progress(self, epoch: int) -> float:
        """Map zero-based epoch index onto normalized schedule progress in [0.0, 1.0]."""
        maximum_epochs = max(1, int(self.config.loop.epochs))
        return min(1.0, epoch / max(1, maximum_epochs - 1))

    def _step_decay(self, epoch: int) -> list[float]:
        """Evaluate step-decayed learning rates floored at eta_min."""
        step_size = max(1, int(self.config.scheduler.step_size))
        decayed   = float(self.config.scheduler.gamma) ** (epoch // step_size)
        return [max(base_learning_rate * decayed, float(self.config.scheduler.eta_min)) for base_learning_rate in self.base_lrs]

    def _constant(self) -> list[float]:
        """Return unmodified copies of base_lrs."""
        return list(self.base_lrs)

    def _lrs_for(self, epoch: int) -> list[float]:
        """Dispatch epoch-based schedule evaluation by self.scheduler_type.

        Args:
            epoch : Zero-based epoch index relative to _epoch_offset.

        Returns:
            List of per-group learning rates.

        Raises:
            ValueError : If self.scheduler_type is not a supported schedule name.
        """
        if self.scheduler_type == "cosine_annealing":
            return self._cosine_annealing(epoch)

        if self.scheduler_type == "linear":
            return self._linear(epoch)

        if self.scheduler_type == "polynomial":
            return self._polynomial(epoch)

        if self.scheduler_type == "exponential":
            return self._exponential(epoch)

        if self.scheduler_type == "step":
            return self._step_decay(epoch)

        if self.scheduler_type == "constant":
            return self._constant()

        if self.scheduler_type == "reduce_on_plateau":
            return list(self.current_lrs)

        raise ValueError(f"Unknown scheduler type '{self.scheduler_type}'")

    def step(self, epoch: int) -> list[float]:
        """Update and return per-group learning rates for epoch."""
        self.current_lrs = self._lrs_for(epoch - self._epoch_offset)
        return list(self.current_lrs)

    def _is_improvement(self, metric: float) -> bool:
        """Return whether metric improves over best_metric beyond the relative plateau threshold."""
        if self.plateau_mode == "min":
            return metric < self.best_metric * (1.0 - self.plateau_threshold)
        return metric > self.best_metric * (1.0 + self.plateau_threshold)

    def _reduce_lrs(self) -> None:
        """Multiply current learning rates by plateau_factor, floored at plateau_min_lr."""
        reduced_lrs = [max(learning_rate * self.plateau_factor, self.plateau_min_lr) for learning_rate in self.current_lrs]

        if reduced_lrs == self.current_lrs:
            return

        self.current_lrs = reduced_lrs
        self.logger.info(f"Plateau detected after {self.plateau_patience} stagnant epochs; reducing learning rates to {[round(learning_rate, 8) for learning_rate in reduced_lrs]}.")

    def step_metric(self, metric: float) -> list[float]:
        """Update plateau tracking counters from validation metric and reduce LRs when stagnant."""
        if self.scheduler_type != "reduce_on_plateau":
            return list(self.current_lrs)

        if self._is_improvement(metric):
            self.best_metric    = metric
            self.num_bad_epochs = 0
        else:
            self.num_bad_epochs += 1

        if self.cooldown_counter > 0:
            self.cooldown_counter -= 1
            self.num_bad_epochs    = 0

        if self.num_bad_epochs > self.plateau_patience:
            self._reduce_lrs()
            self.cooldown_counter = self.plateau_cooldown
            self.num_bad_epochs   = 0

        return list(self.current_lrs)

    def effective_lrs(self) -> list[float]:
        """Return current learning rates multiplied by the active warmup factor if unfinished."""
        if self.warmup is not None and not self.warmup.is_finished():
            warmup_factor = self.warmup.factor()
            return [learning_rate * warmup_factor for learning_rate in self.current_lrs]

        return list(self.current_lrs)

    def state_dict(self) -> dict[str, object]:
        """Serialize current learning rates, epoch offset, and plateau counters."""
        return {
            "current_lrs"      : list(self.current_lrs),
            "epoch_offset"     : self._epoch_offset,
            "best_metric"      : self.best_metric,
            "num_bad_epochs"   : self.num_bad_epochs,
            "cooldown_counter" : self.cooldown_counter,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore scheduler learning rates and plateau counters from state."""
        self.current_lrs      = list(state["current_lrs"])
        self._epoch_offset    = int(state["epoch_offset"])
        self.best_metric      = float(state["best_metric"])
        self.num_bad_epochs   = int(state["num_bad_epochs"])
        self.cooldown_counter = int(state["cooldown_counter"])


class LearningRateScaler:
    """Linearly scales module learning rates by effective_batch_size / reference_batch_size."""

    def __init__(self, optimizer_config: OptimizerConfig, loop_config: TrainingLoopConfig) -> None:
        """Bind optimizer and training-loop configurations for batch-size LR scaling."""
        self.optimizer_config = optimizer_config
        self.loop_config      = loop_config

    @property
    def reference_batch_size(self) -> int:
        """Return the validated reference batch size at which configured LRs apply unscaled."""
        reference = int(self.optimizer_config.reference_batch_size)
        if reference < 1:
            raise ValueError(f"optimizer.reference_batch_size must be at least 1; got {reference}")
        return reference

    @property
    def effective_batch_size(self) -> int:
        """Return micro-batch size multiplied by gradient accumulation steps."""
        return int(self.loop_config.batch_size) * int(self.loop_config.gradient_accumulation_steps)

    @property
    def factor(self) -> float:
        """Return the linear scaling multiplier relative to reference_batch_size."""
        return self.effective_batch_size / self.reference_batch_size

    @property
    def regression_head(self) -> float:
        """Return the scaled learning rate for the regression head parameter group."""
        return float(self.optimizer_config.learning_rate_regression_head) * self.factor

    @property
    def pool(self) -> float:
        """Return the scaled learning rate for the pooling parameter group."""
        return float(self.optimizer_config.learning_rate_pool) * self.factor

    @property
    def encoder(self) -> float:
        """Return the scaled learning rate for the encoder parameter group."""
        return float(self.optimizer_config.learning_rate_encoder) * self.factor

    def pin_to_effective_batch(self) -> int:
        """Set reference_batch_size equal to effective_batch_size so scaling becomes unity."""
        self.optimizer_config.reference_batch_size = self.effective_batch_size
        return self.effective_batch_size

    def summary(self) -> dict[str, int | str]:
        """Return a display dictionary summarizing reference batch, effective batch, and scale factor."""
        return {
            "Reference batch" : self.reference_batch_size,
            "Effective batch" : f"{self.effective_batch_size} ({self.loop_config.batch_size} x {self.loop_config.gradient_accumulation_steps} accumulated)",
            "LR scale"        : f"{self.factor:.4f}",
        }
