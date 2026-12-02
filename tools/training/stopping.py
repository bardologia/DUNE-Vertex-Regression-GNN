"""Validation-loss early stopping controller with resumable state."""

from __future__ import annotations

from collections.abc import Mapping

from configuration.training.general import TrainingConfig
from tools.monitoring.logger        import Logger
from tools.monitoring.tracker       import Tracker


class EarlyStopping:
    """Monitors validation loss each epoch and signals termination after patience stagnant epochs."""

    def __init__(self, config: TrainingConfig, logger: Logger, tracker: Tracker) -> None:
        """Initialize patience and delta thresholds from training configuration.

        Args:
            config  : Training configuration containing early_stopping settings.
            logger  : Logger receiving configuration tables and trigger warnings.
            tracker : TensorBoard tracker receiving early-stopping counters.
        """
        self.config  = config
        self.logger  = logger
        self.tracker = tracker

        self.patience  = self.config.early_stopping.patience
        self.min_delta = self.config.early_stopping.min_delta

        self.logger.section("[Early Stopping]")
        self.logger.kv_table({
            "Patience"  : self.patience,
            "Min Delta" : self.min_delta,
        })

        self.reset()

    def reset(self) -> None:
        """Reset best loss, stagnation counter, best epoch, and trigger state."""
        self.best_loss  : float | None = None
        self.counter    : int          = 0
        self.best_epoch : int          = -1
        self.triggered  : bool         = False

    def __call__(self, val_loss: float, epoch: int) -> bool:
        """Update early-stopping state with val_loss at epoch and return whether to stop."""
        if self.best_loss is None or val_loss < self.best_loss - self.min_delta:
            self.best_loss  = float(val_loss)
            self.best_epoch = int(epoch)
            self.counter    = 0
            stop            = False
            self.tracker.log_scalar("early_stop/best_val_loss", self.best_loss, epoch)

        else:
            self.counter += 1
            stop          = self.counter >= self.patience

        self.tracker.log_scalar("early_stop/counter", self.counter, epoch)

        if stop:
            self.triggered = True
            self.logger.warning(f"Early stopping triggered at epoch {epoch + 1}. Best epoch was {self.best_epoch + 1}.")

        return stop

    def state_dict(self) -> dict[str, float | int | bool | None]:
        """Serialize early-stopping loss, counter, best epoch, and trigger status."""
        return {
            "best_loss"  : self.best_loss,
            "counter"    : self.counter,
            "best_epoch" : self.best_epoch,
            "triggered"  : self.triggered,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore early-stopping tracking state from a saved state dict."""
        self.best_loss  = state["best_loss"]
        self.counter    = int(state["counter"])
        self.best_epoch = int(state["best_epoch"])
        self.triggered  = bool(state["triggered"])
