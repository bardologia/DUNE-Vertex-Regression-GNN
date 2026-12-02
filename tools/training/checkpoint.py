"""Best-model checkpointing, exponential moving average weights, and full trainer state snapshots."""

from __future__ import annotations

import random
from collections.abc import Iterator, Mapping
from contextlib      import contextmanager
from pathlib         import Path

import numpy as np
import torch
import torch.nn as nn

from configuration.shared     import IoNames
from tools.monitoring.logger  import Logger
from tools.monitoring.tracker import Tracker


class Checkpoint:
    """Tracks validation-loss improvements and persists or restores the best model checkpoint."""

    def __init__(self, logger: Logger, tracker: Tracker, save_path: str | Path, min_delta: float = 0.0) -> None:
        """Initialize best-checkpoint tracking for save_path and minimum improvement delta.

        Args:
            logger    : Logger receiving checkpoint save and restore notices.
            tracker   : TensorBoard tracker passed for interface symmetry with training hooks.
            save_path : Destination file path for the best checkpoint snapshot.
            min_delta : Minimum validation-loss reduction required to overwrite best_model.
        """
        self.logger        = logger
        self.tracker       = tracker
        self.save_path     = str(save_path)
        self.min_delta     = float(min_delta)
        self.best_val_loss : float = float("inf")
        self.best_epoch    : int   = -1

    def save(self, trainer: object, path: str | Path, epoch: int) -> None:
        """Capture trainer state at epoch and write it to path."""
        checkpoint                  = trainer.capture_state(epoch)
        checkpoint["best_val_loss"] = self.best_val_loss
        checkpoint["best_epoch"]    = self.best_epoch

        destination = Path(path)
        self.logger.info(f"Saving checkpoint at epoch {epoch + 1} to {destination}")
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, str(destination))

    def step(self, val_loss: float, epoch: int, trainer: object) -> bool:
        """Save a new best checkpoint if val_loss improves by more than min_delta."""
        if val_loss < self.best_val_loss - self.min_delta:
            self.best_val_loss = float(val_loss)
            self.best_epoch    = int(epoch)
            self.save(trainer, self.save_path, epoch)
            self.logger.subsection(f"Checkpoint : new best  val_loss={self.best_val_loss:.4f}  saved to {self.save_path}")
            return True

        self.logger.subsection(f"Checkpoint : no improvement  (best={self.best_val_loss:.4f} @ epoch {self.best_epoch + 1})")
        return False

    def restore_best(self, model: nn.Module, device: torch.device | str) -> None:
        """Reload the best saved model weights onto device when an improving epoch exists."""
        if self.best_epoch < 0:
            self.logger.warning("No improving checkpoint was saved; leaving the model in its final-epoch state.")
            return

        checkpoint = torch.load(self.save_path, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["params"])

        self.logger.subsection(f"Restored best parameters from epoch {self.best_epoch + 1} (val_loss={self.best_val_loss:.4f}).")

    def state_dict(self) -> dict[str, float | int]:
        """Serialize best validation loss and epoch index."""
        return {
            "best_val_loss" : self.best_val_loss,
            "best_epoch"    : self.best_epoch,
        }

    def load_state_dict(self, state: Mapping[str, object]) -> None:
        """Restore best validation loss and epoch index from a saved state dict."""
        self.best_val_loss = float(state["best_val_loss"])
        self.best_epoch    = int(state["best_epoch"])


class WeightEma:
    """Maintains an exponential moving average shadow copy of model parameters."""

    def __init__(self, model: nn.Module, decay: float, enabled: bool) -> None:
        """Initialize shadow parameters cloned from model when EMA is enabled.

        Args:
            model   : PyTorch module whose parameters are tracked.
            decay   : Exponential smoothing factor in [0, 1).
            enabled : Whether shadow weights are maintained and applied.
        """
        self.decay   = float(decay)
        self.enabled = bool(enabled)
        self.shadow  : dict[str, torch.Tensor] = {name: parameter.detach().clone() for name, parameter in model.named_parameters()} if self.enabled else {}

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        """Blend live model parameters into the EMA shadow tensors."""
        if not self.enabled:
            return

        for name, parameter in model.named_parameters():
            self.shadow[name].mul_(self.decay).add_(parameter.detach(), alpha=1.0 - self.decay)

    @contextmanager
    def applied(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA shadow weights into model for evaluation and restore live weights on exit."""
        if not self.enabled:
            yield
            return

        with torch.no_grad():
            backup = {name: parameter.detach().clone() for name, parameter in model.named_parameters()}
            for name, parameter in model.named_parameters():
                parameter.copy_(self.shadow[name])

        try:
            yield
        finally:
            with torch.no_grad():
                for name, parameter in model.named_parameters():
                    parameter.copy_(backup[name])

    def state_dict(self) -> dict[str, dict[str, torch.Tensor]]:
        """Return the shadow parameter dictionary for checkpoint persistence."""
        return {"shadow": self.shadow}

    def load_state_dict(self, state: Mapping[str, dict[str, torch.Tensor]]) -> None:
        """Restore EMA shadow tensors, failing loudly if enabled flag mismatches saved state.

        Args:
            state : State mapping produced by state_dict().

        Raises:
            ValueError : If self.enabled does not match whether saved state holds EMA weights.
        """
        shadow = state["shadow"]

        if self.enabled != bool(shadow):
            raise ValueError("use_ema does not match the saved trainer state; resume with the same use_ema setting")

        self.shadow = {name: tensor.to(self.shadow[name].device).clone() for name, tensor in shadow.items()}


class TrainerState:
    """Captures, saves, and restores full resumable trainer and RNG state."""

    @staticmethod
    def path(run_dir: str | Path) -> Path:
        """Return the canonical resumable state file path inside run_dir."""
        return Path(run_dir) / IoNames.trainer_state_file

    @staticmethod
    def _rng_state(loader_generator: torch.Generator | None) -> dict[str, object]:
        """Capture Torch, CUDA, NumPy, Python, and optional DataLoader generator RNG states."""
        return {
            "torch"  : torch.get_rng_state(),
            "cuda"   : torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
            "numpy"  : np.random.get_state(),
            "random" : random.getstate(),
            "loader" : loader_generator.get_state() if loader_generator is not None else None,
        }

    @staticmethod
    def capture(trainer: object, epoch: int, loader_generator: torch.Generator | None = None) -> dict[str, object]:
        """Snapshot every stateful trainer component, loss history, and RNG stream at epoch."""
        return {
            "epoch"            : int(epoch),
            "global_step"      : int(trainer.global_step),
            "model"            : trainer.model.state_dict(),
            "optimizer"        : trainer.optimizer.state_dict(),
            "ema"              : trainer.ema.state_dict(),
            "warmup"           : trainer.warmup.state_dict(),
            "scheduler"        : trainer.scheduler.state_dict(),
            "early_stopping"   : trainer.early_stopping.state_dict(),
            "checkpoint"       : trainer.checkpoint.state_dict(),
            "gradient_clipper" : trainer.gradient_clipper.state_dict(),
            "train_losses"     : list(trainer.train_losses),
            "val_losses"       : list(trainer.val_losses),
            "rng"              : TrainerState._rng_state(loader_generator),
        }

    @staticmethod
    def save(trainer: object, epoch: int, path: str | Path, loader_generator: torch.Generator | None = None) -> None:
        """Serialize a complete resumable trainer snapshot to path."""
        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.save(TrainerState.capture(trainer, epoch, loader_generator), str(destination))

    @staticmethod
    def _restore_rng(rng: Mapping[str, object], loader_generator: torch.Generator | None) -> None:
        """Restore Torch, CUDA, NumPy, Python, and optional DataLoader generator RNG states."""
        torch.set_rng_state(rng["torch"])

        if rng["cuda"] and torch.cuda.is_available():
            torch.cuda.set_rng_state_all(rng["cuda"])

        np.random.set_state(rng["numpy"])
        random.setstate(rng["random"])

        if rng["loader"] is not None and loader_generator is not None:
            loader_generator.set_state(rng["loader"])

    @staticmethod
    def restore(trainer: object, path: str | Path, loader_generator: torch.Generator | None = None) -> int:
        """Restore trainer state and RNG streams from path and return the next epoch index."""
        state = torch.load(str(path), map_location="cpu", weights_only=False)

        trainer.model.load_state_dict(state["model"])
        trainer.optimizer.load_state_dict(state["optimizer"])
        trainer.ema.load_state_dict(state["ema"])
        trainer.warmup.load_state_dict(state["warmup"])
        trainer.scheduler.load_state_dict(state["scheduler"])
        trainer.early_stopping.load_state_dict(state["early_stopping"])
        trainer.checkpoint.load_state_dict(state["checkpoint"])
        trainer.gradient_clipper.load_state_dict(state["gradient_clipper"])

        trainer.train_losses = list(state["train_losses"])
        trainer.val_losses   = list(state["val_losses"])
        trainer.global_step  = int(state["global_step"])

        TrainerState._restore_rng(state["rng"], loader_generator)

        return int(state["epoch"]) + 1
