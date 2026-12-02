"""Deterministic RNG seeding, global RNG snapshots, and DataLoader worker seeders."""

from __future__ import annotations

import random

import numpy as np
import torch

from configuration.tools import ReproducibilitySettings


class Reproducibility:
    """Static helpers for deterministic Python, NumPy, PyTorch, and DataLoader seeding."""

    @staticmethod
    def seed_everything(seed: int) -> None:
        """Seed Python, NumPy, CPU Torch, and CUDA RNGs and enable deterministic cuDNN."""
        seed = int(seed)

        random.seed(seed)
        np.random.seed(seed % ReproducibilitySettings.seed_modulus)
        torch.manual_seed(seed)

        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

    @staticmethod
    def generator(seed: int) -> torch.Generator:
        """Create a dedicated torch.Generator seeded with seed."""
        generator = torch.Generator()
        generator.manual_seed(int(seed))

        return generator

    @staticmethod
    def worker_init(base_seed: int) -> WorkerInitializer:
        """Return a pickleable DataLoader worker initializer offset from base_seed."""
        return WorkerInitializer(base_seed)


class RngSnapshot:
    """Captures and restores global Python, NumPy, PyTorch, and CUDA RNG states."""

    def __init__(self) -> None:
        """Snapshot all active global RNG streams upon construction."""
        self.python = random.getstate()
        self.numpy  = np.random.get_state()
        self.torch  = torch.get_rng_state()
        self.cuda   = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []

    def restore(self) -> None:
        """Restore all captured global RNG streams."""
        random.setstate(self.python)
        np.random.set_state(self.numpy)
        torch.set_rng_state(self.torch)

        if torch.cuda.is_available():
            torch.cuda.set_rng_state_all(self.cuda)


class WorkerInitializer:
    """Pickleable callable seeding each DataLoader worker deterministically."""

    def __init__(self, base_seed: int) -> None:
        """Store the base seed offset for DataLoader workers."""
        self.base_seed = int(base_seed)

    def __call__(self, worker_id: int) -> None:
        """Seed Python, NumPy, and Torch RNGs for worker_id."""
        seed = (self.base_seed + int(worker_id)) % ReproducibilitySettings.seed_modulus

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
