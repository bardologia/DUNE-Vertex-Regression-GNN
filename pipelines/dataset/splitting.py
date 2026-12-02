"""Lattice-plane holdout masks and train/validation/test splitting."""

from __future__ import annotations

import numpy as np

from configuration.data.general import CoordinateAxes, DatasetSplits
from tools.monitoring.logger    import Logger


class LatticePlanes:
    """Computes held-out lattice planes and scored coordinate masks for vertex grids."""

    @staticmethod
    def held(targets: np.ndarray, stride: int, offset: int) -> np.ndarray:
        """Marks target coordinates lying on held-out lattice planes along each axis.

        Args:
            targets : Array of target coordinates with shape ``(N, D)``.
            stride  : Lattice spacing between consecutive held-out planes.
            offset  : Zero-based phase offset of the held-out planes modulo ``stride``.

        Returns:
            Boolean mask of shape ``(N, D)`` indicating held-out coordinate planes.
        """
        columns = [np.searchsorted(np.unique(targets[:, axis]), targets[:, axis]) % stride == offset for axis in range(targets.shape[1])]
        return np.stack(columns, axis=1)

    @staticmethod
    def scored(targets: np.ndarray, stride: int, offset: int) -> np.ndarray:
        """Computes per-axis scoring masks that isolate held-out planes for evaluation events.

        Args:
            targets : Array of target coordinates with shape ``(N, D)``.
            stride  : Lattice spacing between consecutive held-out planes.
            offset  : Zero-based phase offset of the held-out planes modulo ``stride``.

        Returns:
            Boolean mask of shape ``(N, D)`` indicating scored axes for each event.
        """
        held = LatticePlanes.held(targets, stride, offset)
        return np.where(held.any(axis=1, keepdims=True), held, True)


class PlaneSplitter:
    """Partitions vertex grids into train, validation, and test indices by held-out planes.

    Attributes:
        logger       : Logger used to report held planes and split sizes.
        stride       : Lattice spacing between consecutive held-out planes.
        offset       : Zero-based phase offset of held-out planes.
        val_share    : Fraction of held-out events assigned to the validation split.
        random_state : Seed governing the random split between validation and test sets.
    """

    def __init__(self, logger: Logger, stride: int, offset: int, val_share: float, random_state: int) -> None:
        """Initializes the lattice-plane splitter with holdout parameters and logger."""
        self.logger       = logger
        self.stride       = stride
        self.offset       = offset
        self.val_share    = val_share
        self.random_state = random_state

    def _describe(self, targets: np.ndarray, held: np.ndarray, parts: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        """Logs the held-out plane coordinates and sample counts for every split."""
        planes = {f"Held {name} planes": ", ".join(f"{value:g}" for value in np.unique(targets[held[:, axis], axis])) for axis, name in enumerate(CoordinateAxes.names)}
        counts = {name: f"{len(indices)} ({len(indices) / len(targets):.1%})" for name, indices in zip(DatasetSplits.names, parts)}

        self.logger.kv_table({"Plane stride / offset": f"{self.stride} / {self.offset}", **planes, **counts}, title="Lattice-plane split")

    def split(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Splits target rows into sorted train, validation, and test index arrays.

        Args:
            targets : Array of unique base-event vertex coordinates with shape ``(N, D)``.

        Returns:
            Tuple ``(train_indices, val_indices, test_indices)`` of sorted integer arrays.
        """
        held     = LatticePlanes.held(targets, self.stride, self.offset)
        pooled   = np.flatnonzero(held.any(axis=1))
        shuffled = np.random.default_rng(self.random_state).permutation(pooled)
        cut      = int(round(len(shuffled) * self.val_share))
        parts    = (np.flatnonzero(~held.any(axis=1)), np.sort(shuffled[:cut]), np.sort(shuffled[cut:]))

        self._describe(targets, held, parts)
        return parts
