"""Lattice-plane and volumetric-block holdout masks and train/validation/test splitting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configuration.data.general import CoordinateAxes, DatasetSplits, SplitConfig, SplitModes, StoreLayout
from tools.monitoring.logger    import Logger


@dataclass(frozen=True)
class _SplittingRules:
    """Structural bounds and cross-validation rules for lattice-plane splitting."""

    min_stride            : int = 2
    min_folds             : int = 2
    val_stride_multiplier : int = 2
    min_interior_folds    : int = 4
    interior_margin       : int = 2
    bounds_per_axis       : int = 2
    half_fold_divisor     : int = 2


@dataclass(frozen=True)
class SplitMasks:
    """Boolean row and per-axis holdout masks for a dataset partition.

    Attributes:
        train     : Boolean mask of shape ``(N,)`` selecting training events.
        val       : Boolean mask of shape ``(N,)`` selecting validation events.
        test      : Boolean mask of shape ``(N,)`` selecting test events.
        val_held  : Boolean mask of shape ``(N, D)`` marking held validation coordinate planes.
        test_held : Boolean mask of shape ``(N, D)`` marking held test coordinate planes.
        scored    : Boolean mask of shape ``(N, D)`` marking axes scored per event.
    """

    train     : np.ndarray
    val       : np.ndarray
    test      : np.ndarray
    val_held  : np.ndarray
    test_held : np.ndarray
    scored    : np.ndarray


class LatticePlanes:
    """Computes held-out lattice planes, volumetric block masks, and scored coordinate masks."""

    @staticmethod
    def plane_indices(targets: np.ndarray) -> np.ndarray:
        """Maps each target coordinate to its zero-based sorted lattice-plane index per axis.

        Args:
            targets : Array of target coordinates with shape ``(N, D)``.

        Returns:
            Integer array of shape ``(N, D)`` giving sorted lattice-plane indices.
        """
        rounded = np.round(targets, StoreLayout.reflection_decimals) + 0.0
        columns = [np.searchsorted(np.unique(rounded[:, axis]), rounded[:, axis]) for axis in range(targets.shape[1])]
        return np.stack(columns, axis=1)

    @staticmethod
    def held(targets: np.ndarray, stride: int, offset: int, gap_width: int = 1) -> np.ndarray:
        """Marks target coordinates lying on held-out lattice planes along each axis.

        Args:
            targets   : Array of target coordinates with shape ``(N, D)``.
            stride    : Lattice spacing between consecutive held-out plane bands.
            offset    : Zero-based phase offset of the held-out planes modulo ``stride``.
            gap_width : Number of consecutive planes held out at each stride band.

        Returns:
            Boolean mask of shape ``(N, D)`` indicating held-out coordinate planes.

        Raises:
            ValueError : If ``stride``, ``offset``, or ``gap_width`` are out of valid bounds.
        """
        if stride < _SplittingRules.min_stride:
            raise ValueError(f"Plane stride must be at least {_SplittingRules.min_stride}, got {stride}.")
        if not (0 <= offset < stride):
            raise ValueError(f"Plane offset must satisfy 0 <= offset < stride ({stride}), got {offset}.")
        if not (1 <= gap_width < stride):
            raise ValueError(f"Plane gap_width must satisfy 1 <= gap_width < stride ({stride}), got {gap_width}.")

        indices = LatticePlanes.plane_indices(targets)
        return ((indices - offset) % stride) < gap_width

    @staticmethod
    def cv_split_config(n_folds: int, fold_index: int, random_state: int) -> SplitConfig:
        """Builds a disjoint lattice-plane ``SplitConfig`` for one cross-validation fold.

        Args:
            n_folds      : Total number of cross-validation folds.
            fold_index   : Zero-based index of the current fold.
            random_state : Seed carried into the resulting ``SplitConfig``.

        Returns:
            ``SplitConfig`` assigning disjoint validation and test planes for ``fold_index``.

        Raises:
            ValueError : If ``n_folds < 2`` or ``fold_index`` is outside ``[0, n_folds)``.
        """
        if n_folds < _SplittingRules.min_folds:
            raise ValueError(f"n_folds must be at least {_SplittingRules.min_folds}, got {n_folds}.")
        if not (0 <= fold_index < n_folds):
            raise ValueError(f"fold_index must satisfy 0 <= fold_index < n_folds ({n_folds}), got {fold_index}.")

        base = (fold_index + max(1, n_folds // _SplittingRules.half_fold_divisor)) % n_folds
        if n_folds < _SplittingRules.min_interior_folds:
            val_stride = _SplittingRules.val_stride_multiplier * n_folds
            val_offset = base + n_folds if base == 0 else base
        else:
            val_stride = n_folds
            val_offset = 1 if base == 0 else (n_folds - _SplittingRules.interior_margin if base == n_folds - 1 else base)

        return SplitConfig(
            mode         = SplitModes.planes,
            plane_stride = n_folds,
            plane_offset = fold_index,
            val_stride   = val_stride,
            val_offset   = val_offset,
            gap_width    = 1,
            random_state = random_state,
        )

    @staticmethod
    def _planes_masks(targets: np.ndarray, split_config: SplitConfig) -> SplitMasks:
        """Computes disjoint lattice-plane split and scoring masks for ``planes`` mode."""
        test_held = LatticePlanes.held(targets, split_config.plane_stride, split_config.plane_offset, gap_width=split_config.gap_width)
        val_held  = LatticePlanes.held(targets, split_config.val_stride,   split_config.val_offset,   gap_width=1)

        if (test_held & val_held).any():
            raise ValueError(f"Validation planes (stride={split_config.val_stride}, offset={split_config.val_offset}) overlap test planes (stride={split_config.plane_stride}, offset={split_config.plane_offset}, gap_width={split_config.gap_width}).")

        test   = test_held.any(axis=1)
        val    = (~test) & val_held.any(axis=1)
        train  = (~test) & (~val)
        scored = np.ones(targets.shape, dtype=bool)
        scored = np.where(val[:, None],  val_held,  scored)
        scored = np.where(test[:, None], test_held, scored)
        return SplitMasks(train=train, val=val, test=test, val_held=val_held, test_held=test_held, scored=scored)

    @staticmethod
    def _block_masks(targets: np.ndarray, split_config: SplitConfig) -> SplitMasks:
        """Computes volumetric 3D block holdout and buffer-excluded split masks for ``block`` mode."""
        axis_count      = targets.shape[1]
        expected_bounds = _SplittingRules.bounds_per_axis * axis_count
        if len(split_config.block_bounds) != expected_bounds:
            raise ValueError(f"block_bounds must carry {expected_bounds} integers (start, stop per axis), got {len(split_config.block_bounds)}.")

        indices = LatticePlanes.plane_indices(targets)
        in_slab = np.zeros(targets.shape, dtype=bool)
        for axis in range(axis_count):
            start            = split_config.block_bounds[_SplittingRules.bounds_per_axis * axis]
            stop             = split_config.block_bounds[_SplittingRules.bounds_per_axis * axis + 1]
            axis_plane_count = int(indices[:, axis].max()) + 1 if targets.shape[0] else 0
            if not (0 <= start < stop <= axis_plane_count):
                raise ValueError(f"block_bounds for axis {axis} must satisfy 0 <= start < stop <= {axis_plane_count}, got ({start}, {stop}).")
            in_slab[:, axis] = (indices[:, axis] >= start) & (indices[:, axis] < stop)

        test      = in_slab.all(axis=1)
        test_held = np.broadcast_to(test[:, None], targets.shape).copy()
        val_held  = LatticePlanes.held(targets, split_config.val_stride, split_config.val_offset, gap_width=1) & (~in_slab)
        any_slab  = in_slab.any(axis=1)
        val       = (~any_slab) & val_held.any(axis=1)
        train     = (~any_slab) & (~val)
        scored    = np.zeros(targets.shape, dtype=bool)
        scored    = np.where((train | test)[:, None], True,     scored)
        scored    = np.where(val[:, None],            val_held, scored)
        return SplitMasks(train=train, val=val, test=test, val_held=val_held, test_held=test_held, scored=scored)

    @staticmethod
    def _validate_masks(masks: SplitMasks) -> None:
        """Verifies every partition and every evaluation axis has at least one scored event."""
        if not masks.train.any():
            raise ValueError("Split produced an empty train set.")
        if not masks.val.any():
            raise ValueError("Split produced an empty validation set.")
        if not masks.test.any():
            raise ValueError("Split produced an empty test set.")
        if not (masks.val_held[masks.val].sum(axis=0) > 0).all():
            raise ValueError("Validation split is missing held-out planes on at least one axis.")
        if not (masks.test_held[masks.test].sum(axis=0) > 0).all():
            raise ValueError("Test split is missing held-out planes on at least one axis.")

    @staticmethod
    def masks(targets: np.ndarray, split_config: SplitConfig) -> SplitMasks:
        """Computes validated train, validation, test, held-plane, and scoring masks.

        Args:
            targets      : Array of target coordinates with shape ``(N, D)``.
            split_config : Splitting mode and plane/block holdout parameters.

        Returns:
            Validated ``SplitMasks`` instance for ``targets``.

        Raises:
            ValueError : If ``split_config.mode`` is unknown, bounds are invalid, or any split/axis is empty.
        """
        if split_config.mode not in SplitModes.names:
            raise ValueError(f"Unknown split.mode '{split_config.mode}'. Expected one of {SplitModes.names}.")

        computed = LatticePlanes._planes_masks(targets, split_config) if split_config.mode == SplitModes.planes else LatticePlanes._block_masks(targets, split_config)
        LatticePlanes._validate_masks(computed)
        return computed

    @staticmethod
    def scored(targets: np.ndarray, split_config: SplitConfig) -> np.ndarray:
        """Computes per-axis scoring masks isolating held-out coordinates for evaluation events.

        Args:
            targets      : Array of target coordinates with shape ``(N, D)``.
            split_config : Splitting mode and plane/block holdout parameters.

        Returns:
            Boolean mask of shape ``(N, D)`` indicating scored axes for each event.
        """
        return LatticePlanes.masks(targets, split_config).scored

    @staticmethod
    def extrapolated_planes(targets: np.ndarray, train_mask: np.ndarray, eval_held: np.ndarray, augment_octants: bool) -> dict[str, list[float]]:
        """Finds held evaluation plane coordinates lying strictly outside the training envelope.

        Args:
            targets         : Array of target coordinates with shape ``(N, D)``.
            train_mask      : Boolean mask of shape ``(N,)`` selecting training events.
            eval_held       : Boolean mask of shape ``(N, D)`` marking held evaluation planes.
            augment_octants : Whether training reflects vertices across detector octants.

        Returns:
            Mapping from axis name to sorted list of extrapolated plane coordinates.
        """
        rounded                          = np.round(targets, StoreLayout.reflection_decimals) + 0.0
        outside : dict[str, list[float]] = {}

        for index, name in enumerate(CoordinateAxes.names):
            train_values = rounded[train_mask, index]
            eval_values  = np.unique(rounded[eval_held[:, index], index])
            if not train_values.size or not eval_values.size:
                outside[name] = []
                continue

            if augment_octants:
                bound = float(max(abs(train_values.min()), abs(train_values.max())))
                low   = -bound
                high  = bound
            else:
                low  = float(train_values.min())
                high = float(train_values.max())

            outside[name] = [float(value) for value in eval_values if value < low or value > high]

        return outside


class PlaneSplitter:
    """Partitions vertex grids into deterministic train, validation, and test index arrays.

    Attributes:
        logger : Logger used to report held planes and split sizes.
        config : Split configuration governing planes or block holdout.
    """

    def __init__(self, logger: Logger, split_config: SplitConfig) -> None:
        """Initializes the splitter with a logger and split configuration."""
        self.logger = logger
        self.config = split_config

    @staticmethod
    def _plane_labels(targets: np.ndarray, held: np.ndarray, prefix: str) -> dict[str, str]:
        """Formats unique held plane coordinates per axis for structured logging."""
        rounded = np.round(targets, StoreLayout.reflection_decimals) + 0.0
        return {
            f"{prefix} {name} planes": ", ".join(f"{value:g}" for value in np.unique(rounded[held[:, axis], axis]))
            for axis, name in enumerate(CoordinateAxes.names)
        }

    def _describe(self, targets: np.ndarray, masks: SplitMasks, parts: tuple[np.ndarray, np.ndarray, np.ndarray]) -> None:
        """Logs split mode, validation and test plane coordinates, counts, and excluded buffer count."""
        header : dict[str, str] = {"Split mode": self.config.mode}
        if self.config.mode == SplitModes.planes:
            header["Test stride / offset / gap"] = f"{self.config.plane_stride} / {self.config.plane_offset} / {self.config.gap_width}"
        else:
            header["Block bounds"] = str(self.config.block_bounds)
        header["Val stride / offset"] = f"{self.config.val_stride} / {self.config.val_offset}"

        val_planes   = self._plane_labels(targets, masks.val_held,  "Val")
        test_planes  = self._plane_labels(targets, masks.test_held, "Test")
        counts       = {name: f"{len(indices)} ({len(indices) / len(targets):.1%})" for name, indices in zip(DatasetSplits.names, parts)}
        buffer_count = len(targets) - sum(len(indices) for indices in parts)
        if buffer_count > 0:
            counts["buffer"] = f"{buffer_count} ({buffer_count / len(targets):.1%})"

        self.logger.kv_table({**header, **val_planes, **test_planes, **counts}, title="Lattice-plane split")

    def split(self, targets: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Splits target rows into deterministic sorted train, validation, and test index arrays.

        Args:
            targets : Array of unique base-event vertex coordinates with shape ``(N, D)``.

        Returns:
            Tuple ``(train_indices, val_indices, test_indices)`` of sorted integer arrays.
        """
        masks = LatticePlanes.masks(targets, self.config)
        parts = (np.flatnonzero(masks.train), np.flatnonzero(masks.val), np.flatnonzero(masks.test))

        self._describe(targets, masks, parts)
        return parts
