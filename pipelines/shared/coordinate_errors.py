"""Per-coordinate MAE, RMSE, and 3D RMS error accumulator."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from configuration.data.general import CoordinateAxes


@dataclass(frozen=True)
class _CoordinateErrorKeys:
    """Internal key templates and accumulator settings for coordinate metrics."""

    mae_prefix         : str = "mae"
    rmse_prefix        : str = "rmse"
    rms_3d_key         : str = "rms_3d"
    accumulator_device : str = "cpu"


class CoordinateErrors:
    """Accumulates masked per-coordinate and 3D position errors across batches.

    Attributes:
        absolute_sum : Running sum of weighted absolute residuals per axis.
        squared_sum  : Running sum of weighted squared residuals per axis.
        count        : Running count of scored entries per axis.
    """

    def __init__(self) -> None:
        """Initialize zero-valued error accumulators for every coordinate axis."""
        axis_count        = len(CoordinateAxes.names)
        self.absolute_sum = torch.zeros(axis_count, dtype=torch.float64)
        self.squared_sum  = torch.zeros(axis_count, dtype=torch.float64)
        self.count        = torch.zeros(axis_count, dtype=torch.float64)

    def update(self, difference: torch.Tensor, scored: torch.Tensor) -> CoordinateErrors:
        """Accumulate residuals and validity weights from one batch.

        Args:
            difference : Residual tensor of shape ``(N, 3)`` in physical units.
            scored     : Mask tensor of shape ``(N, 3)`` marking scored axes.

        Returns:
            Self, to allow fluent chaining.
        """
        device   = _CoordinateErrorKeys.accumulator_device
        residual = difference.detach().to(device=device, dtype=torch.float64)
        weights  = scored.detach().to(device=device, dtype=torch.float64)

        self.absolute_sum += (residual.abs() * weights).sum(dim=0)
        self.squared_sum  += (residual.square() * weights).sum(dim=0)
        self.count        += weights.sum(dim=0)

        return self

    def mean_absolute(self) -> torch.Tensor:
        """Return the per-axis mean absolute error tensor."""
        return self.absolute_sum / self.count

    def root_mean_squared(self) -> torch.Tensor:
        """Return the per-axis root mean squared error tensor."""
        return torch.sqrt(self.squared_sum / self.count)

    def results(self) -> dict[str, float]:
        """Compute scalar MAE, RMSE, and 3D RMS metrics from accumulated totals.

        Returns:
            Mapping containing ``mae_<axis>``, ``rmse_<axis>``, and ``rms_3d``.
        """
        mean_absolute     = self.mean_absolute()
        root_mean_squared = self.root_mean_squared()

        results: dict[str, float] = {}
        for index, name in enumerate(CoordinateAxes.names):
            results[f"{_CoordinateErrorKeys.mae_prefix}_{name}"]  = float(mean_absolute[index].item())
            results[f"{_CoordinateErrorKeys.rmse_prefix}_{name}"] = float(root_mean_squared[index].item())

        results[_CoordinateErrorKeys.rms_3d_key] = float(torch.sqrt((self.squared_sum / self.count).sum()).item())

        return results
