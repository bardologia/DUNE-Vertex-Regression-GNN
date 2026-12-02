"""Regular one-dimensional sweep axes and two-dimensional physics sweep grids."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configuration.sweep.general import AxisSweepConfig, SweepGridSettings


@dataclass(frozen=True)
class _SweepAxisNames:
    """Canonical names of the two physics sweep axes."""

    scale_factor         : str = "scale_factor"
    detection_efficiency : str = "detection_efficiency"


class SweepAxis:
    """Uniformly spaced one-dimensional parameter sweep axis.

    Attributes:
        name    : Identifier of the swept physics parameter.
        minimum : Inclusive lower bound of the axis.
        maximum : Inclusive upper bound of the axis.
        step    : Positive increment between adjacent grid points.
    """

    def __init__(self, name: str, axis_config: AxisSweepConfig) -> None:
        """Initialize one sweep axis from its configuration dataclass.

        Args:
            name        : Parameter name reported in validation errors and metadata.
            axis_config : Axis lower bound, upper bound, and step size.
        """
        self.name    = name
        self.minimum = float(axis_config.minimum)
        self.maximum = float(axis_config.maximum)
        self.step    = float(axis_config.step)

    def _validate(self) -> None:
        """Validate that the axis step is positive and bounds are ordered.

        Raises:
            ValueError : If ``step`` is non-positive or ``maximum`` precedes ``minimum``.
        """
        if self.step <= 0.0:
            raise ValueError(f"Sweep axis '{self.name}' requires a positive step, received {self.step}.")
        if self.maximum < self.minimum:
            raise ValueError(f"Sweep axis '{self.name}' has maximum {self.maximum} below minimum {self.minimum}.")

    def values(self) -> np.ndarray:
        """Return rounded float64 sample points along this axis."""
        self._validate()

        count  = int(round((self.maximum - self.minimum) / self.step)) + 1
        points = self.minimum + self.step * np.arange(count, dtype=np.float64)
        return np.round(points, SweepGridSettings.rounding_decimals)


class SweepGrid:
    """Cartesian grid of prompt-light scale factors and detection efficiencies.

    Attributes:
        scale_axis      : Sweep axis for prompt-light scale factors.
        efficiency_axis : Sweep axis for binomial detection efficiencies.
    """

    def __init__(self, scale_axis_config: AxisSweepConfig, efficiency_axis_config: AxisSweepConfig) -> None:
        """Construct the two-dimensional physics sweep grid.

        Args:
            scale_axis_config      : Bounds and step for ``scale_factor``.
            efficiency_axis_config : Bounds and step for ``detection_efficiency``.
        """
        self.scale_axis      = SweepAxis(_SweepAxisNames.scale_factor, scale_axis_config)
        self.efficiency_axis = SweepAxis(_SweepAxisNames.detection_efficiency, efficiency_axis_config)

    def scale_values(self) -> np.ndarray:
        """Return the ordered array of light scale-factor values."""
        return self.scale_axis.values()

    def efficiency_values(self) -> np.ndarray:
        """Validate physical bounds on both axes and return detection efficiencies.

        Returns:
            One-dimensional array of detection efficiency grid points in ``(0, 1]``.

        Raises:
            ValueError : If any efficiency lies outside ``(0, 1]`` or any scale factor is negative.
        """
        scale      = self.scale_values()
        efficiency = self.efficiency_axis.values()

        out_of_range = efficiency[(efficiency <= 0.0) | (efficiency > 1.0)]
        if out_of_range.size:
            raise ValueError(f"Detection efficiency must lie in (0, 1]; offending values {out_of_range.tolist()}.")

        invalid_scale = scale[scale < 0.0]
        if invalid_scale.size:
            raise ValueError(f"Light scale factor must be non-negative; offending values {invalid_scale.tolist()}.")

        return efficiency

    def cells(self) -> list[tuple[float, float]]:
        """Enumerate ``(scale_factor, detection_efficiency)`` pairs in row-major grid order."""
        cells: list[tuple[float, float]] = []
        for efficiency in self.efficiency_values():
            for scale in self.scale_values():
                cells.append((float(scale), float(efficiency)))
        return cells

    def shape(self) -> tuple[int, int]:
        """Return the ``(n_efficiency, n_scale)`` grid dimensions."""
        return len(self.efficiency_values()), len(self.scale_values())
