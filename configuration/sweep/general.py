"""Configuration dataclasses and plotting styles for energy-efficiency sweeps."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib     import Path

import torch

from configuration.shared import IoNames


@dataclass
class AxisSweepConfig:
    """Linear grid bounds and step size for one sweep axis."""

    minimum : float = 0.0
    maximum : float = 1.0
    step    : float = 0.1


@dataclass
class EnergyEfficiencySweepConfig:
    """Entry configuration for evaluating a trained model over light-scale and efficiency grids."""

    run_directory : Path = field(default_factory=lambda: IoNames.project_root / IoNames.runs_dir)
    device        : str  = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    split         : str  = "test"
    batch_size    : int  = 16
    run_name      : str  = ""
    annotate      : bool = True

    scale      : AxisSweepConfig = field(default_factory=lambda: AxisSweepConfig(minimum=0.05, maximum=0.50, step=0.05))
    efficiency : AxisSweepConfig = field(default_factory=lambda: AxisSweepConfig(minimum=0.01, maximum=0.10, step=0.01))


@dataclass(frozen=True)
class SweepMetrics:
    """Metric keys and CSV column schema for sweep result tables."""

    grid_keys   : tuple[str, ...] = ("rms_3d", "mae", "rmse", "r2")
    csv_columns : tuple[str, ...] = ("scale_factor", "detection_efficiency", "count", "mae", "rmse", "r2", "median_error", "bias", "rms_3d")


@dataclass(frozen=True)
class SweepGridSettings:
    """Floating-point rounding precision for sweep grid coordinates."""

    rounding_decimals : int = 10


@dataclass(frozen=True)
class SweepPlotStyle:
    """Heatmap descriptors, figure geometry, and typography for sweep figures."""

    heatmaps                     : tuple[tuple[str, str, str], ...] = (("rms_3d", "3D RMS error [m]", "viridis_r"), ("mae", "Mean absolute error [m]", "viridis_r"), ("rmse", "Root-mean-square error [m]", "viridis_r"), ("r2", "Coefficient of determination", "viridis"))
    scale_label                  : str                              = "Light scale factor"
    efficiency_label             : str                              = "Detection efficiency"
    heatmap_figure               : tuple[int, int]                  = (6, 5)
    line_figure                  : tuple[int, float]                = (6, 4.5)
    tick_rotation                : int                              = 45
    annotation_size              : int                              = 6
    light_text_color             : str                              = "white"
    dark_text_color              : str                              = "black"
    baseline_marker_size         : int                              = 160
    baseline_line_width          : float                            = 1.4
    legend_font_size             : int                              = 7
    colorbar_shrink              : float                            = 0.85
    colormap_range               : tuple[float, float]              = (0.15, 0.9)
    lines_vs_scale_colormap      : str                              = "viridis"
    lines_vs_efficiency_colormap : str                              = "plasma"
    marker_size                  : int                              = 3
    line_width                   : float                            = 1.2
