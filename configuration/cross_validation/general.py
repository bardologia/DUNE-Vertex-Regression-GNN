"""Configuration dataclasses for lattice-plane cross-validation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class CrossValidationConfig:
    """Fold partitioning settings for lattice-plane cross-validation."""

    n_folds      : int   = 6
    val_share    : float = 0.5
    random_state : int   = 42


@dataclass(frozen=True)
class CrossValidationReportFields:
    """Ordered metric keys aggregated in cross-validation summary reports."""

    summary_metrics : tuple[str, ...] = ("rms_3d", "mae", "rmse", "median_error", "r2")
