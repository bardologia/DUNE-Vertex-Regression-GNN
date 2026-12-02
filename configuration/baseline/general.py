"""Configuration dataclasses and search spaces for tabular boosting baselines."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib     import Path

from configuration.shared import IoNames


@dataclass
class BaselineFeatureConfig:
    """Tabular feature extraction settings for baseline models."""

    top_channel_count : int               = 5
    quantiles         : tuple[float, ...] = (0.1, 0.25, 0.5, 0.75, 0.9)


@dataclass
class BaselineSearchConfig:
    """Hyperparameter search budget for baseline Optuna studies."""

    n_trials       : int = 40
    startup_trials : int = 12
    random_state   : int = 42


@dataclass
class BaselineBoosterConfig:
    """Training limits and compute settings for gradient-boosted trees."""

    max_estimators        : int = 3000
    early_stopping_rounds : int = 100
    thread_count          : int = 10
    device                : str = "cpu"


@dataclass
class BaselineIOConfig:
    """Output directory settings for baseline runs."""

    log_base_dir : Path = field(default_factory=lambda: IoNames.project_root / IoNames.runs_dir)


@dataclass
class BaselineConfig:
    """Composite configuration for tabular baseline training and tuning."""

    features : BaselineFeatureConfig = field(default_factory=BaselineFeatureConfig)
    search   : BaselineSearchConfig  = field(default_factory=BaselineSearchConfig)
    booster  : BaselineBoosterConfig = field(default_factory=BaselineBoosterConfig)
    io       : BaselineIOConfig      = field(default_factory=BaselineIOConfig)


@dataclass(frozen=True)
class BaselineLabels:
    """Canonical keys and display names for baseline model families."""

    model_name     : str = "baseline_{family}"
    lightgbm_key   : str = "lightgbm"
    lightgbm_label : str = "LightGBM"
    xgboost_key    : str = "xgboost"
    xgboost_label  : str = "XGBoost"


@dataclass(frozen=True)
class LightGbmSearchSpace:
    """Optuna search bounds for LightGBM hyperparameters."""

    learning_rate     : tuple[float, float] = (0.01, 0.3)
    num_leaves        : tuple[int, int]     = (16, 512)
    min_child_samples : tuple[int, int]     = (5, 200)
    subsample         : tuple[float, float] = (0.5, 1.0)
    colsample_bytree  : tuple[float, float] = (0.5, 1.0)
    reg_alpha         : tuple[float, float] = (1e-8, 10.0)
    reg_lambda        : tuple[float, float] = (1e-8, 10.0)


@dataclass(frozen=True)
class XgBoostSearchSpace:
    """Optuna search bounds for XGBoost hyperparameters."""

    learning_rate    : tuple[float, float] = (0.01, 0.3)
    max_depth        : tuple[int, int]     = (4, 12)
    min_child_weight : tuple[float, float] = (0.5, 64.0)
    subsample        : tuple[float, float] = (0.5, 1.0)
    colsample_bytree : tuple[float, float] = (0.5, 1.0)
    reg_alpha        : tuple[float, float] = (1e-8, 10.0)
    reg_lambda       : tuple[float, float] = (1e-8, 10.0)
    gamma            : tuple[float, float] = (1e-8, 1.0)


@dataclass(frozen=True)
class BaselineImportance:
    """Feature importance normalization and plotting settings for baselines."""

    gain_epsilon : float           = 1e-12
    top_count    : int             = 25
    figure       : tuple[int, int] = (7, 8)
    bar_color    : str             = "#4C72B0"
