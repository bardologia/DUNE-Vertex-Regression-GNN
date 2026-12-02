"""Top-level configuration dataclasses bound to executable entry points."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib     import Path

import torch

from configuration.baseline.general         import BaselineConfig
from configuration.cross_validation.general import CrossValidationConfig
from configuration.data.general             import DataConfig, DatasetConfig
from configuration.shared                   import IoNames
from configuration.training.general         import TrainingConfig
from configuration.tuning.general           import TuningConfig


@dataclass
class DatasetEntryConfig:
    """Entry configuration for building the Parquet event store from raw CSV files."""

    raw_input_dir : Path = field(default_factory=lambda: IoNames.project_root / IoNames.data_dir)
    output_dir    : Path = field(default_factory=lambda: IoNames.project_root / IoNames.data_frames_dir)
    worker_count  : int  = 10


@dataclass
class TrainEntryConfig:
    """Entry configuration for single-model GNN training."""

    model_name      : str               = "gps"
    model_overrides : dict[str, object] = field(default_factory=dict)
    seed            : int               = 42
    run_name        : str               = ""
    tensorboard     : bool              = False
    infer_after     : bool              = False
    dataset         : DatasetConfig     = field(default_factory=DatasetConfig)
    training        : TrainingConfig    = field(default_factory=TrainingConfig)


@dataclass
class DatasetExplorerEntryConfig:
    """Entry configuration for exporting dataset event caches for the explorer UI."""

    kind      : str           = "raw"
    cache_dir : Path          = field(default_factory=lambda: IoNames.project_root / IoNames.data_frames_dir / IoNames.event_explorer_dir)
    dataset   : DatasetConfig = field(default_factory=DatasetConfig)


@dataclass
class RawLightExportEntryConfig:
    """Entry configuration for exporting raw light-distribution caches."""

    raw_input_dir : Path          = field(default_factory=lambda: IoNames.project_root / IoNames.data_dir)
    cache_dir     : Path          = field(default_factory=lambda: IoNames.project_root / IoNames.data_frames_dir / IoNames.event_explorer_dir)
    dataset       : DatasetConfig = field(default_factory=DatasetConfig)


@dataclass
class InferenceEntryConfig:
    """Entry configuration for post-training inference and analysis."""

    run_directory : Path            = field(default_factory=lambda: IoNames.project_root / IoNames.runs_dir)
    device        : str             = field(default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu")
    splits        : tuple[str, ...] = ("test", "val", "train")
    batch_size    : int             = 16


@dataclass
class TuneEntryConfig:
    """Entry configuration for Optuna hyperparameter tuning."""

    model_name : str            = "gps"
    dataset    : DatasetConfig  = field(default_factory=DatasetConfig)
    tuning     : TuningConfig   = field(default_factory=TuningConfig)
    training   : TrainingConfig = field(default_factory=TrainingConfig)


@dataclass
class BaselineEntryConfig:
    """Entry configuration for tabular LightGBM and XGBoost baselines."""

    run_name : str             = ""
    seed     : int             = 42
    models   : tuple[str, ...] = ("lightgbm", "xgboost")
    dataset  : DatasetConfig   = field(default_factory=lambda: DatasetConfig(data=DataConfig(augment_octants=True)))
    baseline : BaselineConfig  = field(default_factory=BaselineConfig)


@dataclass
class CrossValidationEntryConfig:
    """Entry configuration for lattice-plane cross-validation."""

    model_name       : str                   = "gps"
    model_overrides  : dict[str, object]     = field(default_factory=dict)
    seed             : int                   = 42
    run_name         : str                   = ""
    dataset          : DatasetConfig         = field(default_factory=DatasetConfig)
    training         : TrainingConfig        = field(default_factory=TrainingConfig)
    cross_validation : CrossValidationConfig = field(default_factory=CrossValidationConfig)
