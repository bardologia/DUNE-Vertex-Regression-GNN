"""Configuration dataclasses for model-zoo benchmarking stages and reporting."""

from __future__ import annotations

from dataclasses import dataclass, field

from configuration.data.general     import DatasetConfig
from configuration.training.general import TrainingConfig


@dataclass
class SizeMatchConfig:
    """Parameter-count matching settings across benchmarked architectures."""

    enabled          : bool  = True
    reference_model  : str   = "gps"
    scaled_attribute : str   = "hidden_dim"
    tolerance        : float = 0.05
    max_iterations   : int   = 24
    minimum_width    : int   = 8
    maximum_width    : int   = 1024


@dataclass
class OverfitGateConfig:
    """Small-batch memorization gate settings executed before full training."""

    enabled             : bool  = True
    sample_count        : int   = 16
    epochs              : int   = 200
    batch_size          : int   = 8
    stop_threshold      : float = 0.05
    require_convergence : bool  = True
    abort_on_fail       : bool  = True


@dataclass
class MaxBatchConfig:
    """Maximum feasible batch-size probing settings under a VRAM budget."""

    enabled        : bool  = True
    vram_budget_gb : float = 3.0
    maximum_batch  : int   = 512
    measure_steps  : int   = 8
    sample_count   : int   = 1024


@dataclass
class BenchmarkTrainingConfig:
    """Training stage budget for each model in the benchmark suite."""

    epochs             : int  = 50
    use_measured_batch : bool = True


@dataclass
class ComparisonConfig:
    """Leaderboard ranking criterion for the benchmark comparison stage."""

    rank_metric : str = "rms_3d"


@dataclass
class BenchmarkConfig:
    """Top-level configuration for the end-to-end model-zoo benchmark pipeline."""

    seed        : int             = 42
    run_name    : str             = ""
    resume      : bool            = True
    skip_models : tuple[str, ...] = ()

    size_match         : SizeMatchConfig         = field(default_factory=SizeMatchConfig)
    overfit            : OverfitGateConfig       = field(default_factory=OverfitGateConfig)
    max_batch          : MaxBatchConfig          = field(default_factory=MaxBatchConfig)
    benchmark_training : BenchmarkTrainingConfig = field(default_factory=BenchmarkTrainingConfig)
    comparison         : ComparisonConfig        = field(default_factory=ComparisonConfig)

    dataset  : DatasetConfig  = field(default_factory=DatasetConfig)
    training : TrainingConfig = field(default_factory=TrainingConfig)


@dataclass(frozen=True)
class BatchProbeSettings:
    """Fixed probe optimizer parameters used during max-batch measurement."""

    learning_rate : float = 1e-3


@dataclass(frozen=True)
class BenchmarkReportSettings:
    """Ordered metric keys rendered in benchmark leaderboard reports."""

    leaderboard_metrics : tuple[str, ...] = ("rms_3d", "mae", "rmse", "median_error", "r2")
