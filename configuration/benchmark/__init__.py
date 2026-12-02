"""Exports for model-zoo benchmark configuration dataclasses."""

from .general import (
    BenchmarkConfig,
    BenchmarkTrainingConfig,
    ComparisonConfig,
    MaxBatchConfig,
    OverfitGateConfig,
    SizeMatchConfig,
)

__all__ = [
    "BenchmarkConfig",
    "BenchmarkTrainingConfig",
    "ComparisonConfig",
    "MaxBatchConfig",
    "OverfitGateConfig",
    "SizeMatchConfig",
]
