"""Model-zoo benchmark pipeline package."""

from .pipeline import BenchmarkPipeline
from .results  import ComparisonReport, TrialCollector
from .sizing   import MaxBatchProbe, ModelSizer, SizeMatchResult
from .stages   import (
    ComparisonStage,
    MaxBatchStage,
    OverfitGateStage,
    SizeMatchStage,
    TrainingStage,
)

__all__ = [
    "BenchmarkPipeline",
    "ComparisonReport",
    "TrialCollector",
    "ModelSizer",
    "SizeMatchResult",
    "MaxBatchProbe",
    "ComparisonStage",
    "MaxBatchStage",
    "OverfitGateStage",
    "SizeMatchStage",
    "TrainingStage",
]
