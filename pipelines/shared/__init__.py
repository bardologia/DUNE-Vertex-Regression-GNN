"""Shared pipeline helpers for coordinate errors, preflight checks, metadata, and geometry stamps."""

from .coordinate_errors  import CoordinateErrors
from .overfit_check      import OverfitCheck
from .pretrain_preflight import PretrainPreflight
from .run_metadata       import LightweightRunContext, RunPaths, TrainingRunMetadata
from .store_geometry     import CacheGeometryStamp, StoreGeometryRecord

__all__ = [
    "CacheGeometryStamp",
    "CoordinateErrors",
    "LightweightRunContext",
    "OverfitCheck",
    "PretrainPreflight",
    "RunPaths",
    "StoreGeometryRecord",
    "TrainingRunMetadata",
]
