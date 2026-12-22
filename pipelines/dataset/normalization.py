"""Adaptive per-channel feature normalization and serialization."""

from __future__ import annotations

import json
from collections     import Counter
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path

import numpy as np
import torch
from scipy.stats import skew

from configuration.data.general import NormalizationSettings
from configuration.shared       import IoNames


@dataclass(frozen=True)
class _NormalizationStrategies:
    """Canonical names of per-channel normalization strategies."""

    zscore       : str = "zscore"
    log1p_zscore : str = "log1p_zscore"
    robust_iqr   : str = "robust_iqr"
    axiswise     : str = "axiswise"
    isotropic    : str = "isotropic"


@dataclass(frozen=True)
class _NormalizerKeys:
    """Dictionary keys used to serialize a feature-group normalizer."""

    methods  : str = "methods"
    center   : str = "center"
    scale    : str = "scale"
    log_mask : str = "log_mask"


@dataclass(frozen=True)
class _NormalizationConstants:
    """Module-local numerical and I/O constants for normalization."""

    min_skew_samples : int = 3
    text_encoding    : str = "utf-8"


class ChannelStrategySelector:
    """Selects a per-channel scaling strategy from empirical distribution statistics."""

    def select(self, values: np.ndarray) -> tuple[str, float, float, bool]:
        """Chooses a normalization strategy and parameters for one feature channel.

        Args:
            values : One-dimensional array of channel observations.

        Returns:
            Tuple ``(method, center, scale, log_flag)`` describing the fitted transform.
        """
        finite_values = values[np.isfinite(values)].astype(np.float64)

        standard_deviation = float(finite_values.std())
        if standard_deviation < NormalizationSettings.epsilon:
            return _NormalizationStrategies.zscore, float(finite_values.mean()), 1.0, False

        minimum         = float(finite_values.min())
        is_non_negative = minimum >= -NormalizationSettings.epsilon
        skewness        = float(skew(finite_values)) if finite_values.size >= _NormalizationConstants.min_skew_samples else 0.0

        if is_non_negative and skewness > NormalizationSettings.skewness_log:
            logged = np.log1p(np.maximum(finite_values, 0.0))
            return _NormalizationStrategies.log1p_zscore, float(logged.mean()), float(logged.std()) + NormalizationSettings.epsilon, True

        quantile_75, quantile_25 = np.percentile(finite_values, list(NormalizationSettings.quartiles))
        interquartile_range      = float(quantile_75 - quantile_25)
        robust_spread            = interquartile_range / NormalizationSettings.robust_iqr_factor

        if robust_spread > NormalizationSettings.epsilon and (standard_deviation / robust_spread) > NormalizationSettings.outlier_ratio:
            return _NormalizationStrategies.robust_iqr, float(np.median(finite_values)), interquartile_range + NormalizationSettings.epsilon, False

        return _NormalizationStrategies.zscore, float(finite_values.mean()), standard_deviation + NormalizationSettings.epsilon, False


class FeatureGroupNormalizer:
    """Normalizes and inverts a multi-channel feature matrix using fitted per-channel statistics.

    Attributes:
        methods        : Strategy name assigned to each channel.
        center         : Per-channel shift vector subtracted after any log transform.
        scale          : Per-channel scale vector dividing the shifted values.
        log_mask       : Boolean mask indicating channels transformed with ``log1p``.
        device_tensors : Cached GPU/CPU tensor triples keyed by device string.
    """

    def __init__(self, methods: Sequence[str], center: Sequence[float] | np.ndarray, scale: Sequence[float] | np.ndarray, log_mask: Sequence[bool] | np.ndarray) -> None:
        """Initializes the normalizer with per-channel strategy names and parameters."""
        self.methods  = list(methods)
        self.center   = np.asarray(center,   dtype=np.float32)
        self.scale    = np.asarray(scale,    dtype=np.float32)
        self.log_mask = np.asarray(log_mask, dtype=bool)

        self.device_tensors : dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

    @classmethod
    def fit(cls, matrix: np.ndarray) -> FeatureGroupNormalizer:
        """Fits adaptive per-channel normalization strategies from a 2D feature matrix.

        Args:
            matrix : Feature matrix with shape ``(N, C)``.

        Returns:
            Fitted ``FeatureGroupNormalizer`` covering all ``C`` channels.
        """
        selector           = ChannelStrategySelector()
        matrix             = np.asarray(matrix)
        number_of_channels = matrix.shape[1]

        methods               : list[str] = []
        centers               = np.zeros(number_of_channels, dtype=np.float32)
        scales                = np.zeros(number_of_channels, dtype=np.float32)
        log_masks             = np.zeros(number_of_channels, dtype=bool)

        for channel in range(number_of_channels):
            method, center, scale, log_flag = selector.select(matrix[:, channel])
            methods.append(method)
            centers[channel]   = center
            scales[channel]    = scale
            log_masks[channel] = log_flag

        return cls(methods, centers, scales, log_masks)

    @classmethod
    def fit_empty(cls) -> FeatureGroupNormalizer:
        """Creates an empty normalizer for disabled optional feature groups."""
        return cls([], np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool))

    @classmethod
    def fit_axiswise(cls, matrix: np.ndarray) -> FeatureGroupNormalizer:
        """Fits independent mean and standard deviation scaling per coordinate axis.

        Args:
            matrix : Target coordinate matrix with shape ``(N, D)``.

        Returns:
            Fitted axiswise ``FeatureGroupNormalizer``.
        """
        matrix             = np.asarray(matrix, dtype=np.float64)
        number_of_channels = matrix.shape[1]

        centers   = matrix.mean(axis=0)
        scales    = matrix.std(axis=0) + NormalizationSettings.epsilon
        methods   = [_NormalizationStrategies.axiswise] * number_of_channels
        log_masks = np.zeros(number_of_channels, dtype=bool)

        return cls(methods, centers.astype(np.float32), scales.astype(np.float32), log_masks)

    @classmethod
    def fit_isotropic(cls, matrix: np.ndarray) -> FeatureGroupNormalizer:
        """Fits per-axis centering with a single shared RMS scale across all axes.

        Args:
            matrix : Target coordinate matrix with shape ``(N, D)``.

        Returns:
            Fitted isotropic ``FeatureGroupNormalizer``.
        """
        matrix             = np.asarray(matrix, dtype=np.float64)
        number_of_channels = matrix.shape[1]

        centers      = matrix.mean(axis=0)
        shared_scale = float(np.sqrt(((matrix - centers) ** 2).mean())) + NormalizationSettings.epsilon
        methods      = [_NormalizationStrategies.isotropic] * number_of_channels
        scales       = np.full(number_of_channels, shared_scale, dtype=np.float32)
        log_masks    = np.zeros(number_of_channels, dtype=bool)

        return cls(methods, centers.astype(np.float32), scales, log_masks)

    def align_channels(self, channels: Sequence[int], reference: FeatureGroupNormalizer) -> FeatureGroupNormalizer:
        """Copies normalization parameters cyclically from a reference normalizer onto selected channels.

        Args:
            channels  : Ordered channel indices to overwrite.
            reference : Reference normalizer supplying the coordinate frame parameters.

        Returns:
            This normalizer instance after updating its parameters in place.
        """
        width = len(reference.methods)
        for position, index in enumerate(channels):
            axis                 = position % width
            self.methods[index]  = reference.methods[axis]
            self.center[index]   = reference.center[axis]
            self.scale[index]    = reference.scale[axis]
            self.log_mask[index] = reference.log_mask[axis]

        self.device_tensors = {}
        return self

    def forward_numpy(self, matrix: np.ndarray) -> np.ndarray:
        """Applies forward normalization to a NumPy feature array."""
        matrix      = np.asarray(matrix, dtype=np.float32)
        transformed = np.where(self.log_mask, np.log1p(np.maximum(matrix, 0.0)), matrix)
        return (transformed - self.center) / self.scale

    def inverse_torch(self, values: torch.Tensor, device: torch.device | str) -> torch.Tensor:
        """Inverts normalized PyTorch tensor values back to physical scale.

        Args:
            values : Normalized tensor whose trailing dimension matches channel count.
            device : Target PyTorch device for cached normalization tensors.

        Returns:
            Unnormalized tensor in physical units.
        """
        center, scale, log_mask = self._tensors_for(device)

        unscaled = values * scale + center
        return torch.where(log_mask, torch.expm1(unscaled), unscaled)

    def _tensors_for(self, device: torch.device | str) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns cached center, scale, and log-mask tensors placed on ``device``."""
        key = str(device)
        if key not in self.device_tensors:
            center   = torch.tensor(self.center,   dtype=torch.float32, device=device)
            scale    = torch.tensor(self.scale,    dtype=torch.float32, device=device)
            log_mask = torch.tensor(self.log_mask, dtype=torch.bool,    device=device)

            self.device_tensors[key] = (center, scale, log_mask)
        return self.device_tensors[key]

    def strategy_counts(self) -> dict[str, int]:
        """Returns the number of channels assigned to each normalization strategy."""
        return dict(Counter(self.methods))

    def to_dict(self) -> dict[str, list[str] | list[float] | list[bool]]:
        """Serializes normalizer parameters into JSON-compatible Python lists."""
        return {
            _NormalizerKeys.methods  : self.methods,
            _NormalizerKeys.center   : self.center.tolist(),
            _NormalizerKeys.scale    : self.scale.tolist(),
            _NormalizerKeys.log_mask : self.log_mask.tolist(),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Sequence[str | float | bool]]) -> FeatureGroupNormalizer:
        """Reconstructs a ``FeatureGroupNormalizer`` from a serialized dictionary payload."""
        return cls(
            payload[_NormalizerKeys.methods],
            payload[_NormalizerKeys.center],
            payload[_NormalizerKeys.scale],
            payload[_NormalizerKeys.log_mask],
        )


class NormalizationStats:
    """Bundles fitted normalizers for node, edge, graph, and target feature groups.

    Attributes:
        node   : Normalizer for node feature matrices.
        edge   : Normalizer for edge attribute matrices.
        graph  : Normalizer for optional graph-level scalar vectors.
        target : Normalizer for 3D target vertex coordinates.
    """

    def __init__(self, node: FeatureGroupNormalizer, edge: FeatureGroupNormalizer, graph: FeatureGroupNormalizer, target: FeatureGroupNormalizer) -> None:
        """Initializes the bundle with all four feature-group normalizers."""
        self.node   = node
        self.edge   = edge
        self.graph  = graph
        self.target = target

    def as_dict(self) -> dict[str, dict[str, list[str] | list[float] | list[bool]]]:
        """Serializes every feature-group normalizer into a nested dictionary."""
        return {group: getattr(self, group).to_dict() for group in NormalizationSettings.groups}

    def save(self, directory: Path | str) -> Path:
        """Writes normalization statistics to JSON inside ``directory``.

        Args:
            directory : Output directory where the statistics file is created.

        Returns:
            Path to the written normalization statistics JSON file.
        """
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        path = directory / IoNames.normalization_stats_file
        with path.open("w", encoding=_NormalizationConstants.text_encoding) as handle:
            json.dump(self.as_dict(), handle, indent=IoNames.json_indent)
        return path

    @classmethod
    def load(cls, directory: Path | str) -> NormalizationStats:
        """Loads normalization statistics from JSON inside ``directory``.

        Args:
            directory : Directory containing the saved normalization statistics file.

        Returns:
            Reconstructed ``NormalizationStats`` bundle.
        """
        path = Path(directory) / IoNames.normalization_stats_file
        with path.open("r", encoding=_NormalizationConstants.text_encoding) as handle:
            payload = json.load(handle)
        return cls(**{group: FeatureGroupNormalizer.from_dict(payload[group]) for group in NormalizationSettings.groups})
