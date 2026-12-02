"""Summary feature extraction and tabular dataset splitting for baseline models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from configuration.baseline.general  import BaselineFeatureConfig
from configuration.data.general      import CoordinateAxes, DatasetConfig, GraphSettings
from configuration.shared            import MeasurementUnits
from pipelines.dataset.augmentation  import Augmentation
from pipelines.dataset.graph         import GraphAssembler
from pipelines.dataset.graph_dataset import LightRealization, SampleColumns
from pipelines.dataset.pipeline      import DatasetPipeline
from tools.monitoring.logger         import Logger


@dataclass(frozen=True)
class _BaselineSampleSettings:
    """Boolean mask threshold applied to sample scored-coordinate flags."""

    scored_threshold : float = 0.5


class SummaryFeatureExtractor(GraphAssembler):
    """Extract fixed-length light distribution summary features per event.

    Attributes:
        top_channel_count : Number of brightest channels included explicitly.
        quantiles         : Light-weighted spatial quantile levels per axis.
    """

    def __init__(self, feature_config: BaselineFeatureConfig) -> None:
        """Configure channel count and quantile levels for summary extraction.

        Args:
            feature_config : Feature layout settings for tabular baselines.
        """
        self.top_channel_count = int(feature_config.top_channel_count)
        self.quantiles         = tuple(float(quantile) for quantile in feature_config.quantiles)

    def names(self) -> list[str]:
        """Return ordered feature column names matching ``extract`` output."""
        feature_names  = ["total_light", "active_count", "max_light", "max_light_fraction"]
        feature_names += [f"centroid_{axis}"            for axis in CoordinateAxes.names]
        feature_names += [f"sharp_centroid_{axis}"      for axis in CoordinateAxes.names]
        feature_names += [f"spread_{axis}"              for axis in CoordinateAxes.names]
        feature_names += [f"skew_{axis}"                for axis in CoordinateAxes.names]
        feature_names += [f"inertia_eigenvalue_{index}" for index in range(1, len(CoordinateAxes.names) + 1)]
        feature_names += [f"brightest_offset_{axis}"    for axis in CoordinateAxes.names]
        feature_names += ["brightest_offset_norm"]

        for quantile in self.quantiles:
            feature_names += [f"position_{axis}_q{int(round(quantile * MeasurementUnits.percent)):02d}" for axis in CoordinateAxes.names]

        for rank in range(1, self.top_channel_count + 1):
            feature_names += [f"top{rank}_{axis}" for axis in CoordinateAxes.names]
            feature_names += [f"top{rank}_light_fraction"]

        return feature_names

    def _scale_block(self, light: np.ndarray, total_light: float) -> np.ndarray:
        """Compute total intensity, active count, peak light, and peak fraction."""
        return np.array([total_light, float(light.shape[0]), float(light.max()), float(light.max()) / total_light], dtype=np.float64)

    def _brightest_offset(self, positions: np.ndarray, light: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        """Compute displacement vector and norm from centroid to brightest sensor."""
        offset = positions[int(np.argmax(light))] - centroid
        return np.concatenate([offset, [np.linalg.norm(offset)]])

    def _top_channels(self, positions: np.ndarray, light: np.ndarray, total_light: float, centroid: np.ndarray) -> np.ndarray:
        """Encode positions and light shares of the top-ranked brightest sensors.

        Args:
            positions   : Active sensor coordinates of shape ``(n_active, 3)``.
            light       : Positive sensor light values of shape ``(n_active,)``.
            total_light : Stabilized sum of sensor light.
            centroid    : Light-weighted spatial centroid used to pad short events.

        Returns:
            Concatenated feature vector for ``top_channel_count`` ranked channels.
        """
        brightest_first = np.argsort(light, kind="stable")[::-1][: self.top_channel_count]

        block: list[np.ndarray] = []
        for rank in range(self.top_channel_count):
            if rank < brightest_first.shape[0]:
                index = brightest_first[rank]
                block.append(np.concatenate([positions[index], [light[index] / total_light]]))
            else:
                block.append(np.concatenate([centroid, [0.0]]))

        return np.concatenate(block)

    def extract(self, positions: np.ndarray, light: np.ndarray) -> np.ndarray:
        """Compute the full summary feature vector for one realized event.

        Args:
            positions : Sensor coordinate array of shape ``(n_channels, 3)``.
            light     : Realized channel light vector of shape ``(n_channels,)``.

        Returns:
            One-dimensional float32 feature vector aligned with ``names()``.

        Raises:
            ValueError : If no sensor carries positive light.
        """
        positions = np.asarray(positions, dtype=np.float64)
        light     = np.maximum(np.asarray(light, dtype=np.float64), 0.0)

        active = light > 0.0
        if not active.any():
            raise ValueError("No sensor carries light; summary features are undefined. Raise physics.detection_efficiency or physics.scale_factor.")

        positions   = positions[active]
        light       = light[active]
        total_light = float(light.sum()) + GraphSettings.epsilon

        centroid     = self._light_centroid(positions, light, total_light)
        spread, skew = self._axis_moments(positions, light, total_light, centroid)

        blocks = [
            self._scale_block(light, total_light),
            centroid,
            self._sharp_light_centroid(positions, light),
            spread,
            skew,
            self._light_covariance_eigenvalues(positions, light, total_light),
            self._brightest_offset(positions, light, centroid),
            self._weighted_quantiles(positions, light, self.quantiles),
            self._top_channels(positions, light, total_light, centroid),
        ]
        return np.concatenate(blocks).astype(np.float32)


class TabularSplitBuilder:
    """Build train, validation, and test tabular arrays from the event store.

    Attributes:
        config         : Dataset and physics configuration for split construction.
        extractor      : Summary feature extractor applied to each realized event.
        logger         : Logger used for progress and split summaries.
        feature_names  : Ordered column names of the extracted feature matrices.
        split_base_ids : Base event identifiers partitioned by split after ``run``.
        store_geometry : Geometry fingerprint and channel count metadata after ``run``.
    """

    def __init__(self, dataset_config: DatasetConfig, feature_config: BaselineFeatureConfig, logger: Logger) -> None:
        """Initialize the tabular split builder.

        Args:
            dataset_config : Dataset, split, physics, and augmentation settings.
            feature_config : Summary feature layout settings.
            logger         : Logger for progress tracking and split summaries.
        """
        self.config    = dataset_config
        self.extractor = SummaryFeatureExtractor(feature_config)
        self.logger    = logger

        self.feature_names  : list[str]                    = self.extractor.names()
        self.split_base_ids : dict[str, list[int]] | None  = None
        self.store_geometry : dict[str, str | int] | None  = None

    def _features_for_split(self, split_name: str, samples: np.ndarray, geometry_positions: np.ndarray, realizer: LightRealization, augmentation: Augmentation) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Realize light and extract summary features for one dataset split.

        Args:
            split_name         : Human-readable split identifier for progress bars.
            samples            : Split sample matrix containing indices, signs, and targets.
            geometry_positions : Base sensor coordinates of shape ``(n_channels, 3)``.
            realizer           : Photon-counting light realizer for base events.
            augmentation       : Event-level augmentation transform.

        Returns:
            Tuple of ``(features, targets, scored)`` arrays for the split.
        """
        features = np.empty((len(samples), len(self.feature_names)), dtype=np.float32)
        targets  = samples[:, SampleColumns.target_start : SampleColumns.target_stop].astype(np.float32).copy()
        scored   = samples[:, SampleColumns.scored_start : SampleColumns.scored_stop] > _BaselineSampleSettings.scored_threshold

        with self.logger.track() as progress:
            task_id = progress.add_task(f"Extracting {split_name} features", total=len(samples))
            for index, sample in enumerate(samples):
                positions       = geometry_positions * sample[SampleColumns.signs_start : SampleColumns.signs_stop][None, :]
                light           = realizer.realize(int(sample[SampleColumns.light_row]), int(sample[SampleColumns.base_event_id]), augmentation)
                features[index] = self.extractor.extract(positions, light)
                progress.advance(task_id)

        return features, targets, scored

    def run(self) -> dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Build realized tabular feature splits for train, validation, and test.

        Returns:
            Mapping from split name to ``(features, targets, scored)`` arrays.
        """
        self.logger.section("[Tabular Feature Extraction]")

        dataset_pipeline    = DatasetPipeline(self.config, self.logger)
        split_samples       = dataset_pipeline.run_split_samples()
        self.split_base_ids = dataset_pipeline.split_base_ids
        self.store_geometry = dataset_pipeline.store_geometry()

        realizer     = LightRealization(dataset_pipeline.light_matrix, self.config.physics)
        augmentation = Augmentation(self.config.augmentation)
        splits       = {name: self._features_for_split(name, samples, dataset_pipeline.geometry_positions, realizer, augmentation) for name, samples in split_samples.items()}

        self.logger.kv_table({
            "Features"     : len(self.feature_names),
            "Train rows"   : len(splits["train"][0]),
            "Val rows"     : len(splits["val"][0]),
            "Test rows"    : len(splits["test"][0]),
            "Octants"      : self.config.data.augment_octants,
            "Augmentation" : "on" if self.config.augmentation.enabled else "off",
        }, title="Tabular Splits")

        return splits
