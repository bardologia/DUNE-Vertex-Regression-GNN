"""Graph datasets, deterministic caching, light realization, and statistics estimators."""

from __future__ import annotations

import multiprocessing as mp
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass

import numpy as np
import torch
from torch.utils.data      import Dataset
from torch_geometric.data  import Data
from torch_geometric.utils import degree

from configuration.data.general      import DatasetConfig, LightRealizationSettings, NormalizationSettings, PhysicsConfig
from pipelines.dataset.augmentation  import Augmentation
from pipelines.dataset.graph         import FeatureLayout, Graph
from pipelines.dataset.normalization import FeatureGroupNormalizer, NormalizationStats
from tools.monitoring.logger         import Logger


@dataclass(frozen=True)
class SampleColumns:
    """Column indices and bounds inside the 11-column float32 sample table."""

    light_row     : int = 0
    signs_start   : int = 1
    signs_stop    : int = 4
    target_start  : int = 4
    target_stop   : int = 7
    base_event_id : int = 7
    scored_start  : int = 8
    scored_stop   : int = 11


@dataclass(frozen=True)
class _DatasetConstants:
    """Module-local runtime and schema constants for graph datasets and estimators."""

    epoch_typecode  : str = "q"
    isotropic_frame : str = "isotropic"
    graph_attr_key  : str = "graph_attr"


class GraphNormalizer:
    """Applies fitted feature-group normalization to PyTorch Geometric graphs.

    Attributes:
        stats         : Normalization bundle for node, edge, graph, and target tensors.
        graph_scalars : Whether graph-level scalar attributes are present and normalized.
    """

    def __init__(self, stats: NormalizationStats) -> None:
        """Initializes the normalizer wrapper from fitted ``NormalizationStats``."""
        self.stats         = stats
        self.graph_scalars = bool(stats.graph.methods)

    def apply(self, data: Data) -> Data:
        """Normalizes ``x``, ``edge_attr``, ``y``, and optional ``graph_attr`` in place."""
        data.x         = torch.tensor(self.stats.node.forward_numpy(data.x.numpy()),         dtype=torch.float32)
        data.edge_attr = torch.tensor(self.stats.edge.forward_numpy(data.edge_attr.numpy()), dtype=torch.float32)
        data.y         = torch.tensor(self.stats.target.forward_numpy(data.y.numpy()),       dtype=torch.float32)

        if self.graph_scalars:
            data.graph_attr = torch.tensor(self.stats.graph.forward_numpy(data.graph_attr.numpy()), dtype=torch.float32)

        return data

    def apply_all(self, graphs: Sequence[Data]) -> list[Data]:
        """Normalizes every graph in ``graphs`` and returns them as a list."""
        return [self.apply(data) for data in graphs]


class LightRealization:
    """Simulates deterministic detection-efficiency thinning and optional augmentation.

    Attributes:
        light_matrix         : Raw integer photon counts with shape ``(E, C)``.
        scale_factor         : Multiplicative photon-yield scaling factor.
        detection_efficiency : Binomial photon detection probability per channel.
        efficiency_seed      : Base RNG seed combined with ``base_event_id``.
    """

    def __init__(self, light_matrix: np.ndarray, physics_config: PhysicsConfig) -> None:
        """Initializes photon realization with the raw light matrix and physics settings."""
        self.light_matrix         = light_matrix
        self.scale_factor         = physics_config.scale_factor
        self.detection_efficiency = physics_config.detection_efficiency
        self.efficiency_seed      = physics_config.efficiency_seed

    def _base_light(self, raw_counts: np.ndarray, base_event_id: int) -> np.ndarray:
        """Draws deterministic binomial detected photon counts for one base event."""
        generator     = np.random.default_rng(self.efficiency_seed + int(base_event_id))
        scaled_counts = np.maximum(np.round(raw_counts * self.scale_factor), 0).astype(np.int64)
        return generator.binomial(scaled_counts, self.detection_efficiency).astype(np.float32)

    def realize(self, light_row: int, base_event_id: int, augmentation: Augmentation | None = None, epoch: int = 0) -> np.ndarray:
        """Realizes per-channel light intensities for one sample and epoch.

        Args:
            light_row     : Sample row index used to seed deterministic augmentations.
            base_event_id : Base event row index into ``light_matrix``.
            augmentation  : Optional augmentation engine applied when active.
            epoch         : Training epoch counter offsetting the augmentation seed.

        Returns:
            Float32 per-channel light vector for the requested sample.
        """
        raw_counts = self.light_matrix[base_event_id].astype(np.float64)
        light      = self._base_light(raw_counts, base_event_id)

        if augmentation is not None and augmentation.active:
            augmentation_seed = augmentation.config.seed + int(light_row) + int(epoch) * LightRealizationSettings.epoch_seed_stride
            generator         = np.random.default_rng(augmentation_seed)
            light             = augmentation.apply_to_counts(light, generator)
            light             = augmentation.apply_to_light(light, generator)

        return light


class GraphDataset(Dataset[Data]):
    """On-the-fly PyTorch dataset building normalized event graphs from sample rows.

    Attributes:
        samples            : Float32 sample table describing light rows, octant signs, targets, and masks.
        geometry_positions : Canonical float32 sensor coordinates with shape ``(C, 3)``.
        light_matrix       : Raw per-event photon count matrix.
        graph_builder      : Configured ``Graph`` builder.
        augmentation       : Optional stochastic augmentation engine.
        stats              : Optional normalization statistics bundle.
        normalizer         : Active ``GraphNormalizer`` when ``stats`` is supplied.
        light_realization  : Photon-count realization engine.
        epoch              : Shared-memory integer tracking the active training epoch across workers.
    """

    def __init__(
        self,
        samples            : np.ndarray,
        geometry_positions : np.ndarray,
        light_matrix       : np.ndarray,
        graph_builder      : Graph,
        physics_config     : PhysicsConfig,
        augmentation       : Augmentation | None       = None,
        stats              : NormalizationStats | None = None,
    ) -> None:
        """Initializes the on-the-fly graph dataset."""
        self.samples            = samples
        self.geometry_positions = geometry_positions.astype(np.float32)
        self.light_matrix       = light_matrix
        self.graph_builder      = graph_builder
        self.augmentation       = augmentation
        self.stats              = stats
        self.normalizer         = GraphNormalizer(stats) if stats is not None else None
        self.light_realization  = LightRealization(light_matrix, physics_config)

        self.epoch = mp.Value(_DatasetConstants.epoch_typecode, 0, lock=False)

    def __len__(self) -> int:
        """Returns the number of samples in the dataset."""
        return len(self.samples)

    def set_epoch(self, epoch: int) -> None:
        """Updates the shared-memory epoch counter used to vary augmentation seeds."""
        self.epoch.value = int(epoch)

    def _light_for_sample(self, light_row: int, base_event_id: int) -> np.ndarray:
        """Realizes light intensities for one sample using the current epoch counter."""
        return self.light_realization.realize(light_row, base_event_id, self.augmentation, self.epoch.value)

    def __getitem__(self, index: int) -> Data:
        """Build and optionally normalize the graph corresponding to sample ``index``.

        Args:
            index : Zero-based row index into ``self.samples``.

        Returns:
            PyTorch Geometric ``Data`` object with targets and scored-axis masks attached.
        """
        sample        = self.samples[index]
        light_row     = int(sample[SampleColumns.light_row])
        signs         = sample[SampleColumns.signs_start : SampleColumns.signs_stop].astype(np.float32)
        target        = sample[SampleColumns.target_start : SampleColumns.target_stop].astype(np.float32)
        base_event_id = int(sample[SampleColumns.base_event_id])

        positions = self.geometry_positions * signs[None, :]
        light     = self._light_for_sample(light_row, base_event_id)

        data        = self.graph_builder.build_from_arrays(positions, light)
        data.y      = torch.tensor(target, dtype=torch.float32).unsqueeze(0)
        data.scored = torch.tensor(sample[SampleColumns.scored_start : SampleColumns.scored_stop], dtype=torch.float32).unsqueeze(0)

        if self.normalizer is not None:
            data = self.normalizer.apply(data)

        return data


class CachedGraphDataset(Dataset[Data]):
    """In-memory materialized cache wrapping a deterministic ``GraphDataset``.

    Attributes:
        base_dataset : Underlying ``GraphDataset`` supplying sample metadata and graph builders.
        logger       : Logger used to report materialization progress.
        graphs       : List of materialized PyTorch Geometric ``Data`` graphs.
    """

    def __init__(self, base_dataset: GraphDataset, logger: Logger, graphs: Sequence[Data] | None = None) -> None:
        """Initializes the cache, materializing all graphs when not provided upfront."""
        self.base_dataset = base_dataset
        self.logger       = logger
        self.graphs       = self._materialize() if graphs is None else list(graphs)

    @property
    def samples(self) -> np.ndarray:
        """Returns the sample metadata table of the wrapped base dataset."""
        return self.base_dataset.samples

    def _materialize(self) -> list[Data]:
        """Builds and stores every graph from ``base_dataset`` in RAM."""
        self.logger.section("[Graph Cache]")
        graphs: list[Data] = []

        with self.logger.track() as progress:
            task_id = progress.add_task("Caching deterministic graphs", total=len(self.base_dataset))
            for index in range(len(self.base_dataset)):
                graphs.append(self.base_dataset[index])
                progress.advance(task_id)

        self.logger.subsection(f"Cached {len(graphs)} graphs")
        return graphs

    def set_epoch(self, epoch: int) -> None:
        """Accepts epoch updates as a no-op for statically cached datasets."""
        return None

    def __len__(self) -> int:
        """Returns the number of cached graphs."""
        return len(self.graphs)

    def __getitem__(self, index: int) -> Data:
        """Returns the cached graph at position ``index``."""
        return self.graphs[index]


class StatsEstimator:
    """Fits normalization statistics and aligns spatial feature frames to the target frame.

    Attributes:
        dataset        : Unnormalized graph dataset or sequence used to sample feature matrices.
        sample_size    : Maximum number of graphs sampled during estimation.
        logger         : Logger used to report progress and strategy summaries.
        dataset_config : Dataset configuration describing feature layout and target frame.
    """

    def __init__(
        self,
        dataset        : GraphDataset | CachedGraphDataset | Sequence[Data],
        sample_size    : int,
        logger         : Logger,
        dataset_config : DatasetConfig,
    ) -> None:
        """Initializes the normalization statistics estimator."""
        self.dataset        = dataset
        self.sample_size    = sample_size
        self.logger         = logger
        self.dataset_config = dataset_config

    def _collect_segments(self, indices: np.ndarray) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
        """Extract node, edge, graph, and target NumPy segments over ``indices``.

        Args:
            indices : Array of sample indices drawn from the training dataset.

        Returns:
            Tuple of segment lists for node, edge, graph, and target arrays.
        """
        node_segments   : list[np.ndarray] = []
        edge_segments   : list[np.ndarray] = []
        graph_segments  : list[np.ndarray] = []
        target_segments : list[np.ndarray] = []

        with self.logger.track() as progress:
            task_id = progress.add_task("Estimating normalization statistics", total=len(indices))
            for index in indices:
                data = self.dataset[int(index)]
                node_segments.append(data.x.numpy())
                edge_segments.append(data.edge_attr.numpy())
                target_segments.append(data.y.numpy())
                if _DatasetConstants.graph_attr_key in data:
                    graph_segments.append(data.graph_attr.numpy())
                progress.advance(task_id)

        return node_segments, edge_segments, graph_segments, target_segments

    def _fit_target_frame(self, matrix: np.ndarray) -> FeatureGroupNormalizer:
        """Fits the target coordinate normalizer according to ``data.target_frame``.

        Args:
            matrix : Concatenated target coordinates with shape ``(N, 3)``.

        Returns:
            Fitted target ``FeatureGroupNormalizer``.

        Raises:
            ValueError : If ``data.target_frame`` is not in ``NormalizationSettings.target_frames``.
        """
        frame = self.dataset_config.data.target_frame
        if frame not in NormalizationSettings.target_frames:
            raise ValueError(f"Unknown data.target_frame '{frame}'. Expected any of {NormalizationSettings.target_frames}.")

        if frame == _DatasetConstants.isotropic_frame:
            return FeatureGroupNormalizer.fit_isotropic(matrix)
        return FeatureGroupNormalizer.fit_axiswise(matrix)

    def _align_spatial_frames(
        self,
        node_group   : FeatureGroupNormalizer,
        graph_group  : FeatureGroupNormalizer,
        target_group : FeatureGroupNormalizer,
    ) -> None:
        """Tie spatial node and graph coordinate channels to the fitted target frame.

        Args:
            node_group   : Node feature normalizer updated in place on spatial channels.
            graph_group  : Graph scalar normalizer updated in place on spatial channels.
            target_group : Target normalizer supplying the reference coordinate frame.
        """
        layout = FeatureLayout(self.dataset_config)

        node_group.align_channels(FeatureLayout.group_index(layout.node_features())[NormalizationSettings.node_spatial_group], target_group)

        if layout.graph_scalar_features:
            graph_groups = FeatureLayout.group_index(layout.graph_features())
            for group_name in NormalizationSettings.graph_spatial_groups:
                if group_name in graph_groups:
                    graph_group.align_channels(graph_groups[group_name], target_group)

        scales = ", ".join(f"{float(value):.4f}" for value in target_group.scale)
        self.logger.subsection(f"Spatial channels tied to the {self.dataset_config.data.target_frame} target frame (scale {scales} m)")

    def _log_strategy_summary(self, groups: Mapping[str, FeatureGroupNormalizer]) -> None:
        """Logs a formatted summary table of channel counts per normalization strategy."""
        rows = []
        for group_name, group in groups.items():
            for strategy, channel_count in sorted(group.strategy_counts().items()):
                rows.append({"Group": group_name, "Strategy": strategy, "Channels": channel_count})
        self.logger.metrics_table(rows, ["Group", "Strategy", "Channels"], title="Normalization Strategies")

    def fit(self) -> NormalizationStats:
        """Samples graphs, fits group normalizers, aligns spatial frames, and logs strategies.

        Returns:
            Fitted ``NormalizationStats`` bundle for node, edge, graph, and target tensors.
        """
        self.logger.section("[Normalization Fit]")
        count   = min(self.sample_size, len(self.dataset))
        indices = np.linspace(0, len(self.dataset) - 1, count).astype(np.int64)

        node_segments, edge_segments, graph_segments, target_segments = self._collect_segments(indices)

        node_group   = FeatureGroupNormalizer.fit(np.concatenate(node_segments, axis=0))
        edge_group   = FeatureGroupNormalizer.fit(np.concatenate(edge_segments, axis=0))
        graph_group  = FeatureGroupNormalizer.fit(np.concatenate(graph_segments, axis=0)) if graph_segments else FeatureGroupNormalizer.fit_empty()
        target_group = self._fit_target_frame(np.concatenate(target_segments, axis=0))

        self.logger.subsection(f"Fitted normalization on {count} events")
        self._align_spatial_frames(node_group, graph_group, target_group)
        self._log_strategy_summary(dict(zip(NormalizationSettings.groups, (node_group, edge_group, graph_group, target_group))))

        return NormalizationStats(node_group, edge_group, graph_group, target_group)


class DegreeHistogramEstimator:
    """Estimates the in-degree histogram required by PNA graph convolution layers.

    Attributes:
        dataset     : Graph dataset or sequence sampled for degree counts.
        sample_size : Maximum number of graphs inspected.
        logger      : Logger used to report the fitted degree histogram.
    """

    def __init__(self, dataset: GraphDataset | CachedGraphDataset | Sequence[Data], sample_size: int, logger: Logger) -> None:
        """Initializes the in-degree histogram estimator."""
        self.dataset     = dataset
        self.sample_size = sample_size
        self.logger      = logger

    def fit(self) -> tuple[int, ...]:
        """Computes and logs the aggregate node in-degree histogram across sampled graphs.

        Returns:
            Tuple of integer node counts indexed by in-degree.
        """
        self.logger.section("[PNA Degree Histogram]")
        count   = min(self.sample_size, len(self.dataset))
        indices = np.linspace(0, len(self.dataset) - 1, count).astype(np.int64)

        degree_counts = torch.zeros(1, dtype=torch.long)
        for index in indices:
            data           = self.dataset[int(index)]
            node_in_degree = degree(data.edge_index[1], num_nodes=data.num_nodes, dtype=torch.long)
            maximum_degree = int(node_in_degree.max().item()) if node_in_degree.numel() else 0

            if maximum_degree + 1 > degree_counts.numel():
                expanded                          = torch.zeros(maximum_degree + 1, dtype=torch.long)
                expanded[: degree_counts.numel()] = degree_counts
                degree_counts                     = expanded

            degree_counts += torch.bincount(node_in_degree, minlength=degree_counts.numel())

        self.logger.subsection(f"Degree histogram over {count} graphs: {degree_counts.tolist()}")
        return tuple(int(value) for value in degree_counts.tolist())
