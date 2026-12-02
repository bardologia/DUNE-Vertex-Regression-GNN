"""Graph feature assembly, active-node selection, global-node wiring, and feature schemas."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses     import dataclass

import numpy as np
import torch
from scipy.spatial        import cKDTree
from scipy.stats          import rankdata
from torch_geometric.data import Data

from configuration.data.general import CoordinateAxes, DatasetConfig, GraphSettings
from configuration.shared       import MeasurementUnits


@dataclass(frozen=True)
class _GraphConstants:
    """Module-local constants governing graph construction and attribute naming."""

    sort_kind          : str   = "stable"
    rank_method        : str   = "average"
    graph_attr_key     : str   = "graph_attr"
    similarity_factor  : float = 2.0
    direction_count    : int   = 2
    probe_seed         : int   = 0


@dataclass(frozen=True)
class _FeatureSchemaNames:
    """Canonical feature and group identifiers exposed by ``FeatureLayout``."""

    position                : str = "position"
    light_intensity         : str = "light_intensity"
    light_fraction          : str = "light_fraction"
    distance_to_centroid    : str = "distance_to_centroid"
    local_light_density     : str = "local_light_density"
    direction_to_centroid   : str = "direction_to_centroid"
    direction_to_brightest  : str = "direction_to_brightest"
    inertia_eigenvalue      : str = "inertia_eigenvalue"
    inertia_eigenvalues     : str = "inertia_eigenvalues"
    intensity_rank          : str = "intensity_rank"

    edge_distance           : str = "edge_distance"
    displacement            : str = "displacement"
    inverse_square_distance : str = "inverse_square_distance"
    light_gradient          : str = "light_gradient"
    light_similarity        : str = "light_similarity"
    distance_rbf            : str = "distance_rbf"

    light_centroid          : str = "light_centroid"
    total_light             : str = "total_light"
    active_node_count       : str = "active_node_count"
    max_channel_light       : str = "max_channel_light"
    light_scale             : str = "light_scale"
    light_spread            : str = "light_spread"
    sharp_centroid          : str = "sharp_centroid"
    axis_spread             : str = "axis_spread"
    axis_skew               : str = "axis_skew"
    light_quantile          : str = "light_quantile"


class GraphAssembler:
    """Shared geometric and optical-moment primitives for graph and summary feature builders.

    Attributes:
        bidirectional      : Whether directed k-NN edges are mirrored in both directions.
        k_neighbors        : Configured number of nearest neighbors per node.
        direction_features : Whether unit vectors to centroid and brightest sensor are included.
        inertia_features   : Whether light-weighted covariance eigenvalues are included on nodes.
        rank_features      : Whether normalized per-event intensity rank is included on nodes.
        edge_rbf_count     : Number of Gaussian radial basis functions encoding edge distance.
        edge_rbf_max       : Upper distance bound in metres for radial basis function centers.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Extracts graph construction settings from the dataset configuration."""
        self.bidirectional      = config.graph.bidirectional
        self.k_neighbors        = config.graph.k_neighbors

        self.direction_features = config.graph.direction_features
        self.inertia_features   = config.graph.inertia_features
        self.rank_features      = config.graph.rank_features
        self.edge_rbf_count     = int(config.graph.edge_rbf_count)
        self.edge_rbf_max       = float(config.graph.edge_rbf_max)

    def _nearest_neighbors(self, positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Queries Euclidean k-nearest neighbors including self for every node."""
        effective_neighbors = self._effective_neighbors(positions.shape[0])
        tree                = cKDTree(positions)
        distances, indices  = tree.query(positions, k=effective_neighbors + 1)
        return distances.astype(np.float64), indices.astype(np.int64)

    def _effective_neighbors(self, number_of_nodes: int) -> int:
        """Clamps the requested neighbor count to the valid range for a graph of ``number_of_nodes``."""
        return max(1, min(int(self.k_neighbors), number_of_nodes - 1))

    def _light_covariance_eigenvalues(self, positions: np.ndarray, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes descending non-negative eigenvalues of the light-weighted position covariance."""
        centroid   = self._light_centroid(positions, light, total_light)
        centered   = positions - centroid[None, :]
        covariance = (centered * light[:, None]).T @ centered / total_light
        return np.clip(np.linalg.eigvalsh(covariance)[::-1], 0.0, None)

    def _light_centroid(self, positions: np.ndarray, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes the light-weighted spatial centroid of active sensors."""
        return (light[:, None] * positions).sum(axis=0) / total_light

    def _axis_moments(self, positions: np.ndarray, light: np.ndarray, total_light: float, centroid: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Computes light-weighted per-axis standard deviation and skewness around ``centroid``.

        Args:
            positions   : Sensor coordinates with shape ``(N, 3)``.
            light       : Per-sensor light intensities with shape ``(N,)``.
            total_light : Regularized total event light sum.
            centroid    : Light-weighted spatial centroid with shape ``(3,)``.

        Returns:
            Tuple ``(spread, skew)`` of per-axis standard deviations and third standardized moments.
        """
        centered = positions - centroid[None, :]
        weights  = light.astype(np.float64)[:, None]

        variance = (weights * centered ** 2).sum(axis=0) / total_light
        spread   = np.sqrt(np.clip(variance, 0.0, None))
        third    = (weights * centered ** 3).sum(axis=0) / total_light
        skew     = third / (spread ** 3 + GraphSettings.epsilon)

        return spread, skew

    def _sharp_light_centroid(self, positions: np.ndarray, light: np.ndarray) -> np.ndarray:
        """Computes the squared-light-weighted spatial centroid emphasizing the brightest sensors."""
        sharp_weights = light.astype(np.float64) ** 2
        return (sharp_weights[:, None] * positions).sum(axis=0) / (sharp_weights.sum() + GraphSettings.epsilon)

    def _weighted_quantiles(self, positions: np.ndarray, light: np.ndarray, quantiles: Sequence[float]) -> np.ndarray:
        """Computes light-weighted coordinate quantiles along each spatial axis.

        Args:
            positions : Sensor coordinates with shape ``(N, D)``.
            light     : Non-negative sensor weights with shape ``(N,)``.
            quantiles : Sequence of target quantile levels in ``[0, 1]``.

        Returns:
            Flattened array containing all axis coordinates for each requested quantile.
        """
        blocks = []
        for axis_index in range(positions.shape[1]):
            order             = np.argsort(positions[:, axis_index], kind=_GraphConstants.sort_kind)
            cumulative_weight = np.cumsum(light[order].astype(np.float64))
            targets           = np.asarray(quantiles) * cumulative_weight[-1]
            indices           = np.minimum(np.searchsorted(cumulative_weight, targets), positions.shape[0] - 1)
            blocks.append(positions[order][indices, axis_index])
        return np.stack(blocks, axis=1).reshape(-1)


class NodeFeatures(GraphAssembler):
    """Builds the per-node feature tensor for an event graph."""

    def _position(self, positions: np.ndarray) -> np.ndarray:
        """Returns sensor 3D coordinate columns."""
        return positions

    def _light_intensity(self, light: np.ndarray) -> np.ndarray:
        """Reshapes per-node light intensity into a column vector."""
        return light.reshape(-1, 1)

    def _light_fraction(self, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes each node's fraction of total event light."""
        return (light / total_light).astype(np.float32).reshape(-1, 1)

    def _distance_to_centroid(self, positions: np.ndarray, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes Euclidean distance from every node to the event light centroid."""
        centroid     = self._light_centroid(positions, light, total_light)
        displacement = positions - centroid[None, :]
        return np.linalg.norm(displacement, axis=1).astype(np.float32).reshape(-1, 1)

    def _local_light_density(self, light: np.ndarray, neighbor_indices: np.ndarray) -> np.ndarray:
        """Sums light intensities across each node's non-self nearest neighbors."""
        return light[neighbor_indices[:, 1:]].sum(axis=1).astype(np.float32).reshape(-1, 1)

    def _direction_to_centroid(self, positions: np.ndarray, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes unit direction vectors pointing from every node toward the light centroid."""
        centroid     = self._light_centroid(positions, light, total_light)
        displacement = centroid[None, :] - positions
        norm         = np.maximum(np.linalg.norm(displacement, axis=1, keepdims=True), GraphSettings.epsilon)
        return (displacement / norm).astype(np.float32)

    def _direction_to_brightest(self, positions: np.ndarray, light: np.ndarray) -> np.ndarray:
        """Computes unit direction vectors pointing from every node toward the brightest sensor."""
        brightest    = positions[int(np.argmax(light))]
        displacement = brightest[None, :] - positions
        norm         = np.maximum(np.linalg.norm(displacement, axis=1, keepdims=True), GraphSettings.epsilon)
        return (displacement / norm).astype(np.float32)

    def _inertia_eigenvalues(self, positions: np.ndarray, light: np.ndarray, total_light: float, number_of_nodes: int) -> np.ndarray:
        """Broadcasts light-covariance eigenvalues across all nodes in the event."""
        eigenvalues = self._light_covariance_eigenvalues(positions, light, total_light)
        return np.tile(eigenvalues.astype(np.float32), (number_of_nodes, 1))

    def _intensity_rank(self, light: np.ndarray, number_of_nodes: int) -> np.ndarray:
        """Computes normalized average-tie intensity rank in ``[0, 1]`` for every node."""
        ordinal = rankdata(light, method=_GraphConstants.rank_method) - 1.0
        return (ordinal.astype(np.float32) / max(number_of_nodes - 1, 1)).reshape(-1, 1)

    def build(self, positions: np.ndarray, light: np.ndarray, neighbor_indices: np.ndarray) -> torch.Tensor:
        """Assembles the float32 node feature tensor for one event graph.

        Args:
            positions        : Node coordinates with shape ``(N, 3)``.
            light            : Node light intensities with shape ``(N,)``.
            neighbor_indices : Nearest-neighbor index table with shape ``(N, k + 1)``.

        Returns:
            Float32 node feature tensor with shape ``(N, F_node)``.
        """
        number_of_nodes = positions.shape[0]
        total_light     = float(light.sum()) + GraphSettings.epsilon

        feature_columns = [
            self._position(positions),
            self._light_intensity(light),
            self._light_fraction(light, total_light),
            self._distance_to_centroid(positions, light, total_light),
            self._local_light_density(light, neighbor_indices),
        ]

        if self.direction_features:
            feature_columns.append(self._direction_to_centroid(positions, light, total_light))
            feature_columns.append(self._direction_to_brightest(positions, light))

        if self.inertia_features:
            feature_columns.append(self._inertia_eigenvalues(positions, light, total_light, number_of_nodes))

        if self.rank_features:
            feature_columns.append(self._intensity_rank(light, number_of_nodes))

        node_features = np.column_stack(feature_columns)
        return torch.tensor(node_features, dtype=torch.float32)


class EdgeFeatures(GraphAssembler):
    """Builds the edge index and edge attribute tensors for an event graph."""

    def _neighbor_pairs(self, number_of_nodes: int, neighbor_distances: np.ndarray, neighbor_indices: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Flattens non-self k-nearest-neighbor tables into source, destination, and distance arrays."""
        neighbor_indices_without_self   = neighbor_indices[:, 1:]
        neighbor_distances_without_self = neighbor_distances[:, 1:]

        destination = np.repeat(np.arange(number_of_nodes), neighbor_indices_without_self.shape[1]).astype(np.int64)
        source      = neighbor_indices_without_self.reshape(-1).astype(np.int64)
        distance    = neighbor_distances_without_self.reshape(-1).astype(np.float64)
        return source, destination, distance

    def _append_pairs(
        self,
        positions                : np.ndarray,
        pairs                    : tuple[np.ndarray, np.ndarray],
        source_node_indices      : np.ndarray,
        destination_node_indices : np.ndarray,
        distance                 : np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Appends explicit edge pairs and their Euclidean lengths to existing edge arrays."""
        extra_source, extra_destination = pairs
        extra_distance                  = np.linalg.norm(positions[extra_destination] - positions[extra_source], axis=1).astype(np.float64)

        return (
            np.concatenate([source_node_indices,      extra_source]),
            np.concatenate([destination_node_indices, extra_destination]),
            np.concatenate([distance,                 extra_distance]),
        )

    def _displacement(self, source_positions: np.ndarray, destination_positions: np.ndarray, distance: np.ndarray) -> np.ndarray:
        """Computes unit displacement vectors directed from source to destination nodes."""
        normalization = np.maximum(distance, GraphSettings.epsilon)
        return (destination_positions - source_positions) / normalization[:, None]

    def _distance(self, distance: np.ndarray) -> np.ndarray:
        """Reshapes edge distances into a single column vector."""
        return distance.reshape(-1, 1)

    def _inverse_square_distance(self, distance: np.ndarray) -> np.ndarray:
        """Computes regularized inverse-square Euclidean edge distances."""
        return (1.0 / (distance ** 2 + GraphSettings.epsilon)).reshape(-1, 1)

    def _light_gradient(self, source_light: np.ndarray, destination_light: np.ndarray) -> np.ndarray:
        """Computes signed destination-minus-source light differences along edges."""
        return (destination_light - source_light).reshape(-1, 1)

    def _light_similarity(self, source_light: np.ndarray, destination_light: np.ndarray) -> np.ndarray:
        """Computes bounded symmetric similarity between endpoint light intensities."""
        return (_GraphConstants.similarity_factor * np.minimum(source_light, destination_light) / (source_light + destination_light + GraphSettings.epsilon)).reshape(-1, 1)

    def _distance_rbf(self, distance: np.ndarray) -> np.ndarray:
        """Expands scalar edge distances across evenly spaced Gaussian radial basis functions."""
        centers = np.linspace(0.0, self.edge_rbf_max, self.edge_rbf_count)
        spacing = self.edge_rbf_max / max(self.edge_rbf_count - 1, 1)
        gamma   = 1.0 / (spacing ** 2 + GraphSettings.epsilon)
        return np.exp(-gamma * (distance[:, None] - centers[None, :]) ** 2)

    def _edge_components(
        self,
        positions                : np.ndarray,
        light                    : np.ndarray,
        source_node_indices      : np.ndarray,
        destination_node_indices : np.ndarray,
        distance                 : np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Compute directional and symmetric edge feature components for one edge set.

        Args:
            positions                : Active sensor coordinates of shape ``(N, 3)``.
            light                    : Active sensor light readings of shape ``(N,)``.
            source_node_indices      : Source node index per directed edge.
            destination_node_indices : Destination node index per directed edge.
            distance                 : Euclidean length per directed edge.

        Returns:
            Tuple of displacement, Euclidean distance, normalized log-light ratio, sum, difference, and optional RBF encodings.
        """
        source_positions      = positions[source_node_indices]
        destination_positions = positions[destination_node_indices]
        source_light          = light[source_node_indices].astype(np.float64)
        destination_light     = light[destination_node_indices].astype(np.float64)

        displacement            = self._displacement(source_positions, destination_positions, distance)
        distance_column         = self._distance(distance)
        inverse_square_distance = self._inverse_square_distance(distance)
        light_gradient          = self._light_gradient(source_light, destination_light)
        light_similarity        = self._light_similarity(source_light, destination_light)
        distance_rbf            = self._distance_rbf(distance) if self.edge_rbf_count > 0 else None

        return displacement, distance_column, inverse_square_distance, light_gradient, light_similarity, distance_rbf

    def _assemble(
        self,
        displacement            : np.ndarray,
        distance                : np.ndarray,
        inverse_square_distance : np.ndarray,
        light_gradient          : np.ndarray,
        light_similarity        : np.ndarray,
        distance_rbf            : np.ndarray | None,
    ) -> np.ndarray:
        """Concatenates all active edge feature blocks into a float32 feature matrix."""
        columns = [distance, displacement, inverse_square_distance, light_gradient, light_similarity]
        if distance_rbf is not None:
            columns.append(distance_rbf)
        return np.column_stack(columns).astype(np.float32)

    def _interleave_bidirectional(
        self,
        source_node_indices      : np.ndarray,
        destination_node_indices : np.ndarray,
        forward_features         : np.ndarray,
        reverse_features         : np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Interleave forward and reverse edges with their corresponding feature rows.

        Args:
            source_node_indices      : Forward edge source node indices.
            destination_node_indices : Forward edge destination node indices.
            forward_features         : Feature matrix for forward edges.
            reverse_features         : Feature matrix for reverse edges.

        Returns:
            Tuple of bidirectional ``edge_index`` and interleaved ``edge_attr`` tensors.
        """
        stride                  = _GraphConstants.direction_count
        interleaved_source      = np.empty(source_node_indices.shape[0] * stride, dtype=np.int64)
        interleaved_destination = np.empty(destination_node_indices.shape[0] * stride, dtype=np.int64)

        interleaved_source[0::stride]      = source_node_indices
        interleaved_source[1::stride]      = destination_node_indices
        interleaved_destination[0::stride] = destination_node_indices
        interleaved_destination[1::stride] = source_node_indices

        interleaved_features            = np.empty((forward_features.shape[0] * stride, forward_features.shape[1]), dtype=np.float32)
        interleaved_features[0::stride] = forward_features
        interleaved_features[1::stride] = reverse_features

        edge_index = torch.tensor(np.vstack([interleaved_source, interleaved_destination]), dtype=torch.long)
        edge_attr  = torch.tensor(interleaved_features, dtype=torch.float32)
        return edge_index, edge_attr

    def build(
        self,
        positions          : np.ndarray,
        light              : np.ndarray,
        neighbor_distances : np.ndarray,
        neighbor_indices   : np.ndarray,
        extra_pairs        : tuple[np.ndarray, np.ndarray] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Constructs edge connectivity and edge attributes for one event graph.

        Args:
            positions          : Node coordinates with shape ``(N, 3)``.
            light              : Node light intensities with shape ``(N,)``.
            neighbor_distances : Nearest-neighbor distance table for real nodes.
            neighbor_indices   : Nearest-neighbor index table for real nodes.
            extra_pairs        : Optional ``(source, destination)`` index arrays for extra edges.

        Returns:
            Tuple ``(edge_index, edge_attr)`` of PyTorch tensors.
        """
        number_of_nodes                                         = int(neighbor_indices.shape[0])
        source_node_indices, destination_node_indices, distance = self._neighbor_pairs(number_of_nodes, neighbor_distances, neighbor_indices)

        if extra_pairs is not None:
            source_node_indices, destination_node_indices, distance = self._append_pairs(positions, extra_pairs, source_node_indices, destination_node_indices, distance)

        displacement, distance_column, inverse_square_distance, light_gradient, light_similarity, distance_rbf = self._edge_components(
            positions, light, source_node_indices, destination_node_indices, distance
        )
        forward_features = self._assemble(displacement, distance_column, inverse_square_distance, light_gradient, light_similarity, distance_rbf)

        if self.bidirectional:
            reverse_features = self._assemble(-displacement, distance_column, inverse_square_distance, -light_gradient, light_similarity, distance_rbf)
            return self._interleave_bidirectional(source_node_indices, destination_node_indices, forward_features, reverse_features)

        edge_index = torch.tensor(np.vstack([source_node_indices, destination_node_indices]), dtype=torch.long)
        edge_attr  = torch.tensor(forward_features, dtype=torch.float32)
        return edge_index, edge_attr


class GraphFeatures(GraphAssembler):
    """Builds the event-level graph scalar summary tensor.

    Attributes:
        moment_features : Whether sharp centroid, axis spread, and axis skew are included.
        quantiles       : Ordered quantile levels for light-weighted coordinate percentiles.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Initializes graph scalar settings from the dataset configuration."""
        super().__init__(config)
        self.moment_features = config.graph.graph_moment_features
        self.quantiles       = tuple(float(quantile) for quantile in config.graph.graph_quantiles)

    def _light_scale(self, light: np.ndarray, number_of_nodes: int) -> np.ndarray:
        """Computes total light, active sensor count, and peak channel intensity."""
        return np.array([light.sum(), float(number_of_nodes), light.max()], dtype=np.float64)

    def _spread_scales(self, positions: np.ndarray, light: np.ndarray, total_light: float) -> np.ndarray:
        """Computes square-root eigenvalues describing principal spatial light spread."""
        return np.sqrt(self._light_covariance_eigenvalues(positions, light, total_light))

    def build(self, positions: np.ndarray, light: np.ndarray) -> torch.Tensor:
        """Assembles the ``(1, F_graph)`` float32 graph-level feature tensor.

        Args:
            positions : Real sensor coordinates with shape ``(N, 3)``.
            light     : Real sensor light intensities with shape ``(N,)``.

        Returns:
            Float32 graph-level attribute tensor with leading batch dimension 1.
        """
        number_of_nodes = int(positions.shape[0])
        total_light     = float(light.sum()) + GraphSettings.epsilon

        centroid      = self._light_centroid(positions, light, total_light)
        light_scale   = self._light_scale(light, number_of_nodes)
        spread_scales = self._spread_scales(positions, light, total_light)

        blocks = [centroid, light_scale, spread_scales]

        if self.moment_features:
            axis_spread, axis_skew = self._axis_moments(positions, light, total_light, centroid)
            blocks.append(self._sharp_light_centroid(positions, light))
            blocks.append(axis_spread)
            blocks.append(axis_skew)

        if self.quantiles:
            blocks.append(self._weighted_quantiles(positions, light, self.quantiles))

        graph_features = np.concatenate(blocks).astype(np.float32)
        return torch.tensor(graph_features, dtype=torch.float32).unsqueeze(0)


class GlobalNode(GraphAssembler):
    """Appends a virtual centroid node connected to all real sensors.

    Attributes:
        enabled : Whether the global virtual node is inserted into each event graph.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Initializes global-node wiring settings from the dataset configuration."""
        super().__init__(config)
        self.enabled = config.graph.global_node

    def append(self, positions: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Appends the virtual node at the event light centroid with mean intensity."""
        total_light = float(light.sum()) + GraphSettings.epsilon
        centroid    = self._light_centroid(positions, light, total_light)

        positions = np.vstack([positions, centroid[None, :]]).astype(np.float32)
        light     = np.append(light, light.mean()).astype(np.float32)
        return positions, light

    def extend_neighbors(
        self,
        positions          : np.ndarray,
        light              : np.ndarray,
        neighbor_distances : np.ndarray,
        neighbor_indices   : np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Adds a neighbor row for the global node pointing to the brightest real sensors."""
        neighbor_count = neighbor_indices.shape[1] - 1
        global_index   = positions.shape[0] - 1

        brightest = np.argsort(light[:global_index])[::-1][:neighbor_count]
        indices   = np.concatenate([[global_index], brightest]).astype(np.int64)
        distances = np.linalg.norm(positions[indices] - positions[global_index][None, :], axis=1).astype(np.float64)

        return np.vstack([neighbor_distances, distances[None, :]]), np.vstack([neighbor_indices, indices[None, :]])

    def pairs(self, number_of_nodes: int) -> tuple[np.ndarray, np.ndarray]:
        """Generates star-topology edge pairs linking every real node with the global node."""
        real         = np.arange(number_of_nodes - 1, dtype=np.int64)
        global_index = np.full(number_of_nodes - 1, number_of_nodes - 1, dtype=np.int64)

        if self.bidirectional:
            return real, global_index

        return np.concatenate([real, global_index]), np.concatenate([global_index, real])


class ActiveNodeSelector:
    """Filters and caps sensor channels to form the active node set of an event graph.

    Attributes:
        active_only      : Whether dark channels with zero light are excluded.
        max_active_nodes : Maximum retained nodes (0 disables capping).
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Initializes active-node selection thresholds from the dataset configuration."""
        self.active_only      = config.graph.active_only
        self.max_active_nodes = int(config.graph.max_active_nodes)

    def _active_indices(self, light: np.ndarray) -> np.ndarray:
        """Returns indices of lit channels or all channels depending on ``active_only``."""
        if self.active_only:
            return np.nonzero(light > 0.0)[0]
        return np.arange(light.shape[0])

    def _apply_budget(self, indices: np.ndarray, light: np.ndarray) -> np.ndarray:
        """Retains at most ``max_active_nodes`` brightest channels when a node cap is set."""
        if self.max_active_nodes > 0 and indices.shape[0] > self.max_active_nodes:
            brightest_first = np.argsort(light[indices])[::-1]
            indices         = indices[brightest_first[: self.max_active_nodes]]
        return indices

    def _enforce_floor(self, indices: np.ndarray) -> np.ndarray:
        """Verifies that enough nodes remain to form k-nearest-neighbor edges.

        Args:
            indices : Candidate active sensor indices.

        Returns:
            Validated sensor index array.

        Raises:
            ValueError : If fewer than ``GraphSettings.minimum_nodes`` channels remain.
        """
        if indices.shape[0] < GraphSettings.minimum_nodes:
            raise ValueError(f"Only {indices.shape[0]} sensor(s) carry light; at least {GraphSettings.minimum_nodes} are required to build k-nearest-neighbour edges. Raise physics.detection_efficiency or physics.scale_factor, or set graph.active_only=false.")
        return indices

    def select(self, positions: np.ndarray, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Selects, caps, validates, and channel-sorts active sensor positions and light values.

        Args:
            positions : Full detector sensor coordinates with shape ``(C, 3)``.
            light     : Per-channel light intensities with shape ``(C,)``.

        Returns:
            Tuple ``(selected_positions, selected_light)`` ordered by ascending channel index.
        """
        indices = self._active_indices(light)
        indices = self._apply_budget(indices, light)
        indices = self._enforce_floor(indices)

        indices = np.sort(indices)
        return positions[indices], light[indices]


class Graph:
    """Orchestrates node selection, topology wiring, and feature tensor construction.

    Attributes:
        config         : Full dataset configuration.
        node_selector  : Active channel selector and budget enforcer.
        global_node    : Optional virtual global-node builder.
        node_features  : Per-node feature matrix assembler.
        edge_features  : Edge connectivity and attribute assembler.
        graph_features : Graph-level scalar feature assembler.
        graph_scalars  : Whether graph-level scalar features are attached to ``Data``.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Initializes all graph-building subcomponents from the dataset configuration."""
        self.config         = config
        self.node_selector  = ActiveNodeSelector(config)
        self.global_node    = GlobalNode(config)
        self.node_features  = NodeFeatures(config)
        self.edge_features  = EdgeFeatures(config)
        self.graph_features = GraphFeatures(config)
        self.graph_scalars  = config.graph.graph_scalar_features

    def build_from_arrays(self, positions: np.ndarray, light: np.ndarray) -> Data:
        """Builds a PyTorch Geometric ``Data`` object from sensor coordinates and intensities.

        Args:
            positions : Sensor positions with shape ``(C, 3)``.
            light     : Per-channel light intensities with shape ``(C,)``.

        Returns:
            PyTorch Geometric ``Data`` graph containing ``x``, ``edge_index``, ``edge_attr``,
            and optionally ``graph_attr``.
        """
        positions = np.asarray(positions, dtype=np.float32)
        light     = np.maximum(np.asarray(light, dtype=np.float32), 0.0)

        positions, light = self.node_selector.select(positions, light)

        neighbor_distances, neighbor_indices = self.node_features._nearest_neighbors(positions)
        extra_pairs                          = None
        scalar_positions, scalar_light       = positions, light

        if self.global_node.enabled:
            positions, light                     = self.global_node.append(positions, light)
            neighbor_distances, neighbor_indices = self.global_node.extend_neighbors(positions, light, neighbor_distances, neighbor_indices)
            extra_pairs                          = self.global_node.pairs(positions.shape[0])

        real_count            = scalar_positions.shape[0]
        node_features         = self.node_features.build(positions, light, neighbor_indices)
        edge_index, edge_attr = self.edge_features.build(positions, light, neighbor_distances[:real_count], neighbor_indices[:real_count], extra_pairs)

        data = Data(x=node_features, edge_index=edge_index, edge_attr=edge_attr)
        if self.graph_scalars:
            data.graph_attr = self.graph_features.build(scalar_positions, scalar_light)
        return data


class FeatureSchema:
    """Probes the configured graph builder to determine tensor feature widths.

    Attributes:
        builder : Configured ``Graph`` builder used to synthesize a probe event.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Initializes the feature schema probe from the dataset configuration."""
        self.builder = Graph(config)

    def dimensions(self) -> tuple[int, int, int]:
        """Returns ``(node_dim, edge_dim, graph_dim)`` for the current graph configuration."""
        generator = np.random.default_rng(_GraphConstants.probe_seed)
        positions = generator.normal(size=(GraphSettings.probe_nodes, len(CoordinateAxes.names))).astype(np.float32)
        light     = (generator.random(GraphSettings.probe_nodes) + GraphSettings.probe_light_floor).astype(np.float32)
        data      = self.builder.build_from_arrays(positions, light)

        graph_dimension = int(data.graph_attr.shape[1]) if _GraphConstants.graph_attr_key in data else 0
        return int(data.x.shape[1]), int(data.edge_attr.shape[1]), graph_dimension


class FeatureLayout:
    """Enumerates ordered ``(feature_name, group_name)`` metadata matching graph tensors.

    Attributes:
        direction_features    : Whether directional node features are enabled.
        inertia_features      : Whether inertia eigenvalue node features are enabled.
        rank_features         : Whether intensity rank node feature is enabled.
        edge_rbf_count        : Number of distance radial basis edge features.
        graph_scalar_features : Whether graph-level scalar features are enabled.
        graph_moment_features : Whether higher-order graph moment features are enabled.
        graph_quantiles       : Quantile levels included in graph scalar features.
    """

    def __init__(self, config: DatasetConfig) -> None:
        """Captures feature toggles from the dataset configuration."""
        self.direction_features    = config.graph.direction_features
        self.inertia_features      = config.graph.inertia_features
        self.rank_features         = config.graph.rank_features
        self.edge_rbf_count        = int(config.graph.edge_rbf_count)
        self.graph_scalar_features = config.graph.graph_scalar_features
        self.graph_moment_features = config.graph.graph_moment_features
        self.graph_quantiles       = tuple(float(quantile) for quantile in config.graph.graph_quantiles)

    def node_features(self) -> list[tuple[str, str]]:
        """Returns ordered ``(name, group)`` entries for all enabled node feature channels."""
        names   = _FeatureSchemaNames
        layout  = [(f"{names.position}_{axis}", names.position) for axis in CoordinateAxes.names]
        layout += [(names.light_intensity,      names.light_intensity)]
        layout += [(names.light_fraction,       names.light_fraction)]
        layout += [(names.distance_to_centroid, names.distance_to_centroid)]
        layout += [(names.local_light_density,  names.local_light_density)]

        if self.direction_features:
            layout += [(f"{names.direction_to_centroid}_{axis}",  names.direction_to_centroid)  for axis in CoordinateAxes.names]
            layout += [(f"{names.direction_to_brightest}_{axis}", names.direction_to_brightest) for axis in CoordinateAxes.names]

        if self.inertia_features:
            layout += [(f"{names.inertia_eigenvalue}_{index}", names.inertia_eigenvalues) for index in range(1, len(CoordinateAxes.names) + 1)]

        if self.rank_features:
            layout += [(names.intensity_rank, names.intensity_rank)]

        return layout

    def edge_features(self) -> list[tuple[str, str]]:
        """Returns ordered ``(name, group)`` entries for all enabled edge feature channels."""
        names   = _FeatureSchemaNames
        layout  = [(names.edge_distance,            names.edge_distance)]
        layout += [(f"{names.displacement}_{axis}", names.displacement) for axis in CoordinateAxes.names]
        layout += [(names.inverse_square_distance,  names.inverse_square_distance)]
        layout += [(names.light_gradient,           names.light_gradient)]
        layout += [(names.light_similarity,         names.light_similarity)]

        if self.edge_rbf_count > 0:
            layout += [(f"{names.distance_rbf}_{index:02d}", names.distance_rbf) for index in range(self.edge_rbf_count)]

        return layout

    def graph_features(self) -> list[tuple[str, str]]:
        """Returns ordered ``(name, group)`` entries for all enabled graph scalar channels."""
        if not self.graph_scalar_features:
            return []

        names   = _FeatureSchemaNames
        layout  = [(f"{names.light_centroid}_{axis}", names.light_centroid) for axis in CoordinateAxes.names]
        layout += [(names.total_light,                names.light_scale)]
        layout += [(names.active_node_count,          names.light_scale)]
        layout += [(names.max_channel_light,          names.light_scale)]
        layout += [(f"{names.light_spread}_{index}",  names.light_spread) for index in range(1, len(CoordinateAxes.names) + 1)]

        if self.graph_moment_features:
            layout += [(f"{names.sharp_centroid}_{axis}", names.sharp_centroid) for axis in CoordinateAxes.names]
            layout += [(f"{names.axis_spread}_{axis}",    names.axis_spread)    for axis in CoordinateAxes.names]
            layout += [(f"{names.axis_skew}_{axis}",      names.axis_skew)      for axis in CoordinateAxes.names]

        for quantile in self.graph_quantiles:
            layout += [(f"{names.light_quantile}_{axis}_q{int(round(quantile * MeasurementUnits.percent)):02d}", names.light_quantile) for axis in CoordinateAxes.names]

        return layout

    @staticmethod
    def group_index(layout: Sequence[tuple[str, str]]) -> dict[str, list[int]]:
        """Maps each feature group name to the list of channel indices belonging to that group.

        Args:
            layout : Sequence of ``(feature_name, group_name)`` pairs.

        Returns:
            Dictionary mapping group names to ascending channel index lists.
        """
        groups: dict[str, list[int]] = {}
        for index, (_, group) in enumerate(layout):
            groups.setdefault(group, []).append(index)
        return groups
