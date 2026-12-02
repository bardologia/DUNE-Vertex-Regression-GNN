"""Reusable GNN building blocks: encoders, pooling layers, regression heads, and clamping."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data  import Batch, Data
from torch_geometric.nn    import GATv2Conv, SAGPooling, Set2Set
from torch_geometric.utils import scatter, to_dense_batch

from configuration.architectures import ArchitectureSettings, BaseGNNConfig


class ModuleFactory:
    """Factory helpers for activations, normalizations, pooling, heads, and weight initialization."""

    @staticmethod
    def activation(name: str) -> nn.Module:
        """Instantiate an activation module from its canonical registry name."""
        return getattr(nn, dict(ArchitectureSettings.activations)[name])()

    @classmethod
    def norm(cls, name: str, dimension: int) -> nn.Module:
        """Build a feature normalization layer.

        Args:
            name      : Normalization kind ('layer', 'batch', or 'none').
            dimension : Feature width to normalize.

        Returns:
            Initialized normalization module.

        Raises:
            ValueError : If name is not a supported normalization kind.
        """
        if name == "layer":
            return nn.LayerNorm(dimension)
        if name == "batch":
            return nn.BatchNorm1d(dimension)
        if name == "none":
            return nn.Identity()
        raise ValueError(f"Unknown normalization '{name}'")

    @classmethod
    def pooling(cls, config: BaseGNNConfig, hidden_dim: int) -> nn.Module:
        """Build the graph-level pooling module specified by config.

        Args:
            config     : Architecture configuration declaring pooling type and parameters.
            hidden_dim : Input node-embedding width.

        Returns:
            Initialized pooling module exposing an out_dim attribute.

        Raises:
            ValueError : If config.pooling is unrecognized.
        """
        if config.pooling == "mean_max":
            return MeanMaxPool(hidden_dim)
        if config.pooling == "mean_max_sum":
            return MeanMaxSumPool(hidden_dim)
        if config.pooling == "sagpool_multiscale":
            return MultiScalePool(hidden_dim, num_levels=config.pool_num_levels, ratio=config.sag_ratio)
        if config.pooling == "set2set":
            return Set2SetPool(hidden_dim, processing_steps=config.set2set_steps)
        raise ValueError(f"Unknown pooling '{config.pooling}'")

    @classmethod
    def head(cls, config: BaseGNNConfig, input_dim: int) -> nn.Module:
        """Build the regression head specified by config.

        Args:
            config    : Architecture configuration declaring head type and dimensions.
            input_dim : Width of the pooled graph representation entering the head.

        Returns:
            Initialized regression head module.

        Raises:
            ValueError : If config.head_type is unrecognized.
        """
        if config.head_type == "hierarchical":
            return HierarchicalRegressionHead(input_dim, config)
        if config.head_type == "cascade":
            return CascadeRegressionHead(input_dim, config)
        if config.head_type == "mlp":
            return MLPRegressionHead(input_dim, config)
        raise ValueError(f"Unknown head type '{config.head_type}'")

    @staticmethod
    def initialize(module: nn.Module) -> None:
        """Apply Kaiming uniform initialization to Linear layers and unit init to norm layers."""
        for submodule in module.modules():
            if isinstance(submodule, nn.Linear):
                nn.init.kaiming_uniform_(submodule.weight, nonlinearity="relu")
                if submodule.bias is not None:
                    nn.init.zeros_(submodule.bias)
            elif isinstance(submodule, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.constant_(submodule.weight, 1.0)
                nn.init.constant_(submodule.bias, 0.0)


class DropPath(nn.Module):
    """Stochastic depth regularization applied per sample or per graph in a batch."""

    def __init__(self, drop_probability: float) -> None:
        """Initialize DropPath with the given residual drop probability."""
        super().__init__()
        self.drop_probability = drop_probability

    def forward(self, x: torch.Tensor, batch: torch.Tensor | None = None) -> torch.Tensor:
        """Randomly drop residual paths during training while preserving expected scale.

        Args:
            x     : Input tensor of node or sample features.
            batch : Optional graph-membership vector so all nodes in a graph share one mask.

        Returns:
            Masked and rescaled feature tensor.
        """
        if not self.training or self.drop_probability == 0.0:
            return x

        keep_probability = 1.0 - self.drop_probability

        if batch is None:
            mask_shape     = (x.shape[0],) + (1,) * (x.ndim - 1)
            bernoulli_mask = (torch.rand(mask_shape, dtype=x.dtype, device=x.device) < keep_probability).to(x.dtype)
            return x * bernoulli_mask / keep_probability

        number_of_graphs = int(batch.max().item()) + 1
        graph_mask       = (torch.rand(number_of_graphs, dtype=x.dtype, device=x.device) < keep_probability).to(x.dtype)
        node_mask        = graph_mask[batch].view((-1,) + (1,) * (x.ndim - 1))
        return x * node_mask / keep_probability


class FeedForward(nn.Module):
    """Two-layer position-wise feed-forward network used inside GPS layers."""

    def __init__(self, dimension: int, ffn_ratio: float, dropout: float, activation: str) -> None:
        """Initialize the feed-forward block with expansion ratio, dropout, and activation.

        Args:
            dimension  : Input and output feature width.
            ffn_ratio  : Hidden-layer width multiplier relative to dimension.
            dropout    : Dropout probability applied after each linear projection.
            activation : Name of the nonlinearity in ArchitectureSettings.activations.
        """
        super().__init__()
        hidden   = int(dimension * ffn_ratio)
        self.net = nn.Sequential(
            nn.Linear(dimension, hidden),
            ModuleFactory.activation(activation),
            nn.Dropout(dropout),
            nn.Linear(hidden, dimension),
            nn.Dropout(dropout),
        )
        ModuleFactory.initialize(self.net)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the feed-forward network to node representations."""
        return self.net(x)


class MeanPooling(nn.Module):
    """Per-graph arithmetic mean scatter pooling over node features."""

    def forward(self, features: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Compute mean node features for each graph in batch."""
        return scatter(features, batch, dim=0, reduce="mean")


class MaxPooling(nn.Module):
    """Per-graph elementwise maximum scatter pooling over node features."""

    def forward(self, features: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Compute maximum node features for each graph in batch."""
        return scatter(features, batch, dim=0, reduce="max")


class LogSumPooling(nn.Module):
    """Signed log1p-compressed sum scatter pooling over node features."""

    def forward(self, features: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Compute signed log-compressed summed node features per graph."""
        totals = scatter(features, batch, dim=0, reduce="sum")
        return torch.sign(totals) * torch.log1p(totals.abs())


class MeanMaxPool(nn.Module):
    """Concatenated mean and max graph-level readout."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize mean and max pooling operators for hidden_dim features."""
        super().__init__()
        self.mean_pool = MeanPooling()
        self.max_pool  = MaxPooling()
        self.out_dim   = 2 * hidden_dim

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Concatenate mean and max pooled graph embeddings."""
        return torch.cat([self.mean_pool(node_features, batch), self.max_pool(node_features, batch)], dim=-1)


class MeanMaxSumPool(nn.Module):
    """Concatenated mean, max, and signed log-sum graph-level readout."""

    def __init__(self, hidden_dim: int) -> None:
        """Initialize mean, max, and log-sum pooling operators for hidden_dim features."""
        super().__init__()
        self.mean_pool = MeanPooling()
        self.max_pool  = MaxPooling()
        self.sum_pool  = LogSumPooling()
        self.out_dim   = 3 * hidden_dim

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Concatenate mean, max, and log-sum pooled graph embeddings."""
        return torch.cat([self.mean_pool(node_features, batch), self.max_pool(node_features, batch), self.sum_pool(node_features, batch)], dim=-1)


class MultiScalePool(nn.Module):
    """Hierarchical multi-scale readout stacking SAGPooling coarsening levels."""

    def __init__(self, hidden_dim: int, num_levels: int, ratio: float) -> None:
        """Initialize SAGPooling stages and mean-max readouts across scales.

        Args:
            hidden_dim : Node feature width at every scale.
            num_levels : Total number of readout scales including the full graph.
            ratio      : Fraction of nodes retained by each SAGPooling step.
        """
        super().__init__()
        self.sag_pools = nn.ModuleList([SAGPooling(hidden_dim, ratio=ratio, GNN=GATv2Conv) for _ in range(num_levels - 1)])
        self.mean_pool = MeanPooling()
        self.max_pool  = MaxPooling()
        self.out_dim   = 2 * hidden_dim * num_levels

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Aggregate mean and max readouts across progressively coarsened graphs."""
        readouts = [torch.cat([self.mean_pool(node_features, batch), self.max_pool(node_features, batch)], dim=-1)]

        current_features, current_edge_index, current_edge_attr, current_batch = node_features, edge_index, edge_attr, batch
        for pool in self.sag_pools:
            current_features, current_edge_index, current_edge_attr, current_batch, _, _ = pool(current_features, current_edge_index, edge_attr=current_edge_attr, batch=current_batch)
            readouts.append(torch.cat([self.mean_pool(current_features, current_batch), self.max_pool(current_features, current_batch)], dim=-1))

        return torch.cat(readouts, dim=-1)


class Set2SetPool(nn.Module):
    """Iterative attention-based Set2Set graph readout."""

    def __init__(self, hidden_dim: int, processing_steps: int) -> None:
        """Initialize the Set2Set module with hidden_dim width and processing_steps iterations."""
        super().__init__()
        self.set2set = Set2Set(hidden_dim, processing_steps=processing_steps)
        self.out_dim = 2 * hidden_dim

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Compute Set2Set graph embeddings from node features and batch assignments."""
        return self.set2set(node_features, batch)


class GPSLayer(nn.Module):
    """Single GPS block combining local GATv2 message passing and global self-attention."""

    def __init__(
        self,
        hidden_dim        : int,
        edge_dim          : int,
        heads             : int,
        dropout           : float,
        attention_dropout : float,
        ffn_ratio         : float,
        drop_path         : float,
        normalization     : str,
        activation        : str,
    ) -> None:
        """Initialize local GATv2, global attention, fusion gate, FFN, and normalization submodules.

        Args:
            hidden_dim        : Node feature width throughout the layer.
            edge_dim          : Edge attribute feature width.
            heads             : Number of attention heads for local and global branches.
            dropout           : Dropout probability for message passing and FFN.
            attention_dropout : Dropout probability for global self-attention weights.
            ffn_ratio         : Expansion factor for the feed-forward block.
            drop_path         : Stochastic depth drop probability for residual branches.
            normalization     : Normalization kind ('layer', 'batch', or 'none').
            activation        : Activation name for the feed-forward block.
        """
        super().__init__()
        self.norm_local  = ModuleFactory.norm(normalization, hidden_dim)
        self.norm_global = ModuleFactory.norm(normalization, hidden_dim)
        self.norm_ffn    = ModuleFactory.norm(normalization, hidden_dim)

        self.local_conv  = GATv2Conv(hidden_dim, hidden_dim, heads=heads, concat=False, dropout=dropout, edge_dim=edge_dim, add_self_loops=True, share_weights=False)
        self.global_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=heads, dropout=attention_dropout, batch_first=True)

        self.gate      = nn.Sequential(nn.Linear(hidden_dim * 2, hidden_dim), nn.Sigmoid())
        self.ffn       = FeedForward(hidden_dim, ffn_ratio, dropout, activation)
        self.drop_path = DropPath(drop_path)

        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize gate linear weights with Xavier uniform and norms to identity."""
        for module in self.gate.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight)
                nn.init.zeros_(module.bias)
        for norm_module in (self.norm_local, self.norm_global, self.norm_ffn):
            if isinstance(norm_module, (nn.LayerNorm, nn.BatchNorm1d)):
                nn.init.constant_(norm_module.weight, 1.0)
                nn.init.constant_(norm_module.bias, 0.0)

    def _global_attention(self, node_features: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        """Compute dense multi-head self-attention across nodes belonging to each graph.

        Args:
            node_features : Node feature matrix of shape (num_nodes, hidden_dim).
            batch         : Graph membership index vector of shape (num_nodes,).

        Returns:
            Global self-attention representation of shape (num_nodes, hidden_dim).
        """
        normalized_features              = self.norm_global(node_features)
        dense_batch_features, valid_mask = to_dense_batch(normalized_features, batch)

        batch_size, max_nodes, dimension = dense_batch_features.shape
        number_of_heads                  = self.global_attn.num_heads
        head_dimension                   = dimension // number_of_heads

        projected             = F.linear(dense_batch_features, self.global_attn.in_proj_weight, self.global_attn.in_proj_bias)
        queries, keys, values = projected.chunk(3, dim=-1)

        queries = queries.reshape(batch_size, max_nodes, number_of_heads, head_dimension).transpose(1, 2)
        keys    = keys.reshape(batch_size, max_nodes, number_of_heads, head_dimension).transpose(1, 2)
        values  = values.reshape(batch_size, max_nodes, number_of_heads, head_dimension).transpose(1, 2)

        attention_mask      = None if valid_mask.all() else valid_mask[:, None, None, :]
        dropout_probability = self.global_attn.dropout if self.training else 0.0
        attention_output    = F.scaled_dot_product_attention(queries, keys, values, attn_mask=attention_mask, dropout_p=dropout_probability)
        attention_output    = attention_output.transpose(1, 2).reshape(batch_size, max_nodes, dimension)
        attention_output    = self.global_attn.out_proj(attention_output)

        return attention_output[valid_mask]

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Fuse local GATv2 features with global self-attention and apply the FFN residual block.

        Args:
            node_features : Node feature matrix of shape (num_nodes, hidden_dim).
            edge_index    : COO edge index tensor of shape (2, num_edges).
            batch         : Graph membership index vector of shape (num_nodes,).
            edge_attr     : Optional edge feature matrix of shape (num_edges, edge_dim).

        Returns:
            Updated node feature matrix of shape (num_nodes, hidden_dim).
        """
        local_representation  = self.local_conv(self.norm_local(node_features), edge_index, edge_attr=edge_attr)
        global_representation = self._global_attention(node_features, batch)

        gate_values          = self.gate(torch.cat([local_representation, global_representation], dim=-1))
        fused_representation = gate_values * local_representation + (1.0 - gate_values) * global_representation
        node_features        = node_features + self.drop_path(fused_representation, batch)

        node_features = node_features + self.drop_path(self.ffn(self.norm_ffn(node_features)), batch)
        return node_features


class GPSEncoder(nn.Module):
    """Stack of GPS layers preceded by an input linear projection and normalization."""

    def __init__(self, config: BaseGNNConfig) -> None:
        """Build the input projection and linearly scheduled DropPath stack of GPS layers."""
        super().__init__()
        self.input_proj = nn.Sequential(nn.Linear(config.input_dim, config.hidden_dim), ModuleFactory.norm(config.normalization, config.hidden_dim))
        ModuleFactory.initialize(self.input_proj)

        drop_path_rates = [rate.item() for rate in torch.linspace(0, config.drop_path_rate, config.num_layers)]
        self.layers     = nn.ModuleList([
            GPSLayer(
                hidden_dim        = config.hidden_dim,
                edge_dim          = config.edge_dim,
                heads             = config.heads,
                dropout           = config.dropout,
                attention_dropout = config.attention_dropout,
                ffn_ratio         = config.ffn_ratio,
                drop_path         = drop_path_rates[index],
                normalization     = config.normalization,
                activation        = config.activation,
            )
            for index in range(config.num_layers)
        ])
        self.out_dim = config.hidden_dim

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Project input node features and propagate through all GPS layers."""
        node_features = self.input_proj(node_features)
        for layer in self.layers:
            node_features = layer(node_features, edge_index, batch, edge_attr=edge_attr)
        return node_features


class MessagePassingEncoder(nn.Module):
    """Generic pre-norm residual message-passing encoder parameterized by a convolution builder."""

    def __init__(self, config: BaseGNNConfig, convolution: Callable[..., nn.Module], edge_mode: str) -> None:
        """Initialize input projection, convolution stack, normalizations, and stochastic depth.

        Args:
            config      : Architecture configuration specifying dimensions and depth.
            convolution : Callable returning one PyG convolution module given config.
            edge_mode   : Edge attribute forwarding mode ('attr' or 'none').
        """
        super().__init__()
        self.edge_mode  = edge_mode
        self.input_proj = nn.Sequential(nn.Linear(config.input_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim))

        self.convolutions = nn.ModuleList([convolution(config) for _ in range(config.num_layers)])
        self.norms        = nn.ModuleList([ModuleFactory.norm(config.normalization, config.hidden_dim) for _ in range(config.num_layers)])
        self.activation   = ModuleFactory.activation(config.activation)
        self.dropout      = nn.Dropout(config.dropout)

        drop_path_rates = [rate.item() for rate in torch.linspace(0, config.drop_path_rate, config.num_layers)]
        self.drop_paths = nn.ModuleList([DropPath(rate) for rate in drop_path_rates])

        self.out_dim = config.hidden_dim
        ModuleFactory.initialize(self.input_proj)

    def _apply_convolution(self, convolution: nn.Module, node_features: torch.Tensor, edge_index: torch.Tensor, edge_attr: torch.Tensor | None) -> torch.Tensor:
        """Invoke a single graph convolution with or without edge attributes."""
        if self.edge_mode == "attr" and edge_attr is not None:
            return convolution(node_features, edge_index, edge_attr)
        return convolution(node_features, edge_index)

    def forward(self, node_features: torch.Tensor, edge_index: torch.Tensor, batch: torch.Tensor, edge_attr: torch.Tensor | None = None) -> torch.Tensor:
        """Encode node features through residual pre-norm message-passing layers."""
        node_features = self.input_proj(node_features)

        for convolution, norm, drop_path in zip(self.convolutions, self.norms, self.drop_paths):
            normalized    = norm(node_features)
            updated       = self._apply_convolution(convolution, normalized, edge_index, edge_attr)
            node_features = node_features + drop_path(self.dropout(self.activation(updated)), batch)

        return node_features


class FiLMConditioner(nn.Module):
    """Feature-wise linear modulation network initialized near the identity transform."""

    def __init__(self, condition_dim: int, feature_dim: int, hidden_dim: int) -> None:
        """Initialize the two-layer FiLM generator network.

        Args:
            condition_dim : Width of the conditioning coordinate vector.
            feature_dim   : Width of the modulated feature vector.
            hidden_dim    : Hidden layer width of the FiLM generator.
        """
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(condition_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, feature_dim * 2),
        )
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize hidden layers with small Xavier gain and output layer to identity modulation."""
        for module in self.net.modules():
            if isinstance(module, nn.Linear):
                nn.init.xavier_uniform_(module.weight, gain=ArchitectureSettings.film_gain)
                nn.init.zeros_(module.bias)

        last_linear = self.net[-1]
        nn.init.zeros_(last_linear.weight)
        nn.init.zeros_(last_linear.bias)
        with torch.no_grad():
            last_linear.bias[: last_linear.out_features // 2] = 1.0

    def forward(self, condition: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """Apply affine scale and shift predicted from condition to features."""
        gamma, beta = self.net(condition).chunk(2, dim=-1)
        return gamma * features + beta


class CoordinateHead(nn.Module):
    """Scalar regression MLP predicting one spatial coordinate."""

    def __init__(self, input_dim: int, hidden_dims: Sequence[int], dropout: float) -> None:
        """Build the LayerNorm-GELU MLP terminating in a single scalar output.

        Args:
            input_dim   : Width of the input representation.
            hidden_dims : Sequence of hidden layer widths.
            dropout     : Dropout probability applied after each hidden activation.
        """
        super().__init__()
        dimensions = [input_dim] + list(hidden_dims) + [1]
        layers     = []
        for index in range(len(dimensions) - 2):
            layers += [nn.Linear(dimensions[index], dimensions[index + 1]), nn.LayerNorm(dimensions[index + 1]), nn.GELU(), nn.Dropout(dropout)]
        layers.append(nn.Linear(dimensions[-2], dimensions[-1]))
        self.net = nn.Sequential(*layers)
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Initialize hidden layers with Kaiming uniform and output layer with small Xavier gain."""
        ModuleFactory.initialize(self.net)

        last_linear = self.net[-1]
        nn.init.xavier_uniform_(last_linear.weight, gain=ArchitectureSettings.output_gain)
        nn.init.zeros_(last_linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Predict a single coordinate tensor of shape (batch_size, 1)."""
        return self.net(x)


class HierarchicalRegressionHead(nn.Module):
    """Autoregressive 3D coordinate head using FiLM conditioning from x to y to z."""

    def __init__(self, input_dim: int, config: BaseGNNConfig) -> None:
        """Build the shared feature projection, FiLM conditioners, and per-axis heads.

        Args:
            input_dim : Width of the pooled graph embedding entering the head.
            config    : Architecture configuration specifying head widths and dropout.

        Raises:
            ValueError : If config.output_dim is not equal to three coordinates.
        """
        super().__init__()
        if config.output_dim != ArchitectureSettings.coordinate_count:
            raise ValueError(f"head_type='hierarchical' predicts exactly {ArchitectureSettings.coordinate_count} coordinates but output_dim={config.output_dim}; use head_type='mlp' for any other width.")

        feature_dim              = config.hierarchical_feature_dim
        hidden_dims              = config.regression_hidden_dims
        dropout                  = config.regression_dropout
        coordinate_embedding_dim = config.coord_embed_dim

        self.feature_proj = nn.Sequential(nn.Linear(input_dim, feature_dim), nn.LayerNorm(feature_dim), nn.GELU(), nn.Dropout(dropout))
        ModuleFactory.initialize(self.feature_proj)

        self.x_head = CoordinateHead(feature_dim, hidden_dims, dropout)
        self.film_y = FiLMConditioner(1, feature_dim, coordinate_embedding_dim)
        self.y_head = CoordinateHead(feature_dim, hidden_dims, dropout)
        self.film_z = FiLMConditioner(2, feature_dim, coordinate_embedding_dim)
        self.z_head = CoordinateHead(feature_dim, hidden_dims, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict (x, y, z) sequentially with FiLM modulation from earlier coordinates."""
        projected_features = self.feature_proj(features)

        prediction_x = self.x_head(projected_features)

        features_for_y = self.film_y(prediction_x, projected_features)
        prediction_y   = self.y_head(features_for_y)

        condition_for_z = torch.cat([prediction_x, prediction_y], dim=-1)
        features_for_z  = self.film_z(condition_for_z, projected_features)
        prediction_z    = self.z_head(features_for_z)

        return torch.cat([prediction_x, prediction_y, prediction_z], dim=-1)


class MLPRegressionHead(nn.Module):
    """Joint multi-layer perceptron head predicting all output coordinates simultaneously."""

    def __init__(self, input_dim: int, config: BaseGNNConfig) -> None:
        """Initialize the LayerNorm-GELU MLP from input_dim to config.output_dim."""
        super().__init__()
        dimensions = [input_dim] + list(config.regression_hidden_dims)
        layers     = []
        for index in range(len(dimensions) - 1):
            layers += [nn.Linear(dimensions[index], dimensions[index + 1]), nn.LayerNorm(dimensions[index + 1]), nn.GELU(), nn.Dropout(config.regression_dropout)]
        layers.append(nn.Linear(dimensions[-1], config.output_dim))
        self.net = nn.Sequential(*layers)
        ModuleFactory.initialize(self.net)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Map pooled graph embeddings to coordinate predictions."""
        return self.net(features)


class CascadeRegressionHead(nn.Module):
    """Autoregressive 3D coordinate head feeding predicted coordinates via concatenation."""

    def __init__(self, input_dim: int, config: BaseGNNConfig) -> None:
        """Build the shared projection and cascaded per-axis heads.

        Args:
            input_dim : Width of the pooled graph embedding entering the head.
            config    : Architecture configuration specifying head widths and dropout.

        Raises:
            ValueError : If config.output_dim is not equal to three coordinates.
        """
        super().__init__()
        if config.output_dim != ArchitectureSettings.coordinate_count:
            raise ValueError(f"head_type='cascade' predicts exactly {ArchitectureSettings.coordinate_count} coordinates but output_dim={config.output_dim}; use head_type='mlp' for any other width.")

        feature_dim = config.hierarchical_feature_dim
        hidden_dims = config.regression_hidden_dims
        dropout     = config.regression_dropout

        self.feature_proj = nn.Sequential(nn.Linear(input_dim, feature_dim), nn.LayerNorm(feature_dim), nn.GELU(), nn.Dropout(dropout))
        ModuleFactory.initialize(self.feature_proj)

        self.x_head = CoordinateHead(feature_dim,     hidden_dims, dropout)
        self.y_head = CoordinateHead(feature_dim + 1, hidden_dims, dropout)
        self.z_head = CoordinateHead(feature_dim + 2, hidden_dims, dropout)

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        """Predict (x, y, z) by concatenating earlier predicted coordinates into later heads."""
        projected_features = self.feature_proj(features)

        prediction_x = self.x_head(projected_features)
        prediction_y = self.y_head(torch.cat([projected_features, prediction_x], dim=-1))
        prediction_z = self.z_head(torch.cat([projected_features, prediction_x, prediction_y], dim=-1))

        return torch.cat([prediction_x, prediction_y, prediction_z], dim=-1)


class GraphScalarEncoder(nn.Module):
    """Residual projection of graph-level scalar features concatenated with raw inputs."""

    def __init__(self, input_dim: int, output_dim: int) -> None:
        """Initialize the linear-GELU projection and record total concatenated width."""
        super().__init__()
        self.net     = nn.Sequential(nn.Linear(input_dim, output_dim), nn.GELU())
        self.out_dim = output_dim + input_dim
        ModuleFactory.initialize(self.net)

    def forward(self, graph_attributes: torch.Tensor) -> torch.Tensor:
        """Concatenate projected graph scalars with the original graph_attributes."""
        return torch.cat([self.net(graph_attributes), graph_attributes], dim=-1)


class LeakyClamp(nn.Module):
    """Differentiable leaky coordinate clamp keeping non-persistent envelope buffers."""

    def __init__(self, config: BaseGNNConfig) -> None:
        """Validate envelope bounds and register non-persistent lower and upper buffers.

        Args:
            config : Architecture configuration holding clamp_lower, clamp_upper, and clamp_leak.

        Raises:
            ValueError : If bound counts do not match output_dim or any upper bound is not strictly greater than lower.
        """
        super().__init__()
        lower = torch.tensor(config.clamp_lower, dtype=torch.float32).flatten()
        upper = torch.tensor(config.clamp_upper, dtype=torch.float32).flatten()

        if lower.numel() != config.output_dim or upper.numel() != config.output_dim:
            raise ValueError(f"output_clamp needs one bound per output coordinate: got clamp_lower={tuple(config.clamp_lower)} and clamp_upper={tuple(config.clamp_upper)} for output_dim={config.output_dim}. Build the model through DatasetPipeline.inject_model_overrides so the detector envelope is mapped into the normalized target frame, or set output_clamp=false.")

        if not bool((upper > lower).all()):
            raise ValueError(f"output_clamp requires clamp_upper > clamp_lower on every axis: got lower={lower.tolist()} upper={upper.tolist()}.")

        self.leak = float(config.clamp_leak)
        self.register_buffer("lower", lower, persistent=False)
        self.register_buffer("upper", upper, persistent=False)

    def forward(self, predictions: torch.Tensor) -> torch.Tensor:
        """Softly clamp predictions to [lower, upper] with linear slope self.leak outside."""
        bounded = torch.maximum(torch.minimum(predictions, self.upper), self.lower)
        return bounded + self.leak * (predictions - bounded)


class GraphRegressor(nn.Module):
    """End-to-end graph neural network composing encoder, readout, scalar branch, head, and clamp."""

    def __init__(self, config: BaseGNNConfig, encoder: nn.Module) -> None:
        """Assemble pooling, normalization, optional graph-scalar branch, head, and clamp.

        Args:
            config  : Architecture configuration specifying readout, head, and clamp options.
            encoder : Node-level graph encoder exposing an out_dim attribute.
        """
        super().__init__()
        self.config          = config
        self.encoder         = encoder
        self.pool            = ModuleFactory.pooling(config, encoder.out_dim)
        self.norm            = nn.LayerNorm(self.pool.out_dim)
        self.graph_scalars   = GraphScalarEncoder(config.graph_dim, config.graph_embed_dim) if config.graph_dim > 0 else None
        self.regression_head = ModuleFactory.head(config, self._readout_dim())
        self.output_clamp    = LeakyClamp(config) if config.output_clamp else None

    def _readout_dim(self) -> int:
        """Compute the feature width entering the regression head."""
        if self.graph_scalars is None:
            return self.pool.out_dim
        return self.pool.out_dim + self.graph_scalars.out_dim

    def _prepare_edge_attributes(self, data: Data | Batch, reference: torch.Tensor) -> torch.Tensor | None:
        """Reshape 1D edge attributes to column vectors and cast them to reference.dtype."""
        edge_attr = data.edge_attr
        if edge_attr is None:
            return None
        if edge_attr.dim() == 1:
            edge_attr = edge_attr.view(-1, 1)
        return edge_attr.to(dtype=reference.dtype)

    def _graph_attributes(self, data: Data | Batch) -> torch.Tensor:
        """Extract graph-level scalar features from a PyG batch.

        Args:
            data : PyG Data or Batch object.

        Returns:
            Graph-level scalar tensor of shape (num_graphs, graph_dim).

        Raises:
            ValueError : If the batch does not carry a graph_attr field.
        """
        if "graph_attr" not in data:
            raise ValueError(f"Model expects {self.config.graph_dim} graph-level scalars but the batch carries no graph_attr. Rebuild the dataset with graph.graph_scalar_features=true, or build the model with graph_dim=0.")
        return data.graph_attr

    def forward(self, data: Data | Batch, return_features: bool = False) -> torch.Tensor | tuple[torch.Tensor, dict[str, torch.Tensor]]:
        """Run node encoding, graph readout, scalar fusion, regression head, and optional clamping.

        Args:
            data            : PyG Data or Batch carrying x, edge_index, batch, and optional edge_attr/graph_attr.
            return_features : Whether to return intermediate embeddings alongside predictions.

        Returns:
            Predicted coordinates tensor, or (predictions, feature_dict) when return_features is True.
        """
        node_features = data.x
        edge_index    = data.edge_index
        batch         = data.batch
        edge_attr     = self._prepare_edge_attributes(data, node_features)

        node_embeddings = self.encoder(node_features, edge_index, batch, edge_attr=edge_attr)
        graph_embedding = self.pool(node_embeddings, edge_index, batch, edge_attr=edge_attr)
        graph_embedding = self.norm(graph_embedding)

        if self.graph_scalars is not None:
            graph_embedding = torch.cat([graph_embedding, self.graph_scalars(self._graph_attributes(data))], dim=-1)

        predictions = self.regression_head(graph_embedding)
        if self.output_clamp is not None:
            predictions = self.output_clamp(predictions)

        if return_features:
            return predictions, {"graph_embedding": graph_embedding, "predictions": predictions}
        return predictions
