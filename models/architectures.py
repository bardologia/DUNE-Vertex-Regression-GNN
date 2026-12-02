"""Concrete GNN regressor architectures and name-based ModelFactory."""

from __future__ import annotations

from dataclasses import fields

import torch
import torch.nn as nn
from torch_geometric.nn import EdgeConv, GATv2Conv, GCNConv, GeneralConv, GINEConv, PNAConv, ResGatedGraphConv, SAGEConv, TransformerConv

from configuration.architectures import (
    BaseGNNConfig,
    EdgeConvConfig,
    GATv2Config,
    GCNConfig,
    GeneralConvConfig,
    GINEConfig,
    GPSConfig,
    GPSLiteConfig,
    GraphSAGEConfig,
    ModelConfigRegistry,
    PNAConfig,
    ResGatedConfig,
    TransformerConvConfig,
)
from models.blocks               import GPSEncoder, GraphRegressor, MessagePassingEncoder, ModuleFactory


class GPS(GraphRegressor):
    """Graph regressor backed by the local-and-global GPS encoder."""

    def __init__(self, config: GPSConfig | GPSLiteConfig) -> None:
        """Initialize the GPS regressor from its architecture configuration."""
        super().__init__(config, GPSEncoder(config))


class GPSLite(GPS):
    """Compact GPS regressor variant configured with a narrower trunk and MLP head."""


class GATv2(GraphRegressor):
    """Graph regressor using GATv2 edge-aware dynamic attention convolutions."""

    def __init__(self, config: GATv2Config) -> None:
        """Initialize the GATv2 regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="attr"))

    @staticmethod
    def convolution(config: GATv2Config) -> nn.Module:
        """Build one GATv2Conv layer configured from config."""
        return GATv2Conv(config.hidden_dim, config.hidden_dim, heads=config.heads, concat=False, dropout=config.attention_dropout, edge_dim=config.edge_dim, add_self_loops=True)


class GraphTransformer(GraphRegressor):
    """Graph regressor using edge-aware TransformerConv layers."""

    def __init__(self, config: TransformerConvConfig) -> None:
        """Initialize the GraphTransformer regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="attr"))

    @staticmethod
    def convolution(config: TransformerConvConfig) -> nn.Module:
        """Build one TransformerConv layer configured from config."""
        return TransformerConv(config.hidden_dim, config.hidden_dim, heads=config.heads, concat=False, beta=config.beta, dropout=config.attention_dropout, edge_dim=config.edge_dim)


class GCN(GraphRegressor):
    """Graph regressor using spectral GCNConv message-passing layers."""

    def __init__(self, config: GCNConfig) -> None:
        """Initialize the GCN regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="none"))

    @staticmethod
    def convolution(config: GCNConfig) -> nn.Module:
        """Build one GCNConv layer configured from config."""
        return GCNConv(config.hidden_dim, config.hidden_dim, improved=config.improved, add_self_loops=config.add_self_loops)


class GraphSAGE(GraphRegressor):
    """Graph regressor using GraphSAGE neighborhood aggregation layers."""

    def __init__(self, config: GraphSAGEConfig) -> None:
        """Initialize the GraphSAGE regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="none"))

    @staticmethod
    def convolution(config: GraphSAGEConfig) -> nn.Module:
        """Build one SAGEConv layer configured from config."""
        return SAGEConv(config.hidden_dim, config.hidden_dim, aggr=config.aggregator)


class GINE(GraphRegressor):
    """Graph regressor using edge-aware Graph Isomorphism Network (GINE) layers."""

    def __init__(self, config: GINEConfig) -> None:
        """Initialize the GINE regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="attr"))

    @staticmethod
    def convolution(config: GINEConfig) -> nn.Module:
        """Build one GINEConv layer with a two-layer node MLP."""
        multilayer_perceptron = nn.Sequential(
            nn.Linear(config.hidden_dim, config.hidden_dim),
            ModuleFactory.activation(config.activation),
            nn.Linear(config.hidden_dim, config.hidden_dim),
        )
        return GINEConv(multilayer_perceptron, train_eps=config.train_eps, edge_dim=config.edge_dim)


class GeneralGNN(GraphRegressor):
    """Graph regressor using configurable GeneralConv layers."""

    def __init__(self, config: GeneralConvConfig) -> None:
        """Initialize the GeneralGNN regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="attr"))

    @staticmethod
    def convolution(config: GeneralConvConfig) -> nn.Module:
        """Build one GeneralConv layer configured from config."""
        return GeneralConv(config.hidden_dim, config.hidden_dim, in_edge_channels=config.edge_dim, heads=config.heads, attention=config.attention)


class ResGatedGNN(GraphRegressor):
    """Graph regressor using residual gated graph convolution layers."""

    def __init__(self, config: ResGatedConfig) -> None:
        """Initialize the ResGatedGNN regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="none"))

    @staticmethod
    def convolution(config: ResGatedConfig) -> nn.Module:
        """Build one ResGatedGraphConv layer configured from config."""
        return ResGatedGraphConv(config.hidden_dim, config.hidden_dim)


class PNA(GraphRegressor):
    """Graph regressor using Principal Neighbourhood Aggregation (PNAConv) layers."""

    def __init__(self, config: PNAConfig) -> None:
        """Initialize the PNA regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="attr"))

    @staticmethod
    def convolution(config: PNAConfig) -> nn.Module:
        """Build one PNAConv layer using the training degree histogram in config."""
        return PNAConv(
            config.hidden_dim,
            config.hidden_dim,
            aggregators = list(config.aggregators),
            scalers     = list(config.scalers),
            deg         = torch.tensor(config.degree_histogram, dtype=torch.long),
            edge_dim    = config.edge_dim,
            towers      = config.towers,
            pre_layers  = config.pre_layers,
            post_layers = config.post_layers,
        )


class DynamicEdgeConv(GraphRegressor):
    """Graph regressor using pairwise EdgeConv layers."""

    def __init__(self, config: EdgeConvConfig) -> None:
        """Initialize the DynamicEdgeConv regressor from its architecture configuration."""
        super().__init__(config, MessagePassingEncoder(config, self.convolution, edge_mode="none"))

    @staticmethod
    def convolution(config: EdgeConvConfig) -> nn.Module:
        """Build one EdgeConv layer with a two-layer pairwise edge MLP."""
        multilayer_perceptron = nn.Sequential(
            nn.Linear(2 * config.hidden_dim, config.edge_mlp_hidden),
            ModuleFactory.activation(config.activation),
            nn.Linear(config.edge_mlp_hidden, config.hidden_dim),
        )
        return EdgeConv(multilayer_perceptron, aggr=config.aggregator)


class ModelFactory:
    """Factory resolving architecture names to GraphRegressor instances and configs."""

    @staticmethod
    def by_name() -> dict[str, type[GraphRegressor]]:
        """Return a mapping from canonical model name to GraphRegressor subclass."""
        return {
            "edgeconv"      : DynamicEdgeConv,
            "gine"          : GINE,
            "gatv2_cascade" : GATv2,
            "gine_cascade"  : GINE,
            "gatv2"         : GATv2,
            "graphsage"     : GraphSAGE,
            "pna"           : PNA,
            "res_gated"     : ResGatedGNN,
            "gps_cascade"   : GPS,
            "general_conv"  : GeneralGNN,
            "gps"           : GPS,
            "gps_lite"      : GPSLite,
            "gcn"           : GCN,
            "transformer"   : GraphTransformer,
        }

    @classmethod
    def create(cls, name: str, config: BaseGNNConfig | None = None, **overrides: object) -> tuple[GraphRegressor, BaseGNNConfig]:
        """Instantiate a named GNN regressor and its resolved architecture configuration.

        Args:
            name      : Model key (case-insensitive; hyphens and spaces map to underscores).
            config    : Optional pre-built configuration instance to modify in place.
            overrides : Keyword overrides validated against the configuration dataclass fields.

        Returns:
            Tuple of (instantiated GraphRegressor, resolved BaseGNNConfig).

        Raises:
            ValueError : If name is unknown or any override key is not a valid config field.
        """
        key = name.lower().replace("-", "_").replace(" ", "_")
        if key not in cls.by_name():
            raise ValueError(f"Unknown model '{name}'. Available: {list(cls.by_name())}")

        if config is None:
            config = ModelConfigRegistry.by_name()[key](**overrides)
        elif overrides:
            valid_field_names = {field_definition.name for field_definition in fields(config)}
            unknown_keys      = [key_name for key_name in overrides if key_name not in valid_field_names]
            if unknown_keys:
                raise ValueError(f"Unknown override key(s) {unknown_keys} for {type(config).__name__}")
            for field_name, value in overrides.items():
                setattr(config, field_name, value)

        return cls.by_name()[key](config), config
