"""Stacked graph-tensor staging and split metric evaluation for attribution methods."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses     import dataclass

import numpy as np
import torch
from torch.utils.data       import Dataset
from torch_geometric.data   import Data
from torch_geometric.loader import DataLoader as GraphDataLoader

from pipelines.inference.scoring import InferenceMetrics, Predictor
from tools.monitoring.logger     import Logger, NullLogger


@dataclass(frozen=True)
class EvaluationSettings:
    """Private defaults for perturbed-split metric evaluation."""

    perturbation_stage : str = "perturbation"


class EvaluationGraphTensors:
    """Materialize an evaluation split into stacked node and edge matrices for perturbation."""

    def __init__(self, dataset: Sequence[Data] | Dataset[Data], batch_size: int, max_events: int, logger: Logger | NullLogger) -> None:
        """Store evaluation dataset parameters and initialize stacked tensor slots.

        Args:
            dataset    : Graph dataset or sequence of PyG ``Data`` objects to stage.
            batch_size : Batch size used when rebuilding evaluation data loaders.
            max_events : Maximum number of evenly spaced graphs to materialize, or 0 for all.
            logger     : Logger receiving stacked tensor dimension summaries.
        """
        self.dataset    = dataset
        self.batch_size = batch_size
        self.max_events = max_events
        self.logger     = logger

        self.graphs      : list[Data] | None             = None
        self.node_matrix : torch.Tensor | None           = None
        self.edge_matrix : torch.Tensor | None           = None
        self.node_slices : list[tuple[int, int]] | None  = None
        self.edge_slices : list[tuple[int, int]] | None  = None

    def _materialize(self) -> None:
        """Select and materialize the evaluation subset of graphs in memory."""
        self.graphs = self.evenly_spaced(self.dataset, self.max_events)

    @staticmethod
    def evenly_spaced(source: Sequence[Data] | Dataset[Data], limit: int) -> list[Data]:
        """Return up to ``limit`` evenly spaced graphs drawn from ``source``."""
        count   = min(len(source), limit) if limit > 0 else len(source)
        indices = np.linspace(0, len(source) - 1, count).astype(np.int64)
        return [source[int(index)] for index in indices]

    def _stack(self) -> None:
        """Concatenate node and edge feature matrices across materialized graphs."""
        node_segments : list[torch.Tensor]    = []
        edge_segments : list[torch.Tensor]    = []
        node_slices   : list[tuple[int, int]] = []
        edge_slices   : list[tuple[int, int]] = []
        node_cursor                           = 0
        edge_cursor                           = 0

        for graph in self.graphs:
            node_count = int(graph.x.shape[0])
            edge_count = int(graph.edge_attr.shape[0])

            node_slices.append((node_cursor, node_cursor + node_count))
            edge_slices.append((edge_cursor, edge_cursor + edge_count))

            node_segments.append(graph.x)
            edge_segments.append(graph.edge_attr)

            node_cursor += node_count
            edge_cursor += edge_count

        self.node_matrix = torch.cat(node_segments, dim=0).clone()
        self.edge_matrix = torch.cat(edge_segments, dim=0).clone()
        self.node_slices = node_slices
        self.edge_slices = edge_slices

    def node_feature_count(self) -> int:
        """Return the number of node feature channels."""
        return int(self.node_matrix.shape[1])

    def edge_feature_count(self) -> int:
        """Return the number of edge feature channels."""
        return int(self.edge_matrix.shape[1])

    def node_row_count(self) -> int:
        """Return the total number of stacked node rows across all graphs."""
        return int(self.node_matrix.shape[0])

    def edge_row_count(self) -> int:
        """Return the total number of stacked edge rows across all graphs."""
        return int(self.edge_matrix.shape[0])

    def graph_feature_count(self) -> int:
        """Return the number of graph-level scalar feature channels, or 0 if absent."""
        if not self.graphs or "graph_attr" not in self.graphs[0]:
            return 0
        return int(self.graphs[0].graph_attr.shape[1])

    def loader(self, node_matrix: torch.Tensor | None = None, edge_matrix: torch.Tensor | None = None) -> GraphDataLoader:
        """Build a deterministic data loader substituting optional perturbed feature matrices.

        Args:
            node_matrix : Optional replacement stacked node feature matrix.
            edge_matrix : Optional replacement stacked edge feature matrix.

        Returns:
            Non-shuffling ``GraphDataLoader`` over the rebuilt graphs.
        """
        node_source = self.node_matrix if node_matrix is None else node_matrix
        edge_source = self.edge_matrix if edge_matrix is None else edge_matrix

        rebuilt : list[Data] = []
        for graph, (node_start, node_end), (edge_start, edge_end) in zip(self.graphs, self.node_slices, self.edge_slices):
            rebuilt.append(self.rebuild(graph, node_source[node_start:node_end], edge_source[edge_start:edge_end]))

        return GraphDataLoader(rebuilt, batch_size=self.batch_size, shuffle=False)

    def rebuild(self, graph: Data, node_features: torch.Tensor, edge_features: torch.Tensor) -> Data:
        """Construct a graph copy with substituted node and edge feature tensors."""
        attributes : dict[str, torch.Tensor] = {
            "x"          : node_features,
            "edge_index" : graph.edge_index,
            "edge_attr"  : edge_features,
            "y"          : graph.y,
            "scored"     : graph.scored,
        }
        if "graph_attr" in graph:
            attributes["graph_attr"] = graph.graph_attr
        return Data(**attributes)

    def prepare(self) -> EvaluationGraphTensors:
        """Materialize graphs, stack feature matrices, and log staged dimensions.

        Returns:
            This prepared ``EvaluationGraphTensors`` instance.
        """
        self._materialize()
        self._stack()

        self.logger.subsection(f"Stacked {len(self.graphs)} graphs: {self.node_row_count()} node rows x {self.node_feature_count()} features | {self.edge_row_count()} edge rows x {self.edge_feature_count()} features")
        return self


class SplitMetricEvaluator:
    """Evaluate a data loader with a prepared predictor and extract requested scalar metrics."""

    def __init__(self, predictor: Predictor, metric_keys: Iterable[str]) -> None:
        """Bind the predictor and metric keys to report on each evaluation pass.

        Args:
            predictor   : Prepared predictor producing physical vertex predictions.
            metric_keys : Metric names extracted from ``InferenceMetrics.compute``.
        """
        self.predictor   = predictor
        self.metric_keys = tuple(metric_keys)
        self.metrics     = InferenceMetrics(NullLogger())

    def evaluate(self, loader: GraphDataLoader) -> dict[str, float]:
        """Run inference on ``loader`` and return the requested scalar metrics."""
        predictions, targets, scored = self.predictor.predict(loader)
        results                      = self.metrics.compute(predictions, targets, scored, stage=EvaluationSettings.perturbation_stage)
        return {key: float(results[key]) for key in self.metric_keys}
