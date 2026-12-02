"""Perturbation, gradient, expected-gradients, and Kernel SHAP feature-importance estimators."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from dataclasses     import dataclass

import numpy as np
import shap
import torch
from rich.progress          import Progress, TaskID
from torch                  import nn
from torch_geometric.data   import Data
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.data.general           import CoordinateAxes
from configuration.explainability.general import KernelShapSettings, PermutationSeeding
from configuration.shared                 import MeasurementUnits
from pipelines.explainability.evaluation  import EvaluationGraphTensors, SplitMetricEvaluator
from tools.monitoring.logger              import Logger, NullLogger


@dataclass(frozen=True)
class ImportanceLabels:
    """Private domain names and progress labels shared across attribution estimators."""

    node               : str = "node"
    edge               : str = "edge"
    permutation        : str = "Permutation Importance"
    occlusion          : str = "Occlusion Importance"
    gradient_section   : str = "[Gradient Saliency]"
    gradient_task      : str = "Gradient saliency"
    expected_section   : str = "[Expected Gradients]"
    expected_task      : str = "Expected gradients"
    kernel_shap_title  : str = "Kernel SHAP"


class PerturbationImportance:
    """Base class for perturbation-based feature and group importance estimation."""

    def __init__(self, engine: EvaluationGraphTensors, evaluator: SplitMetricEvaluator, baseline: Mapping[str, float | int], metric_keys: Iterable[str], primary_metric: str, seed: int, logger: Logger | NullLogger) -> None:
        """Store staged tensors, metric evaluator, baseline scores, and seeding state.

        Args:
            engine         : Prepared stacked node and edge graph tensors.
            evaluator      : Metric evaluator scoring perturbed data loaders.
            baseline       : Unperturbed baseline metric mapping on the same split.
            metric_keys    : Metric names tracked for each perturbation.
            primary_metric : Primary metric name used for spread and percent-increase summaries.
            seed           : Base random seed for stochastic perturbations.
            logger         : Logger tracking progress and section headers.
        """
        self.engine         = engine
        self.evaluator      = evaluator
        self.baseline       = baseline
        self.metric_keys    = tuple(metric_keys)
        self.primary_metric = primary_metric
        self.seed           = seed
        self.logger         = logger

    def label(self) -> str:
        """Return the human-readable title of this perturbation method."""
        raise NotImplementedError

    def _total_steps(self, node_columns: Sequence[tuple[int, str, str]], node_groups: Mapping[str, Sequence[int]], edge_columns: Sequence[tuple[int, str, str]], edge_groups: Mapping[str, Sequence[int]]) -> int:
        """Compute total evaluation passes across all node and edge items and repeats."""
        node_items = len(node_columns) + len(node_groups)
        edge_items = len(edge_columns) + len(edge_groups)
        return (node_items + edge_items) * self._repeats()

    def _feature_items(self, columns_layout: Sequence[tuple[int, str, str]]) -> list[tuple[str, str, list[int]]]:
        """Convert per-column layout tuples into single-column perturbation specs."""
        return [(name, group, [index]) for index, name, group in columns_layout]

    def _group_items(self, groups: Mapping[str, Sequence[int]]) -> list[tuple[str, str, Sequence[int]]]:
        """Convert feature-group index mappings into grouped perturbation specs."""
        return [(group, group, indices) for group, indices in groups.items()]

    def _collection(self, domain: str, items: Sequence[tuple[str, str, Sequence[int]]], progress: Progress, task_id: TaskID) -> list[dict[str, object]]:
        """Evaluate every item in a domain collection and attach metadata labels."""
        records : list[dict[str, object]] = []
        for label, group, columns in items:
            outcome = self._evaluate_item(domain, columns, progress, task_id)
            records.append({"label": label, "group": group, "columns": list(columns), **outcome})
        return records

    def _evaluate_item(self, domain: str, columns: Sequence[int], progress: Progress, task_id: TaskID) -> dict[str, object]:
        """Run all repeats for one column subset and aggregate baseline metric deltas."""
        samples : list[dict[str, float]] = []
        for repeat_index in range(self._repeats()):
            matrix  = self._perturb(domain, columns, repeat_index)
            metrics = self.evaluator.evaluate(self._loader(domain, matrix))
            samples.append({key: metrics[key] - self.baseline[key] for key in self.metric_keys})
            progress.advance(task_id)

        deltas, primary_std, pct_increase = self._aggregate(samples)
        return {"deltas": deltas, "primary_std": primary_std, "pct_increase": pct_increase}

    def _perturb(self, domain: str, columns: Sequence[int], repeat_index: int) -> torch.Tensor:
        """Return a perturbed copy of the requested domain feature matrix."""
        raise NotImplementedError

    def _base_matrix(self, domain: str) -> torch.Tensor:
        """Return the unperturbed stacked feature matrix for ``domain``."""
        return self.engine.node_matrix if domain == ImportanceLabels.node else self.engine.edge_matrix

    def _row_count(self, domain: str) -> int:
        """Return the total stacked row count for ``domain``."""
        return self.engine.node_row_count() if domain == ImportanceLabels.node else self.engine.edge_row_count()

    def _loader(self, domain: str, matrix: torch.Tensor) -> GraphDataLoader:
        """Build an evaluation data loader replacing only the specified domain matrix."""
        if domain == ImportanceLabels.node:
            return self.engine.loader(node_matrix=matrix)
        return self.engine.loader(edge_matrix=matrix)

    def _aggregate(self, samples: Sequence[Mapping[str, float]]) -> tuple[dict[str, float], float, float]:
        """Average metric deltas across repeats and compute primary-metric dispersion."""
        deltas = {key: float(np.mean([sample[key] for sample in samples])) for key in self.metric_keys}

        primary_values = np.array([sample[self.primary_metric] for sample in samples], dtype=np.float64)
        primary_std    = float(primary_values.std(ddof=0))

        baseline_primary = float(self.baseline[self.primary_metric])
        pct_increase     = float(MeasurementUnits.percent * deltas[self.primary_metric] / baseline_primary) if baseline_primary != 0.0 else float("nan")
        return deltas, primary_std, pct_increase

    def _repeats(self) -> int:
        """Return the number of perturbation repeats executed per item."""
        raise NotImplementedError

    def run(self, node_columns: Sequence[tuple[int, str, str]], node_groups: Mapping[str, Sequence[int]], edge_columns: Sequence[tuple[int, str, str]], edge_groups: Mapping[str, Sequence[int]]) -> dict[str, list[dict[str, object]]]:
        """Score all individual and grouped node and edge feature perturbations.

        Args:
            node_columns : Node feature descriptors ``(index, name, group)``.
            node_groups  : Multi-column node group index mapping.
            edge_columns : Edge feature descriptors ``(index, name, group)``.
            edge_groups  : Multi-column edge group index mapping.

        Returns:
            Dictionary containing scored record lists for node and edge features and groups.
        """
        self.logger.section(f"[{self.label()}]")
        results : dict[str, list[dict[str, object]]] = {}

        with self.logger.track() as progress:
            task_id = progress.add_task(self.label(), total=self._total_steps(node_columns, node_groups, edge_columns, edge_groups))

            results["node_features"] = self._collection(ImportanceLabels.node, self._feature_items(node_columns), progress, task_id)
            results["node_groups"]   = self._collection(ImportanceLabels.node, self._group_items(node_groups),    progress, task_id)
            results["edge_features"] = self._collection(ImportanceLabels.edge, self._feature_items(edge_columns), progress, task_id)
            results["edge_groups"]   = self._collection(ImportanceLabels.edge, self._group_items(edge_groups),    progress, task_id)

        return results


class PermutationImportance(PerturbationImportance):
    """Feature importance measured by shuffling selected columns across all rows."""

    def __init__(self, engine: EvaluationGraphTensors, evaluator: SplitMetricEvaluator, baseline: Mapping[str, float | int], metric_keys: Iterable[str], primary_metric: str, seed: int, repeats: int, logger: Logger | NullLogger) -> None:
        """Initialize permutation importance with the requested shuffle repeat count.

        Args:
            engine         : Prepared stacked node and edge graph tensors.
            evaluator      : Metric evaluator scoring permuted data loaders.
            baseline       : Unperturbed baseline metric mapping on the same split.
            metric_keys    : Metric names tracked for each permutation.
            primary_metric : Primary metric name used for dispersion summaries.
            seed           : Base random seed for deterministic column permutations.
            repeats        : Number of independent shuffles averaged per feature or group.
            logger         : Logger tracking progress and section headers.
        """
        super().__init__(engine, evaluator, baseline, metric_keys, primary_metric, seed, logger)
        self.repeats = repeats

    def label(self) -> str:
        """Return the display title for permutation importance."""
        return ImportanceLabels.permutation

    def _repeats(self) -> int:
        """Return the configured number of permutation repeats."""
        return self.repeats

    def _perturb(self, domain: str, columns: Sequence[int], repeat_index: int) -> torch.Tensor:
        """Return a cloned domain matrix with ``columns`` jointly permuted across rows."""
        identifier  = self.seed + dict(PermutationSeeding.domain_offsets)[domain] + columns[0] * PermutationSeeding.column_stride + repeat_index * PermutationSeeding.repeat_stride
        generator   = np.random.default_rng(identifier)
        permutation = torch.from_numpy(generator.permutation(self._row_count(domain)))

        matrix                  = self._base_matrix(domain).clone()
        column_index            = torch.tensor(columns, dtype=torch.long)
        matrix[:, column_index] = matrix[permutation][:, column_index]
        return matrix


class OcclusionImportance(PerturbationImportance):
    """Feature importance measured by replacing selected columns with their dataset mean."""

    def label(self) -> str:
        """Return the display title for occlusion importance."""
        return ImportanceLabels.occlusion

    def _repeats(self) -> int:
        """Return 1 since mean ablation is deterministic."""
        return 1

    def _perturb(self, domain: str, columns: Sequence[int], repeat_index: int) -> torch.Tensor:
        """Return a cloned domain matrix with ``columns`` replaced by their column means."""
        base                    = self._base_matrix(domain)
        matrix                  = base.clone()
        column_index            = torch.tensor(columns, dtype=torch.long)
        matrix[:, column_index] = base[:, column_index].mean(dim=0, keepdim=True)
        return matrix


class GradientSaliency:
    """Compute mean absolute input gradients and input-times-gradient scores."""

    def __init__(self, model: nn.Module, device: str | torch.device, engine: EvaluationGraphTensors, logger: Logger | NullLogger) -> None:
        """Bind the evaluated model, device, staged tensors, and logger.

        Args:
            model  : Trained GNN model evaluated in inference mode.
            device : Execution device for forward and backward passes.
            engine : Prepared stacked graph tensors for the evaluated split.
            logger : Logger tracking progress and warnings.
        """
        self.model  = model
        self.device = device
        self.engine = engine
        self.logger = logger

    def _zero_accumulators(self) -> dict[str, torch.Tensor]:
        """Allocate zeroed double-precision accumulators for node and edge channels."""
        node_features = self.engine.node_feature_count()
        edge_features = self.engine.edge_feature_count()
        return {
            "node_gradient" : torch.zeros(node_features, dtype=torch.float64),
            "node_product"  : torch.zeros(node_features, dtype=torch.float64),
            "edge_gradient" : torch.zeros(edge_features, dtype=torch.float64),
            "edge_product"  : torch.zeros(edge_features, dtype=torch.float64),
        }

    def _accumulate_batch(self, data: Data, accumulators: MutableMapping[str, torch.Tensor], counters: MutableMapping[str, int]) -> None:
        """Backpropagate masked squared error over scored coordinates and accumulate node and edge scores.

        Args:
            data         : Collated PyG graph batch moved to the evaluation device.
            accumulators : Mutable mapping holding running saliency and input-times-grad sums.
            counters     : Mutable mapping tracking accumulated node and edge row counts.
        """
        data = data.to(self.device)
        data.x.requires_grad_(True)
        data.edge_attr.requires_grad_(True)

        predictions = self.model(data)
        loss        = (((predictions - data.y) ** 2) * data.scored).sum()

        self.model.zero_grad(set_to_none=True)
        loss.backward()

        node_gradient                  = data.x.grad.detach().abs()
        node_product                   = (data.x.detach() * data.x.grad.detach()).abs()
        accumulators["node_gradient"] += node_gradient.sum(dim=0).double().cpu()
        accumulators["node_product"]  += node_product.sum(dim=0).double().cpu()
        counters["node"]              += int(data.x.shape[0])

        if data.edge_attr.grad is not None:
            edge_gradient                  = data.edge_attr.grad.detach().abs()
            edge_product                   = (data.edge_attr.detach() * data.edge_attr.grad.detach()).abs()
            accumulators["edge_gradient"] += edge_gradient.sum(dim=0).double().cpu()
            accumulators["edge_product"]  += edge_product.sum(dim=0).double().cpu()
            counters["edge"]              += int(data.edge_attr.shape[0])

    def _means(self, accumulators: Mapping[str, torch.Tensor], counters: Mapping[str, int]) -> dict[str, np.ndarray]:
        """Normalize accumulated gradient totals by row counts and warn on zero edge gradients."""
        node_divisor = max(counters["node"], 1)
        edge_divisor = max(counters["edge"], 1)

        if counters["edge"] == 0:
            self.logger.warning("Edge attributes never received a gradient: this architecture does not read edge_attr, so every edge-feature score is exactly zero and their ranks are tied.")

        return {
            "node_saliency"         : (accumulators["node_gradient"] / node_divisor).numpy(),
            "node_input_times_grad" : (accumulators["node_product"]  / node_divisor).numpy(),
            "edge_saliency"         : (accumulators["edge_gradient"] / edge_divisor).numpy(),
            "edge_input_times_grad" : (accumulators["edge_product"]  / edge_divisor).numpy(),
        }

    def run(self) -> dict[str, np.ndarray]:
        """Compute mean absolute gradient and gradient-times-input importance over the split.

        Returns:
            Dictionary mapping node and edge saliency keys to 1D NumPy arrays.
        """
        self.logger.section(ImportanceLabels.gradient_section)

        loader       = self.engine.loader()
        accumulators = self._zero_accumulators()
        counters     = {"node": 0, "edge": 0}

        self.model.eval()
        with self.logger.track() as progress:
            task_id = progress.add_task(ImportanceLabels.gradient_task, total=len(loader))
            for data in loader:
                self._accumulate_batch(data, accumulators, counters)
                progress.advance(task_id)

        return self._means(accumulators, counters)


class ExpectedGradients:
    """Estimate Shapley-consistent path attributions via Monte Carlo expected gradients."""

    def __init__(self, model: nn.Module, device: str | torch.device, engine: EvaluationGraphTensors, samples: int, events: int, seed: int, logger: Logger | NullLogger) -> None:
        """Configure expected-gradients sampling budget and attribution accumulators.

        Args:
            model   : Trained GNN model evaluated in inference mode.
            device  : Execution device for path gradient evaluation.
            engine  : Prepared stacked graph tensors for the evaluated split.
            samples : Number of Monte Carlo baseline-path samples per event.
            events  : Number of evenly spaced events to attribute.
            seed    : Base random seed for baseline and interpolation draws.
            logger  : Logger tracking progress and section headers.
        """
        self.model   = model
        self.device  = device
        self.engine  = engine
        self.samples = samples
        self.events  = events
        self.seed    = seed
        self.logger  = logger

        self.coordinate_count = len(CoordinateAxes.names)

        self.subset          : EvaluationGraphTensors | None = None
        self.node_signed     : torch.Tensor | None           = None
        self.edge_signed     : torch.Tensor | None           = None
        self.real_output     : torch.Tensor | None           = None
        self.baseline_output : torch.Tensor | None           = None

    def _select_subset(self) -> None:
        """Stage the attributed event subset and allocate signed attribution accumulators."""
        self.subset = EvaluationGraphTensors(self.engine.graphs, self.engine.batch_size, self.events, NullLogger()).prepare()

        self.node_signed     = torch.zeros(self.subset.node_row_count(), self.subset.node_feature_count(), self.coordinate_count, dtype=torch.float64)
        self.edge_signed     = torch.zeros(self.subset.edge_row_count(), self.subset.edge_feature_count(), self.coordinate_count, dtype=torch.float64)
        self.real_output     = torch.zeros(self.coordinate_count, dtype=torch.float64)
        self.baseline_output = torch.zeros(self.coordinate_count, dtype=torch.float64)

    def _sample_inputs(self, generator: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample random data-distribution baselines and linearly interpolated graph inputs.

        Args:
            generator : NumPy RNG used for baseline row sampling and interpolation factors.

        Returns:
            Tuple of interpolated node/edge tensors, baseline deltas, and sampled baselines.
        """
        node_baseline_index = torch.from_numpy(generator.integers(0, self.engine.node_row_count(), size=self.subset.node_row_count()))
        edge_baseline_index = torch.from_numpy(generator.integers(0, self.engine.edge_row_count(), size=self.subset.edge_row_count()))

        node_baseline = self.engine.node_matrix[node_baseline_index]
        edge_baseline = self.engine.edge_matrix[edge_baseline_index]

        alphas     = generator.uniform(0.0, 1.0, size=len(self.subset.graphs))
        node_alpha = self._alpha_vector(self.subset.node_slices, self.subset.node_row_count(), alphas)
        edge_alpha = self._alpha_vector(self.subset.edge_slices, self.subset.edge_row_count(), alphas)

        node_delta = self.subset.node_matrix - node_baseline
        edge_delta = self.subset.edge_matrix - edge_baseline

        node_interpolated = node_baseline + node_alpha * node_delta
        edge_interpolated = edge_baseline + edge_alpha * edge_delta
        return node_interpolated, edge_interpolated, node_delta, edge_delta, node_baseline, edge_baseline

    def _alpha_vector(self, slices: Sequence[tuple[int, int]], count: int, alphas: np.ndarray) -> torch.Tensor:
        """Broadcast per-graph interpolation coefficients onto stacked row slices."""
        vector = torch.empty(count, 1, dtype=torch.float32)
        for index, (start, end) in enumerate(slices):
            vector[start:end] = float(alphas[index])
        return vector

    def _accumulate_path(self, node_interpolated: torch.Tensor, edge_interpolated: torch.Tensor, node_delta: torch.Tensor, edge_delta: torch.Tensor) -> None:
        """Accumulate per-coordinate delta-times-gradient attributions for one path draw.

        Args:
            node_interpolated : Interpolated stacked node feature matrix.
            edge_interpolated : Interpolated stacked edge feature matrix.
            node_delta        : Difference between actual and baseline stacked node features.
            edge_delta        : Difference between actual and baseline stacked edge features.
        """
        loader      = self.subset.loader(node_interpolated, edge_interpolated)
        node_offset = 0
        edge_offset = 0

        for data in loader:
            data = data.to(self.device)
            data.x.requires_grad_(True)
            data.edge_attr.requires_grad_(True)

            predictions      = self.model(data)
            node_rows        = int(data.x.shape[0])
            edge_rows        = int(data.edge_attr.shape[0])
            node_delta_slice = node_delta[node_offset:node_offset + node_rows].to(self.device)
            edge_delta_slice = edge_delta[edge_offset:edge_offset + edge_rows].to(self.device)

            for coordinate in range(self.coordinate_count):
                data.x.grad         = None
                data.edge_attr.grad = None
                predictions[:, coordinate].sum().backward(retain_graph=coordinate < self.coordinate_count - 1)

                self.node_signed[node_offset:node_offset + node_rows, :, coordinate] += (node_delta_slice * data.x.grad).detach().double().cpu()
                if data.edge_attr.grad is not None:
                    self.edge_signed[edge_offset:edge_offset + edge_rows, :, coordinate] += (edge_delta_slice * data.edge_attr.grad).detach().double().cpu()

            node_offset += node_rows
            edge_offset += edge_rows

    def _coordinate_output(self, node_matrix: torch.Tensor, edge_matrix: torch.Tensor) -> torch.Tensor:
        """Sum normalized model predictions across the attributed subset per coordinate."""
        loader = self.subset.loader(node_matrix, edge_matrix)
        totals = torch.zeros(self.coordinate_count, dtype=torch.float64)

        with torch.no_grad():
            for data in loader:
                data         = data.to(self.device)
                predictions  = self.model(data)
                totals      += predictions.sum(dim=0).double().cpu()
        return totals

    def _means(self) -> dict[str, object]:
        """Summarize overall, per-axis, and completeness expected-gradient attributions."""
        node_phi = (self.node_signed / self.samples).numpy()
        edge_phi = (self.edge_signed / self.samples).numpy()

        return {
            "coordinates"   : CoordinateAxes.names,
            "node_overall"  : np.abs(node_phi).sum(axis=2).mean(axis=0),
            "edge_overall"  : np.abs(edge_phi).sum(axis=2).mean(axis=0),
            "node_per_axis" : np.abs(node_phi).mean(axis=0).T,
            "edge_per_axis" : np.abs(edge_phi).mean(axis=0).T,
            "completeness"  : self._completeness(),
            "events"        : len(self.subset.graphs),
            "samples"       : self.samples,
        }

    def _completeness(self) -> dict[str, float]:
        """Compute per-coordinate ratio of summed attributions to baseline output shift."""
        attributed = (self.node_signed.sum(dim=(0, 1)) + self.edge_signed.sum(dim=(0, 1))) / self.samples
        reference  = self.real_output - self.baseline_output

        ratios : dict[str, float] = {}
        for index, name in enumerate(CoordinateAxes.names):
            ratios[name] = float(attributed[index] / reference[index]) if reference[index] != 0.0 else float("nan")
        return ratios

    def run(self) -> dict[str, object]:
        """Estimate expected-gradients attributions across Monte Carlo interpolation paths.

        Returns:
            Dictionary of node and edge overall scores, per-axis scores, and completeness ratios.
        """
        self.logger.section(ImportanceLabels.expected_section)
        self._select_subset()

        self.model.eval()
        self.real_output = self._coordinate_output(self.subset.node_matrix, self.subset.edge_matrix)

        with self.logger.track() as progress:
            task_id = progress.add_task(ImportanceLabels.expected_task, total=self.samples)
            for sample_index in range(self.samples):
                node_interpolated, edge_interpolated, node_delta, edge_delta, node_baseline, edge_baseline = self._sample_inputs(np.random.default_rng(self.seed + sample_index))

                self._accumulate_path(node_interpolated, edge_interpolated, node_delta, edge_delta)
                self.baseline_output += self._coordinate_output(node_baseline, edge_baseline) / self.samples
                progress.advance(task_id)

        return self._means()


class KernelShapImportance:
    """Estimate per-event channel Shapley values using mean-masked Kernel SHAP."""

    def __init__(self, model: nn.Module, device: str | torch.device, engine: EvaluationGraphTensors, samples: int, events: int, seed: int, logger: Logger | NullLogger) -> None:
        """Configure Kernel SHAP sampling budget, feature dimensions, and output buffers.

        Args:
            model   : Trained GNN model evaluated in inference mode.
            device  : Execution device for masked coalition batches.
            engine  : Prepared stacked graph tensors for the evaluated split.
            samples : Number of Kernel SHAP coalition evaluations per event.
            events  : Number of evenly spaced events to explain.
            seed    : Random seed applied before Kernel SHAP coalition sampling.
            logger  : Logger tracking progress and section headers.
        """
        self.model   = model
        self.device  = device
        self.engine  = engine
        self.samples = samples
        self.events  = events
        self.seed    = seed
        self.logger  = logger

        self.coordinate_count = len(CoordinateAxes.names)
        self.node_features    = engine.node_feature_count()
        self.edge_features    = engine.edge_feature_count()
        self.total_features   = self.node_features + self.edge_features

        self.subset_graphs       : list[Data] | None       = None
        self.node_mean           : torch.Tensor | None     = None
        self.edge_mean           : torch.Tensor | None     = None
        self.node_shap           : np.ndarray | None       = None
        self.edge_shap           : np.ndarray | None       = None
        self.node_feature_values : np.ndarray | None       = None
        self.edge_feature_values : np.ndarray | None       = None
        self.completeness        : dict[str, float] | None = None

    def _select_subset(self) -> None:
        """Select evenly spaced events, compute dataset channel means, and allocate buffers."""
        self.subset_graphs = EvaluationGraphTensors.evenly_spaced(self.engine.graphs, self.events)
        self.node_mean     = self.engine.node_matrix.mean(dim=0)
        self.edge_mean     = self.engine.edge_matrix.mean(dim=0)

        event_count              = len(self.subset_graphs)
        self.node_shap           = np.zeros((event_count, self.node_features, self.coordinate_count), dtype=np.float64)
        self.edge_shap           = np.zeros((event_count, self.edge_features, self.coordinate_count), dtype=np.float64)
        self.node_feature_values = np.zeros((event_count, self.node_features), dtype=np.float64)
        self.edge_feature_values = np.zeros((event_count, self.edge_features), dtype=np.float64)
        self.completeness        = {name: 0.0 for name in CoordinateAxes.names}

    def _accumulate_event(self, explainer: shap.KernelExplainer, graph: Data, instance: np.ndarray, event_index: int) -> None:
        """Compute Kernel SHAP values for one event and update completeness accumulators.

        Args:
            explainer   : Configured ``shap.KernelExplainer`` bound to ``graph``.
            graph       : Single PyG event graph being attributed.
            instance    : All-ones channel gate vector of shape ``(1, total_features)``.
            event_index : Zero-based row index inside the per-event SHAP output arrays.
        """
        shap_values = explainer.shap_values(instance, nsamples=self.samples, l1_reg=0.0, silent=True)
        per_coord   = self._per_coordinate(shap_values)

        self.node_shap[event_index]           = per_coord[:, :self.node_features].T
        self.edge_shap[event_index]           = per_coord[:, self.node_features:].T
        self.node_feature_values[event_index] = graph.x.mean(dim=0).numpy()
        self.edge_feature_values[event_index] = graph.edge_attr.mean(dim=0).numpy()

        instance_output = self._masked_outputs(graph, instance)[0]
        reference       = instance_output - np.asarray(explainer.expected_value, dtype=np.float64)
        attributed      = per_coord.sum(axis=1)

        for index, name in enumerate(CoordinateAxes.names):
            self.completeness[name] += float(attributed[index] / reference[index]) / len(self.subset_graphs) if reference[index] != 0.0 else 0.0

    def _per_coordinate(self, shap_values: np.ndarray | Sequence[np.ndarray]) -> np.ndarray:
        """Reshape Kernel SHAP outputs into ``(coordinate_count, total_features)`` layout."""
        values = np.squeeze(np.array(shap_values))
        if values.ndim == 1:
            values = values[None, :]
        if values.shape == (self.coordinate_count, self.total_features):
            return values
        return values.T

    def _masked_outputs(self, graph: Data, gates: np.ndarray) -> np.ndarray:
        """Evaluate the model on channel-gated copies of ``graph`` in memory-bounded chunks.

        Args:
            graph : Reference PyG event graph whose channels are masked.
            gates : Binary channel gate matrix of shape ``(n_samples, node_features + edge_features)``.

        Returns:
            Normalized model predictions of shape ``(n_samples, coordinate_count)``.
        """
        outputs = np.zeros((gates.shape[0], self.coordinate_count), dtype=np.float64)

        for start in range(0, gates.shape[0], KernelShapSettings.chunk_size):
            block = gates[start:start + KernelShapSettings.chunk_size]

            data_list : list[Data] = []
            for row in block:
                node_gate = torch.from_numpy(row[:self.node_features].astype(np.float32))
                edge_gate = torch.from_numpy(row[self.node_features:].astype(np.float32))

                node = graph.x * node_gate + self.node_mean * (1.0 - node_gate)
                edge = graph.edge_attr * edge_gate + self.edge_mean * (1.0 - edge_gate)
                data_list.append(self.engine.rebuild(graph, node, edge))

            batch = next(iter(GraphDataLoader(data_list, batch_size=len(data_list), shuffle=False))).to(self.device)
            with torch.no_grad():
                predictions = self.model(batch)
            outputs[start:start + len(data_list)] = predictions.double().cpu().numpy()

        return outputs

    def _means(self) -> dict[str, object]:
        """Summarize mean absolute and per-event Kernel SHAP attributions."""
        event_count = len(self.subset_graphs)
        return {
            "coordinates"         : CoordinateAxes.names,
            "node_overall"        : np.abs(self.node_shap).sum(axis=2).mean(axis=0),
            "edge_overall"        : np.abs(self.edge_shap).sum(axis=2).mean(axis=0),
            "node_per_axis"       : np.abs(self.node_shap).mean(axis=0).T,
            "edge_per_axis"       : np.abs(self.edge_shap).mean(axis=0).T,
            "completeness"        : self.completeness,
            "events"              : event_count,
            "samples"             : self.samples,
            "node_shap"           : self.node_shap,
            "edge_shap"           : self.edge_shap,
            "node_feature_values" : self.node_feature_values,
            "edge_feature_values" : self.edge_feature_values,
        }

    def run(self) -> dict[str, object]:
        """Estimate per-event Kernel SHAP values over the selected event subset.

        Returns:
            Dictionary containing aggregated attributions, completeness ratios, and per-event arrays.
        """
        self.logger.section(f"[{ImportanceLabels.kernel_shap_title}]")
        self._select_subset()

        background = np.zeros((1, self.total_features), dtype=np.float64)
        instance   = np.ones((1, self.total_features), dtype=np.float64)

        self.model.eval()
        np.random.seed(self.seed)

        with self.logger.track() as progress:
            task_id = progress.add_task(ImportanceLabels.kernel_shap_title, total=len(self.subset_graphs))
            for event_index, graph in enumerate(self.subset_graphs):
                explainer = shap.KernelExplainer(lambda gates, current=graph: self._masked_outputs(current, gates), background, silent=True)
                self._accumulate_event(explainer, graph, instance, event_index)
                progress.advance(task_id)

        return self._means()
