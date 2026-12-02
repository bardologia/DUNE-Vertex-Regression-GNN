"""End-to-end feature-importance orchestration across perturbation, gradient, and SHAP methods."""

from __future__ import annotations

import json
from collections.abc import Mapping, MutableMapping, Sequence
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path

import numpy as np
from scipy.stats import rankdata

from configuration.data.general           import CoordinateAxes
from configuration.entry                  import TrainEntryConfig
from configuration.explainability.general import FeatureImportanceConfig, ImportanceMetrics
from configuration.inference.general      import PlotStyle
from configuration.shared                 import IoNames
from models                               import get_model
from pipelines.dataset.graph              import FeatureLayout
from pipelines.dataset.normalization      import NormalizationStats
from pipelines.dataset.pipeline           import DatasetPipeline
from pipelines.explainability.evaluation  import EvaluationGraphTensors, SplitMetricEvaluator
from pipelines.explainability.importance  import ExpectedGradients, GradientSaliency, KernelShapImportance, OcclusionImportance, PermutationImportance
from pipelines.explainability.report      import FeatureImportancePlots, FeatureImportanceReport, MetricDescriptor, ShapNativePlots
from pipelines.inference.scoring          import InferenceMetrics, Predictor
from pipelines.shared.store_geometry      import StoreGeometryRecord
from tools.monitoring.logger              import Logger, NullLogger
from tools.runtime.config_cli             import ConfigCli


@dataclass(frozen=True)
class ImportanceLabels:
    """Private labels and secondary metric keys used when assembling report outputs."""

    secondary_metrics        : tuple[str, ...] = ("mae", "rmse", "r2")
    gradient_xlabel          : str             = "Mean magnitude (normalized feature space)"
    expected_gradient_xlabel : str             = "Mean |expected gradient| (normalized prediction)"
    kernel_shap_xlabel       : str             = "Mean |SHAP value| (normalized prediction)"
    rank_tie_method          : str             = "average"


class FeatureImportancePipeline:
    """Run configured graph feature-importance methods on a trained run and write outputs."""

    def __init__(self, config: FeatureImportanceConfig, logger: Logger | NullLogger | None = None) -> None:
        """Validate run store geometry and initialize pipeline configuration and state.

        Args:
            config : Feature-importance configuration specifying run path and enabled methods.
            logger : Optional logger; defaults to a run-scoped explainability logger.
        """
        self.config          = config
        self.run_directory   = Path(config.run_directory)
        self.geometry_record = StoreGeometryRecord.for_run(self.run_directory)
        self.logger          = logger if logger is not None else Logger(log_dir=str(self.run_directory / IoNames.logs_dir), name=IoNames.explain_log)
        self.device          = config.device
        self.split           = config.split
        self.batch_size      = config.batch_size
        self.primary_metric  = config.primary_metric
        self.metric          = MetricDescriptor(config.primary_metric)

        self.entry               : TrainEntryConfig | None                       = None
        self.stats               : NormalizationStats | None                     = None
        self.split_base_ids      : dict[str, list[int]] | None                   = None
        self.predictor           : Predictor | None                              = None
        self.engine              : EvaluationGraphTensors | None                 = None
        self.evaluator           : SplitMetricEvaluator | None                   = None
        self.baseline            : dict[str, float | int] | None                 = None
        self.node_layout         : list[tuple[str, str]] | None                  = None
        self.edge_layout         : list[tuple[str, str]] | None                  = None
        self.graph_layout        : list[tuple[str, str]] | None                  = None
        self.node_columns        : list[tuple[int, str, str]] | None             = None
        self.edge_columns        : list[tuple[int, str, str]] | None             = None
        self.node_groups         : dict[str, list[int]] | None                   = None
        self.edge_groups         : dict[str, list[int]] | None                   = None
        self.permutation         : dict[str, list[dict[str, object]]] | None     = None
        self.occlusion           : dict[str, list[dict[str, object]]] | None     = None
        self.gradient            : dict[str, list[dict[str, object]]] | None     = None
        self.expected_gradients  : dict[str, object] | None                      = None
        self.kernel_shap         : dict[str, object] | None                      = None
        self.kernel_shap_samples : dict[str, object] | None                      = None
        self.output_directory    : Path | None                                   = None

    def _resolve_output_directory(self) -> None:
        """Create and record the timestamped output folder for this explainability run."""
        stamp                 = datetime.now().strftime(IoNames.run_tag_format)
        label                 = IoNames.named_feature_importance_dir.format(run=self.config.run_name, stamp=stamp) if self.config.run_name else IoNames.feature_importance_dir.format(stamp=stamp)
        directory             = self.run_directory / IoNames.explainability_dir / label
        directory.mkdir(parents=True, exist_ok=True)
        self.output_directory = directory

    def _load_run(self) -> None:
        """Load persisted training config, normalization stats, split IDs, and feature layout."""
        resolved_path       = self.run_directory / IoNames.metadata_dir / IoNames.resolved_config_file
        self.entry          = ConfigCli.load_resolved(TrainEntryConfig(), resolved_path)
        self.stats          = NormalizationStats.load(self.run_directory / IoNames.metadata_dir)
        self.split_base_ids = json.loads((self.run_directory / IoNames.metadata_dir / IoNames.split_base_ids_file).read_text(encoding="utf-8"))

        layout            = FeatureLayout(self.entry.dataset)
        self.node_layout  = layout.node_features()
        self.edge_layout  = layout.edge_features()
        self.graph_layout = layout.graph_features()
        self.node_columns = [(index, name, group) for index, (name, group) in enumerate(self.node_layout)]
        self.edge_columns = [(index, name, group) for index, (name, group) in enumerate(self.edge_layout)]
        self.node_groups  = self._multi_member_groups(self.node_layout)
        self.edge_groups  = self._multi_member_groups(self.edge_layout)

        self.logger.kv_table({
            "Run directory" : str(self.run_directory),
            "Model"         : self.entry.model_name,
            "Device"        : self.device,
            "Split"         : self.split,
            "Node features" : len(self.node_layout),
            "Edge features" : len(self.edge_layout),
            "Graph scalars" : f"{len(self.graph_layout)} (held fixed, not attributed)",
            "Output"        : str(self.output_directory),
        }, title="Graph Feature Importance")

    def _multi_member_groups(self, layout: Sequence[tuple[str, str]]) -> dict[str, list[int]]:
        """Filter feature groups to those containing more than one channel."""
        groups = FeatureLayout.group_index(layout)
        return {group: indices for group, indices in groups.items() if len(indices) > 1}

    def _build_predictor(self) -> None:
        """Instantiate the trained model, load its checkpoint, and silence per-step logs."""
        model, _              = get_model(self.entry.model_name, **self.entry.model_overrides)
        checkpoint_path       = self.run_directory / IoNames.checkpoints_dir / self.entry.training.io.checkpoint_name
        self.predictor        = Predictor(model, checkpoint_path, self.stats, self.device, self.logger).prepare()
        self.predictor.logger = NullLogger()

    def _prepare_engine(self) -> None:
        """Verify store geometry, stage split tensors, check layouts, and compute baseline."""
        dataset_pipeline = DatasetPipeline(self.entry.dataset, self.logger, stats=self.stats, evaluation_mode=True)
        dataset_pipeline.prepare_samples()
        self.geometry_record.require(dataset_pipeline.store_geometry())

        dataset     = dataset_pipeline.build_evaluation_split(self.split_base_ids, self.split)
        self.engine = EvaluationGraphTensors(dataset, self.batch_size, self.config.max_events, self.logger).prepare()
        self._assert_layout_consistency()

        self.evaluator               = SplitMetricEvaluator(self.predictor, ImportanceMetrics.keys)
        predictions, targets, scored = self.predictor.predict(self.engine.loader())
        self.baseline                = InferenceMetrics(self.logger).compute(predictions, targets, scored, stage="baseline")

    def _assert_layout_consistency(self) -> None:
        """Raise ``ValueError`` if materialized tensor widths disagree with ``FeatureLayout``."""
        if self.engine.node_feature_count() != len(self.node_layout):
            raise ValueError(f"Node feature layout ({len(self.node_layout)}) disagrees with the materialized graphs ({self.engine.node_feature_count()}). The run's GraphConfig and the feature layout are out of sync.")
        if self.engine.edge_feature_count() != len(self.edge_layout):
            raise ValueError(f"Edge feature layout ({len(self.edge_layout)}) disagrees with the materialized graphs ({self.engine.edge_feature_count()}). The run's GraphConfig and the feature layout are out of sync.")
        if self.engine.graph_feature_count() != len(self.graph_layout):
            raise ValueError(f"Graph scalar layout ({len(self.graph_layout)}) disagrees with the materialized graphs ({self.engine.graph_feature_count()}). The run's GraphConfig and the feature layout are out of sync.")

    def _run_permutation(self) -> None:
        """Execute permutation importance when enabled in the configuration."""
        if not self.config.permutation:
            return

        node_groups, edge_groups = self._selected_groups()
        estimator                = PermutationImportance(self.engine, self.evaluator, self.baseline, ImportanceMetrics.keys, self.primary_metric, self.config.permutation_seed, self.config.permutation_repeats, self.logger)
        self.permutation         = estimator.run(self.node_columns, node_groups, self.edge_columns, edge_groups)

    def _run_occlusion(self) -> None:
        """Execute mean-ablation occlusion importance when enabled in the configuration."""
        if not self.config.occlusion:
            return

        node_groups, edge_groups = self._selected_groups()
        estimator                = OcclusionImportance(self.engine, self.evaluator, self.baseline, ImportanceMetrics.keys, self.primary_metric, self.config.permutation_seed, self.logger)
        self.occlusion           = estimator.run(self.node_columns, node_groups, self.edge_columns, edge_groups)

    def _selected_groups(self) -> tuple[dict[str, list[int]], dict[str, list[int]]]:
        """Return multi-member feature groups when grouped attribution is enabled."""
        if self.config.grouped:
            return self.node_groups, self.edge_groups
        return {}, {}

    def _run_gradient(self) -> None:
        """Execute gradient saliency attribution when enabled in the configuration."""
        if not self.config.gradient:
            return

        means         = GradientSaliency(self.predictor.model, self.device, self.engine, self.logger).run()
        self.gradient = {
            "node" : self._gradient_records(self.node_layout, means["node_saliency"], means["node_input_times_grad"]),
            "edge" : self._gradient_records(self.edge_layout, means["edge_saliency"], means["edge_input_times_grad"]),
        }

    def _gradient_records(self, layout: Sequence[tuple[str, str]], saliency: np.ndarray, input_times_grad: np.ndarray) -> list[dict[str, object]]:
        """Package per-channel saliency and input-times-gradient values with feature metadata."""
        records : list[dict[str, object]] = []
        for index, (name, group) in enumerate(layout):
            records.append({"feature": name, "group": group, "saliency": float(saliency[index]), "input_times_grad": float(input_times_grad[index])})
        return records

    def _run_expected_gradients(self) -> None:
        """Execute expected-gradients path attribution when enabled in the configuration."""
        if not self.config.expected_gradients:
            return

        means                   = ExpectedGradients(self.predictor.model, self.device, self.engine, self.config.eg_samples, self.config.eg_events, self.config.eg_seed, self.logger).run()
        self.expected_gradients = self._axis_attribution(means)

    def _run_kernel_shap(self) -> None:
        """Execute per-event Kernel SHAP attribution when enabled in the configuration."""
        if not self.config.shap:
            return

        means                    = KernelShapImportance(self.predictor.model, self.device, self.engine, self.config.shap_nsamples, self.config.shap_events, self.config.shap_seed, self.logger).run()
        self.kernel_shap         = self._axis_attribution(means)
        self.kernel_shap_samples = means

        self.kernel_shap["per_event"] = {
            "coordinates"         : list(means["coordinates"]),
            "node_shap"           : means["node_shap"].tolist(),
            "edge_shap"           : means["edge_shap"].tolist(),
            "node_feature_values" : means["node_feature_values"].tolist(),
            "edge_feature_values" : means["edge_feature_values"].tolist(),
        }

    def _axis_attribution(self, means: Mapping[str, object]) -> dict[str, object]:
        """Format overall and per-coordinate attribution arrays into report-ready records."""
        return {
            "coordinates"  : list(means["coordinates"]),
            "completeness" : means["completeness"],
            "events"       : means["events"],
            "samples"      : means["samples"],
            "node"         : self._axis_records(self.node_layout, means["coordinates"], means["node_overall"], means["node_per_axis"]),
            "edge"         : self._axis_records(self.edge_layout, means["coordinates"], means["edge_overall"], means["edge_per_axis"]),
        }

    def _axis_records(self, layout: Sequence[tuple[str, str]], coordinates: Sequence[str], overall: np.ndarray, per_axis: np.ndarray) -> list[dict[str, object]]:
        """Build per-feature overall and coordinate-wise attribution records."""
        records : list[dict[str, object]] = []
        for index, (name, group) in enumerate(layout):
            record : dict[str, object] = {"feature": name, "group": group, "overall": float(overall[index])}
            for axis_index, axis in enumerate(coordinates):
                record[axis] = float(per_axis[axis_index][index])
            records.append(record)
        return records

    def _build_outputs(self) -> None:
        """Merge attribution tables, compute consensus rankings, render plots, and write reports."""
        node_rows      = self._merged_rows(self.node_layout, "node", "node_features")
        edge_rows      = self._merged_rows(self.edge_layout, "edge", "edge_features")
        consensus_node = self._consensus(node_rows)
        consensus_edge = self._consensus(edge_rows)

        plots  = FeatureImportancePlots(self.output_directory / IoNames.plots_dir, self.logger).run(self._figure_specifications())
        plots += self._native_shap_plots()

        context = {
            "run_directory"       : str(self.run_directory),
            "model_name"          : self.entry.model_name,
            "checkpoint"          : self.entry.training.io.checkpoint_name,
            "split"               : self.split,
            "event_count"         : len(self.engine.graphs),
            "node_feature_count"  : len(self.node_layout),
            "edge_feature_count"  : len(self.edge_layout),
            "permutation_repeats" : self.config.permutation_repeats if self.config.permutation else 0,
        }
        analysis = {
            "permutation"        : self.permutation,
            "occlusion"          : self.occlusion,
            "gradient"           : self.gradient,
            "expected_gradients" : self.expected_gradients,
            "kernel_shap"        : self.kernel_shap,
            "consensus"          : {"node": consensus_node, "edge": consensus_edge},
        }
        inventory  = {"node": self.node_layout, "edge": self.edge_layout}
        merged_csv = {"node": node_rows, "edge": edge_rows}

        FeatureImportanceReport(self.output_directory, self.logger, self.metric, self.config.top_k).build(context, self.baseline, inventory, analysis, merged_csv, plots)

    def _merged_rows(self, layout: Sequence[tuple[str, str]], domain: str, permutation_key: str) -> list[dict[str, object]]:
        """Merge per-feature outputs from all enabled methods into flat CSV row mappings.

        Args:
            layout          : Ordered ``(feature_name, group_name)`` pairs for one domain.
            domain          : Domain key (``node`` or ``edge``) for gradient/SHAP lookups.
            permutation_key : Perturbation record key (``node_features`` or ``edge_features``).

        Returns:
            List of flat feature dictionaries ready for CSV serialization and consensus ranking.
        """
        permutation_features       = self._perturbation_lookup(self.permutation, permutation_key)
        occlusion_features         = self._perturbation_lookup(self.occlusion, permutation_key)
        gradient_features          = self._feature_lookup(self.gradient, domain)
        expected_gradient_features = self._feature_lookup(self.expected_gradients, domain)
        kernel_shap_features       = self._feature_lookup(self.kernel_shap, domain)

        rows : list[dict[str, object]] = []
        for name, group in layout:
            row : dict[str, object] = {"feature": name, "group": group}
            self._attach_perturbation_fields(row, name, permutation_features, occlusion_features)
            self._attach_attribution_fields(row, name, gradient_features, expected_gradient_features, kernel_shap_features)
            rows.append(row)
        return rows

    def _perturbation_lookup(self, results: Mapping[str, Sequence[Mapping[str, object]]] | None, key: str) -> dict[str, Mapping[str, object]]:
        """Index perturbation records by feature label when results are available."""
        if results is None:
            return {}
        return {record["label"]: record for record in results[key]}

    def _feature_lookup(self, results: Mapping[str, Sequence[Mapping[str, object]]] | None, domain: str) -> dict[str, Mapping[str, object]]:
        """Index gradient or axis attribution records by feature name when available."""
        if results is None:
            return {}
        return {record["feature"]: record for record in results[domain]}

    def _attach_perturbation_fields(self, row: MutableMapping[str, object], name: str, permutation_features: Mapping[str, Mapping[str, object]], occlusion_features: Mapping[str, Mapping[str, object]]) -> None:
        """Populate permutation and occlusion delta fields on a merged feature row.

        Args:
            row                  : Mutable merged feature dictionary updated in place.
            name                 : Feature channel name being populated.
            permutation_features : Permutation importance records indexed by feature name.
            occlusion_features   : Occlusion importance records indexed by feature name.
        """
        if name in permutation_features:
            record                          = permutation_features[name]
            row["permutation_delta"]        = record["deltas"][self.primary_metric]
            row["permutation_std"]          = record["primary_std"]
            row["permutation_pct_increase"] = record["pct_increase"]
            for metric_key in ImportanceLabels.secondary_metrics:
                row[f"permutation_delta_{metric_key}"] = record["deltas"][metric_key]

        if name in occlusion_features:
            record                 = occlusion_features[name]
            row["occlusion_delta"] = record["deltas"][self.primary_metric]
            for metric_key in ImportanceLabels.secondary_metrics:
                row[f"occlusion_delta_{metric_key}"] = record["deltas"][metric_key]

    def _attach_attribution_fields(self, row: MutableMapping[str, object], name: str, gradient_features: Mapping[str, Mapping[str, object]], expected_gradient_features: Mapping[str, Mapping[str, object]], kernel_shap_features: Mapping[str, Mapping[str, object]]) -> None:
        """Populate gradient, expected-gradient, and Kernel SHAP fields on a merged row.

        Args:
            row                        : Mutable merged feature dictionary updated in place.
            name                       : Feature channel name being populated.
            gradient_features          : Gradient saliency records indexed by feature name.
            expected_gradient_features : Expected-gradient records indexed by feature name.
            kernel_shap_features       : Kernel SHAP records indexed by feature name.
        """
        if name in gradient_features:
            row["gradient_saliency"]         = gradient_features[name]["saliency"]
            row["gradient_input_times_grad"] = gradient_features[name]["input_times_grad"]

        if name in expected_gradient_features:
            record                   = expected_gradient_features[name]
            row["expected_gradient"] = record["overall"]
            for axis in CoordinateAxes.names:
                row[f"expected_gradient_{axis}"] = record[axis]

        if name in kernel_shap_features:
            record             = kernel_shap_features[name]
            row["kernel_shap"] = record["overall"]
            for axis in CoordinateAxes.names:
                row[f"kernel_shap_{axis}"] = record[axis]

    def _consensus(self, rows: Sequence[MutableMapping[str, object]]) -> list[dict[str, object]]:
        """Rank features within each enabled method, record mean ranks, and sort ascending.

        Args:
            rows : Merged feature rows updated in place with ``consensus_mean_rank``.

        Returns:
            List of consensus rank records sorted from most important to least important.
        """
        permutation_scores = {row["feature"]: self.metric.harm(row["permutation_delta"]) for row in rows if "permutation_delta" in row}
        occlusion_scores   = {row["feature"]: self.metric.harm(row["occlusion_delta"])   for row in rows if "occlusion_delta"   in row}
        gradient_scores    = {row["feature"]: row["gradient_saliency"]                   for row in rows if "gradient_saliency" in row}
        expected_scores    = {row["feature"]: row["expected_gradient"]                   for row in rows if "expected_gradient" in row}
        kernel_shap_scores = {row["feature"]: row["kernel_shap"]                         for row in rows if "kernel_shap"       in row}

        rank_maps = {
            "permutation"        : self._rank_map(permutation_scores),
            "occlusion"          : self._rank_map(occlusion_scores),
            "gradient"           : self._rank_map(gradient_scores),
            "expected_gradients" : self._rank_map(expected_scores),
            "kernel_shap"        : self._rank_map(kernel_shap_scores),
        }

        consensus : list[dict[str, object]] = []
        for row in rows:
            ranks = [(method, rank_map[row["feature"]]) for method, rank_map in rank_maps.items() if row["feature"] in rank_map]
            if not ranks:
                continue
            mean_rank                  = float(np.mean([rank for _, rank in ranks]))
            row["consensus_mean_rank"] = mean_rank
            consensus.append({"feature": row["feature"], "group": row["group"], "mean_rank": mean_rank, "methods": [method for method, _ in ranks]})

        return sorted(consensus, key=lambda record: record["mean_rank"])

    def _rank_map(self, scores: Mapping[str, float]) -> dict[str, float]:
        """Assign 1-based descending average ranks to a feature score mapping."""
        if not scores:
            return {}

        features = list(scores)
        values   = np.asarray([scores[feature] for feature in features], dtype=np.float64)
        ranks    = rankdata(-values, method=ImportanceLabels.rank_tie_method)
        return {feature: float(rank) for feature, rank in zip(features, ranks)}

    def _figure_specifications(self) -> list[dict[str, object]]:
        """Assemble horizontal bar plot specifications for every enabled attribution method."""
        node_color                        = PlotStyle.primary_color
        edge_color                        = PlotStyle.secondary_color
        figures : list[dict[str, object]] = []

        if self.permutation is not None:
            figures.append(self._delta_figure(self.permutation["node_features"], "Permutation importance: node features", IoNames.permutation_figure.format(part="node_features"), node_color, True))
            figures.append(self._delta_figure(self.permutation["edge_features"], "Permutation importance: edge features", IoNames.permutation_figure.format(part="edge_features"), edge_color, True))
            if self.permutation["node_groups"]:
                figures.append(self._delta_figure(self.permutation["node_groups"], "Permutation importance: node feature groups", IoNames.permutation_figure.format(part="node_groups"), node_color, True))
            if self.permutation["edge_groups"]:
                figures.append(self._delta_figure(self.permutation["edge_groups"], "Permutation importance: edge feature groups", IoNames.permutation_figure.format(part="edge_groups"), edge_color, True))

        if self.occlusion is not None:
            figures.append(self._delta_figure(self.occlusion["node_features"], "Occlusion importance: node features", IoNames.occlusion_figure.format(part="node_features"), node_color, False))
            figures.append(self._delta_figure(self.occlusion["edge_features"], "Occlusion importance: edge features", IoNames.occlusion_figure.format(part="edge_features"), edge_color, False))

        if self.gradient is not None:
            figures.append(self._gradient_figure(self.gradient["node"], "saliency",         "Gradient saliency: node features", IoNames.gradient_figure.format(domain="node", method="saliency"),         node_color))
            figures.append(self._gradient_figure(self.gradient["node"], "input_times_grad", "Gradient x input: node features",  IoNames.gradient_figure.format(domain="node", method="input_times_grad"), node_color))
            figures.append(self._gradient_figure(self.gradient["edge"], "saliency",         "Gradient saliency: edge features", IoNames.gradient_figure.format(domain="edge", method="saliency"),         edge_color))
            figures.append(self._gradient_figure(self.gradient["edge"], "input_times_grad", "Gradient x input: edge features",  IoNames.gradient_figure.format(domain="edge", method="input_times_grad"), edge_color))

        if self.expected_gradients is not None:
            figures.extend(self._axis_figure_group(self.expected_gradients, "Expected gradients", IoNames.expected_gradients_figure, ImportanceLabels.expected_gradient_xlabel))

        if self.kernel_shap is not None:
            figures.extend(self._axis_figure_group(self.kernel_shap, "Kernel SHAP", IoNames.kernel_shap_figure, ImportanceLabels.kernel_shap_xlabel))

        return figures

    def _delta_figure(self, records: Sequence[Mapping[str, object]], title: str, filename: str, color: str, with_errors: bool) -> dict[str, object]:
        """Build a bar plot specification from perturbation delta records."""
        return {
            "names"    : [record["label"] for record in records],
            "values"   : [record["deltas"][self.primary_metric] for record in records],
            "errors"   : [record["primary_std"] for record in records] if with_errors else None,
            "xlabel"   : self.metric.delta_label,
            "title"    : title,
            "filename" : filename,
            "color"    : color,
        }

    def _gradient_figure(self, records: Sequence[Mapping[str, object]], value_key: str, title: str, filename: str, color: str) -> dict[str, object]:
        """Build a bar plot specification for one gradient saliency metric."""
        return self._axis_figure(records, value_key, title, filename, color, ImportanceLabels.gradient_xlabel)

    def _axis_figure_group(self, attribution: Mapping[str, object], label_prefix: str, filename_template: str, xlabel: str) -> list[dict[str, object]]:
        """Build overall and per-coordinate bar plot specifications for an axis attribution."""
        node_color = PlotStyle.primary_color
        edge_color = PlotStyle.secondary_color
        figures    = [
            self._axis_figure(attribution["node"], "overall", f"{label_prefix}: node features (all axes)", filename_template.format(domain="node", axis="overall"), node_color, xlabel),
            self._axis_figure(attribution["edge"], "overall", f"{label_prefix}: edge features (all axes)", filename_template.format(domain="edge", axis="overall"), edge_color, xlabel),
        ]
        for axis in attribution["coordinates"]:
            figures.append(self._axis_figure(attribution["node"], axis, f"{label_prefix}: node features ({axis})", filename_template.format(domain="node", axis=axis), node_color, xlabel))
            figures.append(self._axis_figure(attribution["edge"], axis, f"{label_prefix}: edge features ({axis})", filename_template.format(domain="edge", axis=axis), edge_color, xlabel))
        return figures

    def _axis_figure(self, records: Sequence[Mapping[str, object]], value_key: str, title: str, filename: str, color: str, xlabel: str) -> dict[str, object]:
        """Build a single bar plot specification from feature-keyed attribution records."""
        return {
            "names"    : [record["feature"] for record in records],
            "values"   : [record[value_key] for record in records],
            "errors"   : None,
            "xlabel"   : xlabel,
            "title"    : title,
            "filename" : filename,
            "color"    : color,
        }

    def _native_shap_plots(self) -> list[str]:
        """Generate native SHAP summary plots when Kernel SHAP samples were computed."""
        if self.kernel_shap_samples is None:
            return []

        node_names = [name for name, _ in self.node_layout]
        edge_names = [name for name, _ in self.edge_layout]
        return ShapNativePlots(self.output_directory / IoNames.plots_dir, self.logger).run(self.kernel_shap_samples, node_names, edge_names, self.kernel_shap_samples["coordinates"])

    def run(self) -> Path:
        """Execute all configured attribution methods and write plots, tables, and report.

        Returns:
            Path to the created timestamped explainability output directory.
        """
        self.logger.section("[Graph Feature Importance]")
        self._resolve_output_directory()
        self._load_run()
        self._build_predictor()
        self._prepare_engine()
        self._run_permutation()
        self._run_occlusion()
        self._run_gradient()
        self._run_expected_gradients()
        self._run_kernel_shap()
        self._build_outputs()
        self.logger.ok(f"Feature importance complete: {self.output_directory}")
        return self.output_directory
