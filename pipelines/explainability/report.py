"""Feature-importance plots, native SHAP figures, and Markdown/CSV/JSON report writers."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path

import matplotlib.pyplot as plt
import numpy             as np
import shap

from configuration.data.general           import CoordinateAxes
from configuration.explainability.general import ImportanceMetrics, ImportancePlotStyle, ImportanceReportColumns
from configuration.shared                 import IoNames
from pipelines.inference.report           import FigureWriter
from tools.monitoring.logger              import Logger, NullLogger
from tools.reporting.markdown             import MarkdownDoc, MarkdownTable


@dataclass(frozen=True)
class ImportanceReportSettings:
    """Private layout constants and prose for feature-importance reports."""

    section_heading_level          : int             = 2
    subsection_heading_level       : int             = 3
    inventory_alignment            : tuple[str, ...] = ("right", "left", "left")
    perturbation_alignment         : tuple[str, ...] = ("left", "left", "right", "right", "right", "right", "right", "right")
    gradient_alignment             : tuple[str, ...] = ("left", "left", "right", "right")
    consensus_alignment            : tuple[str, ...] = ("right", "left", "left", "right", "left")
    expected_gradients_description : str             = "Expected-gradients attribution: integrated gradients of each predicted coordinate with respect to the normalized input features, averaged over interpolation paths from data-distribution baselines. Values are additive Shapley-consistent attributions in normalized prediction units; the overall column sums the absolute attribution across the three coordinates. The completeness check below should approach 1 as the path-sample count grows."
    kernel_shap_description        : str             = "Kernel SHAP attribution computed with the `shap` library: per-event Shapley values over the feature channels, where an absent channel is replaced by its dataset mean (the occlusion baseline). Values are in normalized prediction units, attributed per coordinate; the overall column sums the absolute attribution across the three coordinates. Mean over the attributed events. The completeness check below is the ratio of summed attributions to the prediction shift from the all-masked baseline."


class MetricDescriptor:
    """Describe units, axis labels, and harm direction for a ranked evaluation metric."""

    def __init__(self, name: str) -> None:
        """Resolve unit and orientation metadata for ``name`` from ``ImportanceMetrics``."""
        self.name                        = name
        self.unit, self.higher_is_better = dict(ImportanceMetrics.descriptors)[name]

    @property
    def delta_label(self) -> str:
        """Return the formatted metric-delta axis label with optional physical unit."""
        return f"Delta {self.name} [{self.unit}]" if self.unit else f"Delta {self.name}"

    def harm(self, delta: float) -> float:
        """Convert a metric delta into a positive-means-worse degradation score."""
        return -delta if self.higher_is_better else delta


class FeatureImportancePlots(FigureWriter):
    """Render horizontal bar figures for feature and group attribution tables."""

    def _bar(self, names: Sequence[str], values: Sequence[float], errors: Sequence[float] | None, xlabel: str, title: str, filename: str, color: str) -> None:
        """Render and save one sorted horizontal bar plot with optional error bars.

        Args:
            names    : Feature or group display labels.
            values   : Importance scores aligned with ``names``.
            errors   : Optional symmetric error-bar half-widths aligned with ``names``.
            xlabel   : Horizontal axis label.
            title    : Figure title.
            filename : Output image filename within ``self.output_directory``.
            color    : Matplotlib bar fill color.
        """
        if not names:
            return

        value_array    = np.asarray(values, dtype=np.float64)
        order          = np.argsort(value_array)
        ordered_names  = [names[index] for index in order]
        ordered_values = value_array[order]
        ordered_errors = np.asarray(errors, dtype=np.float64)[order] if errors is not None else None

        height       = max(ImportancePlotStyle.minimum_height, ImportancePlotStyle.row_height * len(ordered_names) + ImportancePlotStyle.height_padding)
        figure, axis = plt.subplots(figsize=(ImportancePlotStyle.figure_width, height))
        positions    = np.arange(len(ordered_names))

        axis.barh(positions, ordered_values, xerr=ordered_errors, color=color, edgecolor="none", height=ImportancePlotStyle.bar_height, error_kw={"elinewidth": ImportancePlotStyle.line_width, "ecolor": ImportancePlotStyle.line_color})
        axis.axvline(0.0, color=ImportancePlotStyle.line_color, linewidth=ImportancePlotStyle.line_width)
        axis.set_yticks(positions)
        axis.set_yticklabels(ordered_names)
        axis.set_xlabel(xlabel)
        axis.set_title(title)
        axis.grid(axis="y", visible=False)

        self._save(figure, filename)

    def run(self, figures: Sequence[Mapping[str, object]]) -> list[str]:
        """Render all configured horizontal bar figures.

        Args:
            figures : Sequence of keyword mappings accepted by ``_bar``.

        Returns:
            List of generated image filenames relative to the output directory.
        """
        for specification in figures:
            self._bar(**specification)

        self.logger.subsection(f"Generated {len(self.generated)} importance plots in {self.output_directory}")
        return self.generated


class ShapNativePlots(FigureWriter):
    """Render native ``shap`` summary bar and beeswarm figures per domain and axis."""

    def __init__(self, output_directory: Path | str, logger: Logger | NullLogger) -> None:
        """Create the nested SHAP plot subdirectory and configure Matplotlib styling.

        Args:
            output_directory : Parent plots directory containing the SHAP subfolder.
            logger           : Logger receiving generation summaries.
        """
        super().__init__(Path(output_directory) / IoNames.shap_plots_dir, logger)

    def _domain_plots(self, domain: str, shap_matrix: np.ndarray, feature_values: np.ndarray, names: Sequence[str], coordinates: Sequence[str]) -> None:
        """Generate overall and per-coordinate native SHAP plots for one feature domain."""
        self._overall_bar([shap_matrix[:, :, index] for index in range(len(coordinates))], names, coordinates, f"SHAP {domain} features (all axes)", IoNames.shap_bar_figure.format(domain=domain, axis="overall"))

        for index, axis in enumerate(coordinates):
            self._beeswarm(shap_matrix[:, :, index], feature_values, names, f"SHAP {domain} features ({axis})", IoNames.shap_beeswarm_figure.format(domain=domain, axis=axis))
            self._bar(shap_matrix[:, :, index], names, f"SHAP {domain} features ({axis})", IoNames.shap_bar_figure.format(domain=domain, axis=axis))

    def _overall_bar(self, shap_values_per_axis: Sequence[np.ndarray], names: Sequence[str], coordinates: Sequence[str], title: str, filename: str) -> None:
        """Render a stacked multi-axis SHAP bar summary figure."""
        shap.summary_plot(list(shap_values_per_axis), feature_names=list(names), plot_type="bar", class_names=list(coordinates), max_display=len(names), show=False)
        self._save_current(title, filename)

    def _beeswarm(self, shap_values: np.ndarray, feature_values: np.ndarray, names: Sequence[str], title: str, filename: str) -> None:
        """Render a single-axis SHAP beeswarm summary figure."""
        shap.summary_plot(shap_values, features=feature_values, feature_names=list(names), plot_type="dot", max_display=len(names), show=False)
        self._save_current(title, filename)

    def _bar(self, shap_values: np.ndarray, names: Sequence[str], title: str, filename: str) -> None:
        """Render a single-axis SHAP bar summary figure."""
        shap.summary_plot(shap_values, feature_names=list(names), plot_type="bar", max_display=len(names), show=False)
        self._save_current(title, filename)

    def _save_current(self, title: str, filename: str) -> None:
        """Title, save, close, and record the current Matplotlib figure created by ``shap``."""
        figure = plt.gcf()
        figure.axes[0].set_title(title)
        figure.tight_layout()
        figure.savefig(self.output_directory / filename, bbox_inches="tight")
        plt.close(figure)
        self.generated.append(f"{IoNames.shap_plots_dir}/{filename}")

    def run(self, samples: Mapping[str, object], node_names: Sequence[str], edge_names: Sequence[str], coordinates: Sequence[str]) -> list[str]:
        """Render native SHAP summary plots for node and edge feature channels.

        Args:
            samples     : Kernel SHAP output dictionary containing per-event matrices.
            node_names  : Ordered node feature names.
            edge_names  : Ordered edge feature names.
            coordinates : Coordinate axis names matching the last tensor dimension.

        Returns:
            List of generated plot paths relative to the parent plots directory.
        """
        self._domain_plots("node", samples["node_shap"], samples["node_feature_values"], node_names, coordinates)
        self._domain_plots("edge", samples["edge_shap"], samples["edge_feature_values"], edge_names, coordinates)

        self.logger.subsection(f"Generated {len(self.generated)} native SHAP plots in {self.output_directory}")
        return self.generated


class FeatureImportanceReport:
    """Serialize feature-importance JSON, CSV tables, and a Markdown summary report."""

    def __init__(self, output_directory: Path | str, logger: Logger | NullLogger, metric: MetricDescriptor, top_k: int) -> None:
        """Configure report destination, primary metric metadata, and consensus cutoff.

        Args:
            output_directory : Directory receiving the report, JSON, and CSV files.
            logger           : Logger receiving output path notices.
            metric           : Descriptor for the primary ranking metric.
            top_k            : Maximum number of features listed in consensus tables.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger
        self.metric           = metric
        self.primary_metric   = metric.name
        self.top_k            = top_k
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def _write_json(self, payload: Mapping[str, object]) -> Path:
        """Write the full machine-readable attribution payload to ``results.json``."""
        path = self.output_directory / IoNames.results_file
        path.write_text(json.dumps(payload, indent=IoNames.json_indent), encoding="utf-8")
        return path

    def _write_csv(self, name: str, rows: Sequence[Mapping[str, object]]) -> Path:
        """Write sparse per-feature attribution rows across enabled methods to CSV."""
        path = self.output_directory / name
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(ImportanceReportColumns.csv)
            for row in rows:
                writer.writerow([row.get(column) for column in ImportanceReportColumns.csv])
        return path

    def _introduction(self, document: MarkdownDoc) -> None:
        """Append the methodology overview paragraphs to the Markdown report."""
        document.paragraph("Feature importance of the event-graph representation for a trained DUNE-GNN vertex regressor. Three complementary attributions are reported, each evaluated on the held-out split with the training-split normalization statistics held fixed.")
        document.paragraph("Permutation importance shuffles a feature column across every node (or edge) of the split and measures the resulting degradation of the held-out metric; it captures how much the model relies on the association between that feature and the target. Occlusion importance replaces a feature with its dataset mean, isolating the effect of removing its information while preserving the input scale. Gradient saliency differentiates the mean squared prediction error with respect to the normalized input features, reporting the local sensitivity of the objective to each feature. Permutation and occlusion degradations are expressed in physical units; gradient quantities are computed in normalized feature space, where channels are directly comparable.")

    def _configuration_table(self, document: MarkdownDoc, context: Mapping[str, object], baseline: Mapping[str, float | int]) -> None:
        """Append the run configuration and baseline performance key-value tables.

        Args:
            document : Markdown document builder updated in place.
            context  : Metadata describing model, split, event count, and feature counts.
            baseline : Unperturbed split evaluation metrics.
        """
        unit = CoordinateAxes.unit
        document.heading("Configuration", level=ImportanceReportSettings.section_heading_level)
        document.kv_table({
            "Run directory"        : context["run_directory"],
            "Model"                : context["model_name"],
            "Checkpoint"           : context["checkpoint"],
            "Evaluated split"      : context["split"],
            "Split events"         : context["event_count"],
            "Node feature columns" : context["node_feature_count"],
            "Edge feature columns" : context["edge_feature_count"],
            "Permutation repeats"  : context["permutation_repeats"],
            "Primary metric"       : self.primary_metric,
            "Normalization stats"  : "training split (reused)",
        })

        document.heading("Baseline performance", level=ImportanceReportSettings.section_heading_level)
        document.kv_table({
            f"3D RMS error [{unit}]"           : f"{baseline['rms_3d']:.4f}",
            f"Mean absolute error [{unit}]"    : f"{baseline['mae']:.4f}",
            f"Root-mean-square error [{unit}]" : f"{baseline['rmse']:.4f}",
            "Coefficient of determination"     : f"{baseline['r2']:.4f}",
        }, code_keys=False)

    def _feature_inventory(self, document: MarkdownDoc, inventory: Mapping[str, Sequence[tuple[str, str]]]) -> None:
        """Append node and edge feature inventory tables."""
        document.heading("Feature inventory", level=ImportanceReportSettings.section_heading_level)
        self._inventory_table(document, "Node features", inventory["node"])
        self._inventory_table(document, "Edge features", inventory["edge"])

    def _inventory_table(self, document: MarkdownDoc, title: str, inventory: Sequence[tuple[str, str]]) -> None:
        """Append one indexed feature-inventory Markdown table."""
        document.heading(title, level=ImportanceReportSettings.subsection_heading_level)
        table = MarkdownTable(["Index", "Feature", "Group"], align=ImportanceReportSettings.inventory_alignment)
        for index, (name, group) in enumerate(inventory):
            table.add_row(index, name, group)
        document.table(table)

    def _perturbation_section(self, document: MarkdownDoc, heading: str, results: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
        """Append feature and optional group tables for one perturbation method."""
        document.heading(heading, level=ImportanceReportSettings.section_heading_level)
        self._perturbation_table(document, "Node features", results["node_features"])
        if results["node_groups"]:
            self._perturbation_table(document, "Node feature groups", results["node_groups"])
        self._perturbation_table(document, "Edge features", results["edge_features"])
        if results["edge_groups"]:
            self._perturbation_table(document, "Edge feature groups", results["edge_groups"])

    def _perturbation_table(self, document: MarkdownDoc, title: str, records: Sequence[Mapping[str, object]]) -> None:
        """Append one harm-ranked perturbation delta table.

        Args:
            document : Markdown document builder updated in place.
            title    : Subsection heading for the perturbation table.
            records  : Permutation or occlusion records to rank and format.
        """
        unit = CoordinateAxes.unit
        document.heading(title, level=ImportanceReportSettings.subsection_heading_level)
        table = MarkdownTable(
            ["Feature", "Group", self.metric.delta_label, f"Std [{unit}]", "Increase [%]", f"Delta MAE [{unit}]", f"Delta RMSE [{unit}]", "Delta R2"],
            align=ImportanceReportSettings.perturbation_alignment,
        )
        ranked = sorted(records, key=lambda record: self.metric.harm(record["deltas"][self.primary_metric]), reverse=True)
        for record in ranked:
            deltas = record["deltas"]
            table.add_row(
                record["label"],
                record["group"],
                f"{deltas[self.primary_metric]:.4f}",
                f"{record['primary_std']:.4f}",
                f"{record['pct_increase']:.2f}",
                f"{deltas['mae']:.4f}",
                f"{deltas['rmse']:.4f}",
                f"{deltas['r2']:.4f}",
            )
        document.table(table)

    def _gradient_section(self, document: MarkdownDoc, gradient: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
        """Append node and edge gradient saliency tables."""
        document.heading("Gradient saliency", level=ImportanceReportSettings.section_heading_level)
        self._gradient_table(document, "Node features", gradient["node"])
        self._gradient_table(document, "Edge features", gradient["edge"])

    def _gradient_table(self, document: MarkdownDoc, title: str, records: Sequence[Mapping[str, object]]) -> None:
        """Append one saliency-ranked gradient attribution table."""
        document.heading(title, level=ImportanceReportSettings.subsection_heading_level)
        table  = MarkdownTable(["Feature", "Group", "Mean |grad|", "Mean |input x grad|"], align=ImportanceReportSettings.gradient_alignment)
        ranked = sorted(records, key=lambda record: record["saliency"], reverse=True)
        for record in ranked:
            table.add_row(record["feature"], record["group"], f"{record['saliency']:.6g}", f"{record['input_times_grad']:.6g}")
        document.table(table)

    def _axis_section(self, document: MarkdownDoc, heading: str, description: str, attribution: Mapping[str, object], samples_label: str) -> None:
        """Append completeness diagnostics and per-axis attribution tables.

        Args:
            document      : Markdown document builder updated in place.
            heading       : Section heading title.
            description   : Explanatory prose describing the attribution method.
            attribution   : Method output dictionary containing node, edge, and completeness data.
            samples_label : Label describing the per-event sampling budget field.
        """
        coordinates  = attribution["coordinates"]
        completeness = attribution["completeness"]

        document.heading(heading, level=ImportanceReportSettings.section_heading_level)
        document.paragraph(description)
        document.kv_table({
            "Attributed events" : attribution["events"],
            samples_label       : attribution["samples"],
            **{f"Completeness ratio {axis}": f"{completeness[axis]:.4f}" for axis in coordinates},
        }, code_keys=False)

        self._axis_table(document, "Node features", attribution["node"], coordinates)
        self._axis_table(document, "Edge features", attribution["edge"], coordinates)

    def _axis_table(self, document: MarkdownDoc, title: str, records: Sequence[Mapping[str, object]], coordinates: Sequence[str]) -> None:
        """Append one overall-ranked per-axis attribution table."""
        document.heading(title, level=ImportanceReportSettings.subsection_heading_level)
        table  = MarkdownTable(["Feature", "Group", "Overall"] + list(coordinates), align=["left", "left"] + ["right"] * (len(coordinates) + 1))
        ranked = sorted(records, key=lambda record: record["overall"], reverse=True)
        for record in ranked:
            table.add_row(record["feature"], record["group"], f"{record['overall']:.6g}", *[f"{record[axis]:.6g}" for axis in coordinates])
        document.table(table)

    def _consensus_section(self, document: MarkdownDoc, consensus: Mapping[str, Sequence[Mapping[str, object]]]) -> None:
        """Append cross-method consensus ranking tables for node and edge features."""
        document.heading("Consensus ranking", level=ImportanceReportSettings.section_heading_level)
        document.paragraph("Per-feature rank averaged across the available methods (lower is more important). Each method ranks features by its own primary quantity; the mean rank summarizes agreement across methods.")
        self._consensus_table(document, "Node features", consensus["node"])
        self._consensus_table(document, "Edge features", consensus["edge"])

    def _consensus_table(self, document: MarkdownDoc, title: str, records: Sequence[Mapping[str, object]]) -> None:
        """Append the top-k consensus ranking table for one feature domain."""
        document.heading(title, level=ImportanceReportSettings.subsection_heading_level)
        table = MarkdownTable(["Rank", "Feature", "Group", "Mean method rank", "Methods"], align=ImportanceReportSettings.consensus_alignment)
        for position, record in enumerate(records[:self.top_k], start=1):
            table.add_row(position, record["feature"], record["group"], f"{record['mean_rank']:.2f}", ", ".join(record["methods"]))
        document.table(table)

    def _figures(self, document: MarkdownDoc, plot_filenames: Sequence[str]) -> None:
        """Embed all generated figure paths in the Markdown report."""
        document.heading("Figures", level=ImportanceReportSettings.section_heading_level)
        for filename in plot_filenames:
            document.image(filename, f"{IoNames.plots_dir}/{filename}")

    def build(self, context: Mapping[str, object], baseline: Mapping[str, float | int], inventory: Mapping[str, Sequence[tuple[str, str]]], analysis: Mapping[str, object], merged_csv: Mapping[str, Sequence[Mapping[str, object]]], plot_filenames: Sequence[str]) -> Path:
        """Write JSON, CSV tables, and the full Markdown feature-importance report.

        Args:
            context        : Run metadata displayed in the configuration table and JSON header.
            baseline       : Unperturbed baseline metrics on the evaluated split.
            inventory      : Node and edge feature ``(name, group)`` tuples.
            analysis       : Enabled method results and cross-method consensus rankings.
            merged_csv     : Per-feature merged rows for node and edge CSV exports.
            plot_filenames : Generated plot filenames relative to the plots directory.

        Returns:
            Path to the written Markdown report.
        """
        json_path = self._write_json({"unit": self.metric.unit, "primary_metric": self.primary_metric, "run": context, "baseline": baseline, "feature_inventory": inventory, "analysis": analysis})
        node_csv  = self._write_csv(IoNames.node_importance_file, merged_csv["node"])
        edge_csv  = self._write_csv(IoNames.edge_importance_file, merged_csv["edge"])

        document = MarkdownDoc("Graph Feature Importance")
        self._introduction(document)
        self._configuration_table(document, context, baseline)
        self._feature_inventory(document, inventory)

        if analysis["permutation"] is not None:
            self._perturbation_section(document, "Permutation importance", analysis["permutation"])
        if analysis["occlusion"] is not None:
            self._perturbation_section(document, "Occlusion (mean-ablation) importance", analysis["occlusion"])
        if analysis["gradient"] is not None:
            self._gradient_section(document, analysis["gradient"])
        if analysis["expected_gradients"] is not None:
            self._axis_section(document, "Expected gradients (SHAP)", ImportanceReportSettings.expected_gradients_description, analysis["expected_gradients"], "Path samples")
        if analysis["kernel_shap"] is not None:
            self._axis_section(document, "Kernel SHAP", ImportanceReportSettings.kernel_shap_description, analysis["kernel_shap"], "Coalition samples")

        self._consensus_section(document, analysis["consensus"])
        self._figures(document, plot_filenames)

        report_path = self.output_directory / IoNames.report_file
        document.save(report_path)

        self.logger.subsection(f"Feature importance report written to {report_path}")
        self.logger.subsection(f"Machine-readable results written to {json_path}")
        self.logger.subsection(f"Per-feature tables written to {node_csv} and {edge_csv}")
        return report_path
