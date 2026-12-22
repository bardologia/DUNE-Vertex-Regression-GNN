"""Publication-quality plotting and Markdown/CSV/JSON reporting for physics sweeps."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy             as np
from matplotlib.axes import Axes

from configuration.data.general      import CoordinateAxes
from configuration.inference.general import PlotStyle
from configuration.shared            import IoNames
from configuration.sweep.general     import SweepMetrics, SweepPlotStyle
from pipelines.inference.report      import FigureWriter
from tools.monitoring.logger         import Logger
from tools.reporting.markdown        import MarkdownDoc, MarkdownTable


@dataclass(frozen=True)
class _SweepReportDefaults:
    """Private plotting and serialization literals for sweep reports."""

    plot_backend           : str                 = "Agg"
    baseline_marker        : str                 = "*"
    line_marker            : str                 = "o"
    baseline_legend_anchor : tuple[float, float] = (1.0, 1.02)
    line_legend_anchor     : tuple[float, float] = (1.02, 1.0)
    line_legend_columns    : int                 = 2
    rms_metric_key         : str                 = "rms_3d"
    axis_column_count      : int                 = 2


class SweepPlots(FigureWriter):
    """Render one-plot-per-file heatmaps and cross-section curves for a physics sweep."""

    def __init__(self, output_directory: Path | str, logger: Logger) -> None:
        """Activate the headless Agg backend and initialize the figure writer.

        Args:
            output_directory : Directory where sweep PNG figures are written.
            logger           : Logger reporting generated figure counts.
        """
        matplotlib.use(_SweepReportDefaults.plot_backend)
        super().__init__(output_directory, logger)

    def _annotate_heatmap(self, axis: Axes, grid: np.ndarray) -> None:
        """Overlay formatted metric values on every finite heatmap cell."""
        finite   = grid[np.isfinite(grid)]
        midpoint = (finite.min() + finite.max()) / 2 if finite.size else 0.0

        for row in range(grid.shape[0]):
            for column in range(grid.shape[1]):
                value = grid[row, column]
                if not np.isfinite(value):
                    continue
                colour = SweepPlotStyle.light_text_color if value < midpoint else SweepPlotStyle.dark_text_color
                axis.text(column, row, f"{value:.2f}", ha="center", va="center", fontsize=SweepPlotStyle.annotation_size, color=colour)

    def _baseline_index(self, axis_values: np.ndarray, baseline_value: float) -> float | None:
        """Interpolate a baseline coordinate into heatmap index space when inside bounds."""
        if baseline_value < axis_values.min() or baseline_value > axis_values.max():
            return None
        return float(np.interp(baseline_value, axis_values, np.arange(len(axis_values))))

    def _mark_baseline(self, axis: Axes) -> None:
        """Draw the training baseline star marker and place its legend outside the heatmap."""
        scale_index      = self._baseline_index(self.scale_values, self.baseline_scale)
        efficiency_index = self._baseline_index(self.efficiency_values, self.baseline_efficiency)
        if scale_index is None or efficiency_index is None:
            return

        axis.scatter(
            [scale_index],
            [efficiency_index],
            marker     = _SweepReportDefaults.baseline_marker,
            s          = SweepPlotStyle.baseline_marker_size,
            facecolors = "none",
            edgecolors = PlotStyle.accent_color,
            linewidths = SweepPlotStyle.baseline_line_width,
            label      = "training baseline",
        )
        axis.legend(loc="lower right", bbox_to_anchor=_SweepReportDefaults.baseline_legend_anchor, frameon=False, fontsize=SweepPlotStyle.legend_font_size)

    def _heatmap(self, grid: np.ndarray, metric_label: str, filename: str, cmap: str) -> None:
        """Render and save one two-dimensional metric heatmap over scale and efficiency.

        Args:
            grid         : Two-dimensional array of shape ``(n_efficiency, n_scale)``.
            metric_label : Axis and colorbar label including units.
            filename     : Output image filename within ``self.output_directory``.
            cmap         : Matplotlib colormap name.
        """
        figure, axis = plt.subplots(figsize=SweepPlotStyle.heatmap_figure)
        image        = axis.imshow(grid, origin="lower", aspect="auto", cmap=cmap, interpolation="nearest")

        axis.set_xticks(np.arange(len(self.scale_values)))
        axis.set_yticks(np.arange(len(self.efficiency_values)))
        axis.set_xticklabels([f"{value:g}" for value in self.scale_values], rotation=SweepPlotStyle.tick_rotation, ha="right")
        axis.set_yticklabels([f"{value:g}" for value in self.efficiency_values])
        axis.set_xlabel(SweepPlotStyle.scale_label)
        axis.set_ylabel(SweepPlotStyle.efficiency_label)
        axis.set_title(metric_label, loc="left")
        axis.grid(False)

        if self.annotate:
            self._annotate_heatmap(axis, grid)
        self._mark_baseline(axis)

        figure.colorbar(image, ax=axis, shrink=SweepPlotStyle.colorbar_shrink, label=metric_label)
        self._save(figure, filename)

    def _lines(self, x_values: np.ndarray, series_values: np.ndarray, curves: np.ndarray, colormap: str, x_label: str, series_label: str, title: str, filename: str) -> None:
        """Render and save one cross-section family of 3D RMS error curves.

        Args:
            x_values      : Horizontal axis grid values.
            series_values : Constant-parameter values indexing each curve.
            curves        : Two-dimensional array of shape ``(len(series_values), len(x_values))``.
            colormap      : Matplotlib colormap name sampled across series.
            x_label       : Horizontal axis label.
            series_label  : Legend title naming the held parameter.
            title         : Plot title.
            filename      : Output image filename within ``self.output_directory``.
        """
        figure, axis = plt.subplots(figsize=SweepPlotStyle.line_figure)
        colours      = matplotlib.colormaps[colormap](np.linspace(*SweepPlotStyle.colormap_range, len(series_values)))

        for index, series_value in enumerate(series_values):
            axis.plot(x_values, curves[index], marker=_SweepReportDefaults.line_marker, markersize=SweepPlotStyle.marker_size, linewidth=SweepPlotStyle.line_width, color=colours[index], label=f"{series_value:g}")

        axis.set_xlabel(x_label)
        axis.set_ylabel(f"3D RMS error [{CoordinateAxes.unit}]")
        axis.set_title(title)
        axis.legend(title=series_label, fontsize=SweepPlotStyle.legend_font_size, title_fontsize=SweepPlotStyle.legend_font_size, ncol=_SweepReportDefaults.line_legend_columns, loc="upper left", bbox_to_anchor=_SweepReportDefaults.line_legend_anchor, frameon=False)
        self._save(figure, filename)

    def run(self, scale_values: Sequence[float] | np.ndarray, efficiency_values: Sequence[float] | np.ndarray, metric_grids: Mapping[str, np.ndarray], baseline: tuple[float, float], annotate: bool) -> list[str]:
        """Generate all sweep heatmaps and 3D RMS cross-section plots.

        Args:
            scale_values      : Ordered scale-factor axis values.
            efficiency_values : Ordered detection-efficiency axis values.
            metric_grids      : Mapping from metric key to ``(n_efficiency, n_scale)`` grid.
            baseline          : Training ``(scale_factor, detection_efficiency)`` reference point.
            annotate          : Whether to print numeric values inside heatmap cells.

        Returns:
            List of generated plot filenames.
        """
        self.scale_values        = np.asarray(scale_values, dtype=np.float64)
        self.efficiency_values   = np.asarray(efficiency_values, dtype=np.float64)
        self.baseline_scale      = float(baseline[0])
        self.baseline_efficiency = float(baseline[1])
        self.annotate            = annotate

        for metric_key, metric_label, cmap in SweepPlotStyle.heatmaps:
            if metric_key not in metric_grids:
                continue
            self._heatmap(metric_grids[metric_key], metric_label, IoNames.heatmap_figure.format(metric=metric_key), cmap)

        rms_3d = metric_grids[_SweepReportDefaults.rms_metric_key]
        self._lines(self.scale_values, self.efficiency_values, rms_3d, SweepPlotStyle.lines_vs_scale_colormap, SweepPlotStyle.scale_label, SweepPlotStyle.efficiency_label, "3D RMS error versus light scale factor", IoNames.rms_3d_vs_scale_figure)
        self._lines(self.efficiency_values, self.scale_values, rms_3d.T, SweepPlotStyle.lines_vs_efficiency_colormap, SweepPlotStyle.efficiency_label, SweepPlotStyle.scale_label, "3D RMS error versus detection efficiency", IoNames.rms_3d_vs_efficiency_figure)

        self.logger.subsection(f"Generated {len(self.generated)} sweep plots in {self.output_directory}")
        return self.generated


class SweepReport:
    """Persist sweep results as JSON, CSV, and a structured Markdown report.

    Attributes:
        output_directory : Destination directory for report and table files.
        logger           : Logger reporting written output paths.
    """

    def __init__(self, output_directory: Path | str, logger: Logger) -> None:
        """Initialize the sweep report writer and ensure ``output_directory`` exists.

        Args:
            output_directory : Directory where sweep report artifacts are saved.
            logger           : Logger instance for output notifications.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger
        self.output_directory.mkdir(parents=True, exist_ok=True)

    def _write_json(self, context: Mapping[str, Any], records: Sequence[Mapping[str, Any]]) -> Path:
        """Write sweep metadata and per-cell records to ``results.json``."""
        payload = {
            "unit"    : CoordinateAxes.unit,
            "run"     : context,
            "results" : list(records),
        }
        path = self.output_directory / IoNames.results_file
        path.write_text(json.dumps(payload, indent=IoNames.json_indent), encoding="utf-8")
        return path

    def _write_csv(self, records: Sequence[Mapping[str, Any]]) -> Path:
        """Write flat per-cell sweep metrics to ``results.csv``."""
        path = self.output_directory / IoNames.sweep_results_table
        with open(path, "w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(SweepMetrics.csv_columns)
            for record in records:
                metrics = record["metrics"]
                row     = [record["scale_factor"], record["detection_efficiency"]] + [metrics[column] for column in SweepMetrics.csv_columns[_SweepReportDefaults.axis_column_count :]]
                writer.writerow(row)
        return path

    def _configuration_table(self, document: MarkdownDoc, context: Mapping[str, Any]) -> None:
        """Append the sweep run configuration key-value table to ``document``."""
        document.heading("Configuration", level=2)
        document.kv_table({
            "Run directory"       : context["run_directory"],
            "Model"               : context["model_name"],
            "Checkpoint"          : context["checkpoint"],
            "Evaluated split"     : context["split"],
            "Split events"        : context["split_event_count"],
            "Baseline scale"      : context["baseline_scale"],
            "Baseline efficiency" : context["baseline_efficiency"],
            "Efficiency seed"     : context["efficiency_seed"],
            "Normalization stats" : "training split (reused)",
            "Grid cells"          : context["grid_cells"],
        })

    def _specification_table(self, document: MarkdownDoc, context: Mapping[str, Any]) -> None:
        """Append the sweep axis bounds and grid values table to ``document``."""
        document.heading("Sweep grid", level=2)
        table = MarkdownTable(["Axis", "Minimum", "Maximum", "Step", "Points", "Values"], align=["left", "right", "right", "right", "right", "left"])
        for axis in context["axes"]:
            table.add_row(axis["name"], f"{axis['minimum']:g}", f"{axis['maximum']:g}", f"{axis['step']:g}", axis["count"], ", ".join(f"{value:g}" for value in axis["values"]))
        document.table(table)

    def _highlights(self, document: MarkdownDoc, records: Sequence[Mapping[str, Any]]) -> None:
        """Append the best and worst 3D RMS grid cells to ``document``."""
        ranked = sorted(records, key=lambda record: record["metrics"][_SweepReportDefaults.rms_metric_key])
        best   = ranked[0]
        worst  = ranked[-1]

        document.heading("Highlights", level=2)
        document.kv_table({
            "Best 3D RMS error [m]"  : f"{best['metrics'][_SweepReportDefaults.rms_metric_key]:.4f} at scale={best['scale_factor']:g}, efficiency={best['detection_efficiency']:g}",
            "Worst 3D RMS error [m]" : f"{worst['metrics'][_SweepReportDefaults.rms_metric_key]:.4f} at scale={worst['scale_factor']:g}, efficiency={worst['detection_efficiency']:g}",
        }, code_keys=False)

    def _results_table(self, document: MarkdownDoc, records: Sequence[Mapping[str, Any]]) -> None:
        """Append the per-cell evaluation metrics table to ``document``.

        Args:
            document : Markdown document builder updated in place.
            records  : Evaluated sweep grid cell records with scale, efficiency, and metrics.
        """
        document.heading("Per-cell metrics", level=2)
        table = MarkdownTable(
            ["Scale", "Efficiency", "Count", "MAE [m]", "RMSE [m]", "3D RMS [m]", "R2"],
            align=["right", "right", "right", "right", "right", "right", "right"],
        )
        for record in records:
            metrics = record["metrics"]
            table.add_row(
                f"{record['scale_factor']:g}",
                f"{record['detection_efficiency']:g}",
                metrics["count"],
                f"{metrics['mae']:.4f}",
                f"{metrics['rmse']:.4f}",
                f"{metrics['rms_3d']:.4f}",
                f"{metrics['r2']:.4f}",
            )
        document.table(table)

    def _plots(self, document: MarkdownDoc, plot_filenames: Sequence[str]) -> None:
        """Append image links for every generated sweep figure to ``document``."""
        document.heading("Figures", level=2)
        for filename in plot_filenames:
            document.image(filename, f"{IoNames.plots_dir}/{filename}")

    def build(self, context: Mapping[str, Any], records: Sequence[Mapping[str, Any]], plot_filenames: Sequence[str]) -> Path:
        """Write JSON, CSV, and Markdown sweep outputs and return the report path.

        Args:
            context        : Run metadata and serialized axis specifications.
            records        : Per-cell sweep records produced by the pipeline.
            plot_filenames : Ordered list of generated plot filenames under ``plots/``.

        Returns:
            Path to the written Markdown report.
        """
        json_path = self._write_json(context, records)
        csv_path  = self._write_csv(records)

        document = MarkdownDoc("Energy and Efficiency Sweep")
        document.paragraph("Robustness of a trained DUNE-GNN checkpoint when the held-out split is regenerated under different prompt-light scale factors and binomial detection efficiencies. The split membership and the training-split normalization statistics are held fixed; only the photon-counting physics varies.")

        self._configuration_table(document, context)
        self._specification_table(document, context)
        self._highlights(document, records)
        self._results_table(document, records)
        self._plots(document, plot_filenames)

        report_path = self.output_directory / IoNames.report_file
        document.save(report_path)

        self.logger.subsection(f"Sweep report written to {report_path}")
        self.logger.subsection(f"Results written to {csv_path} and {json_path}")
        return report_path
