"""Publication-quality inference plots, 3D animations, and Markdown reports."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses     import dataclass
from pathlib         import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy             as np
import torch
from matplotlib.animation        import FuncAnimation, PillowWriter
from matplotlib.artist           import Artist
from matplotlib.figure           import Figure
from mpl_toolkits.mplot3d.axes3d import Axes3D

from configuration.data.general      import CoordinateAxes
from configuration.inference.general import AnalysisAnimationStyle, AnalysisPlotStyle, PlotStyle
from configuration.shared            import IoNames
from tools.monitoring.logger         import Logger, NullLogger
from tools.reporting.markdown        import MarkdownDoc, MarkdownTable


@dataclass(frozen=True)
class RenderSettings:
    """Private defaults for headless Matplotlib rendering and report tables."""

    backend               : str             = "Agg"
    subsample_seed        : int             = 0
    section_heading_level : int             = 2
    table_alignment       : tuple[str, ...] = ("left", "right", "right", "right", "right", "right")
    breakdown_alignment   : tuple[str, ...] = ("left", "right", "right", "right", "right")
    overall_label         : str             = "overall"


class PublicationStyle:
    """Headless publication-style Matplotlib configuration helper."""

    @staticmethod
    def apply() -> None:
        """Select the headless Agg backend and apply the shared publication rcParams."""
        if matplotlib.get_backend().lower() != RenderSettings.backend.lower():
            matplotlib.use(RenderSettings.backend)
        plt.rcParams.update(dict(PlotStyle.rc))


class FigureWriter:
    """Base writer managing figure output directories, styling, and file saving."""

    def __init__(self, output_directory: Path | str, logger: Logger | NullLogger) -> None:
        """Create the output directory, apply publication styling, and reset tracking.

        Args:
            output_directory : Directory where rendered figures are written.
            logger           : Logger receiving generation summaries.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger

        self.generated : list[str] = []

        self.output_directory.mkdir(parents=True, exist_ok=True)
        PublicationStyle.apply()

    def _save(self, figure: Figure, filename: str) -> None:
        """Save one figure with tight layout, close it, and record its filename."""
        path = self.output_directory / filename
        figure.tight_layout()
        figure.savefig(path, bbox_inches="tight")
        plt.close(figure)
        self.generated.append(filename)


class AnalysisPlots(FigureWriter):
    """Generate per-coordinate diagnostic scatter, histogram, and 3D error plots."""

    def _predicted_vs_true(self, predictions: np.ndarray, targets: np.ndarray, scored: np.ndarray) -> None:
        """Save one predicted-versus-true scatter plot per spatial coordinate.

        Args:
            predictions : Physical predicted coordinates of shape ``(N, 3)``.
            targets     : Physical ground-truth coordinates of shape ``(N, 3)``.
            scored      : Boolean mask of shape ``(N, 3)`` selecting scored coordinates.
        """
        for index, name in enumerate(CoordinateAxes.names):
            rows             = scored[:, index]
            true_values      = targets[rows, index]
            predicted_values = predictions[rows, index]
            limits           = [min(true_values.min(), predicted_values.min()), max(true_values.max(), predicted_values.max())]

            figure, axis = plt.subplots(figsize=AnalysisPlotStyle.square_figure)
            axis.scatter(true_values, predicted_values, s=AnalysisPlotStyle.point_size, alpha=AnalysisPlotStyle.point_alpha, color=PlotStyle.primary_color, edgecolors="none")
            axis.plot(limits, limits, color=PlotStyle.accent_color, linewidth=AnalysisPlotStyle.line_width, linestyle="--")
            axis.set_xlabel(f"True {name} [{CoordinateAxes.unit}]")
            axis.set_ylabel(f"Predicted {name} [{CoordinateAxes.unit}]")
            axis.set_title(f"Predicted vs true {name}")
            axis.set_aspect("equal", adjustable="box")
            self._save(figure, IoNames.predicted_vs_true_figure.format(coordinate=name))

    def _residual_histograms(self, predictions: np.ndarray, targets: np.ndarray, scored: np.ndarray) -> None:
        """Save one residual distribution histogram per spatial coordinate."""
        for index, name in enumerate(CoordinateAxes.names):
            rows      = scored[:, index]
            residuals = predictions[rows, index] - targets[rows, index]

            figure, axis = plt.subplots(figsize=AnalysisPlotStyle.panel_figure)
            axis.hist(residuals, bins=AnalysisPlotStyle.bins, color=PlotStyle.primary_color, alpha=AnalysisPlotStyle.bar_alpha)
            axis.axvline(0.0, color=PlotStyle.accent_color, linewidth=AnalysisPlotStyle.line_width, linestyle="--")
            axis.set_xlabel(f"Residual {name} (predicted - true) [{CoordinateAxes.unit}]")
            axis.set_ylabel("Count")
            axis.set_title(f"Residual distribution {name}")
            self._save(figure, IoNames.residual_histogram_figure.format(coordinate=name))

    def _error_vs_true(self, predictions: np.ndarray, targets: np.ndarray, scored: np.ndarray) -> None:
        """Save one absolute-error-versus-true scatter plot per spatial coordinate."""
        for index, name in enumerate(CoordinateAxes.names):
            rows            = scored[:, index]
            true_values     = targets[rows, index]
            absolute_errors = np.abs(predictions[rows, index] - targets[rows, index])

            figure, axis = plt.subplots(figsize=AnalysisPlotStyle.panel_figure)
            axis.scatter(true_values, absolute_errors, s=AnalysisPlotStyle.point_size, alpha=AnalysisPlotStyle.point_alpha, color=PlotStyle.primary_color, edgecolors="none")
            axis.set_xlabel(f"True {name} [{CoordinateAxes.unit}]")
            axis.set_ylabel(f"Absolute error [{CoordinateAxes.unit}]")
            axis.set_title(f"Absolute error versus true {name}")
            self._save(figure, IoNames.error_vs_true_figure.format(coordinate=name))

    def _error_three_dimensional(self, targets: np.ndarray, distances: np.ndarray) -> None:
        """Save a 3D scatter plot of held-out coordinate error across detector volume."""
        x_axis, y_axis, z_axis = CoordinateAxes.names

        figure  = plt.figure(figsize=AnalysisPlotStyle.volume_figure)
        axis    = figure.add_subplot(projection="3d")
        scatter = axis.scatter(targets[:, 0], targets[:, 1], targets[:, 2], c=distances, cmap=AnalysisPlotStyle.colormap, s=AnalysisPlotStyle.volume_point_size, alpha=AnalysisPlotStyle.volume_alpha)
        axis.set_xlabel(f"{x_axis} [{CoordinateAxes.unit}]")
        axis.set_ylabel(f"{y_axis} [{CoordinateAxes.unit}]")
        axis.set_zlabel(f"{z_axis} [{CoordinateAxes.unit}]")
        axis.set_title("Spatial distribution of the error on held-out coordinates")
        figure.colorbar(scatter, ax=axis, shrink=AnalysisPlotStyle.colorbar_shrink, label=f"RMS error on held-out coordinates [{CoordinateAxes.unit}]")
        self._save(figure, IoNames.error_volume_figure)

    def run(self, predictions: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor) -> list[str]:
        """Render all static inference diagnostic plots for one dataset split.

        Args:
            predictions : Predicted vertex coordinates in physical units.
            targets     : Ground-truth vertex coordinates in physical units.
            scored      : Boolean mask selecting held-out coordinates per axis.

        Returns:
            List of generated image filenames relative to the output directory.
        """
        prediction_array = predictions.detach().cpu().numpy()
        target_array     = targets.detach().cpu().numpy()
        scored_array     = scored.detach().cpu().numpy()
        scored_count     = np.maximum(scored_array.sum(axis=1), 1.0)
        distances        = np.sqrt((((prediction_array - target_array) ** 2) * scored_array).sum(axis=1) / scored_count)

        self._predicted_vs_true(prediction_array, target_array, scored_array)
        self._residual_histograms(prediction_array, target_array, scored_array)
        self._error_vs_true(prediction_array, target_array, scored_array)
        self._error_three_dimensional(target_array, distances)

        self.logger.subsection(f"Generated {len(self.generated)} analysis plots in {self.output_directory}")
        return self.generated


class AnalysisAnimations(FigureWriter):
    """Render rotating 3D GIF animations of predictions and spatial error."""

    def _subsample(self, predictions: np.ndarray, targets: np.ndarray, scored: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Cap the animated point count using a deterministic uniform subsample."""
        if predictions.shape[0] <= AnalysisAnimationStyle.maximum_points:
            return predictions, targets, scored

        generator = np.random.default_rng(RenderSettings.subsample_seed)
        selection = generator.choice(predictions.shape[0], size=AnalysisAnimationStyle.maximum_points, replace=False)
        return predictions[selection], targets[selection], scored[selection]

    def _rotating_predictions(self, predictions: np.ndarray, targets: np.ndarray) -> None:
        """Render a rotating 3D scatter GIF comparing true and predicted vertices."""
        figure = plt.figure(figsize=AnalysisPlotStyle.volume_figure)
        axis   = figure.add_subplot(projection="3d")
        axis.scatter(targets[:, 0], targets[:, 1], targets[:, 2], s=AnalysisAnimationStyle.point_size, alpha=AnalysisAnimationStyle.point_alpha, color=PlotStyle.primary_color, label="True")
        axis.scatter(predictions[:, 0], predictions[:, 1], predictions[:, 2], s=AnalysisAnimationStyle.point_size, alpha=AnalysisAnimationStyle.point_alpha, color=PlotStyle.accent_color, label="Predicted")
        self._label_volume(axis, "Predicted versus true vertices")
        axis.legend(loc="upper left", bbox_to_anchor=AnalysisAnimationStyle.legend_anchor, frameon=False)

        self._spin(figure, axis, IoNames.rotating_prediction_animation)

    def _rotating_error(self, targets: np.ndarray, distances: np.ndarray) -> None:
        """Render a rotating 3D scatter GIF colored by held-out coordinate error."""
        figure  = plt.figure(figsize=AnalysisPlotStyle.volume_figure)
        axis    = figure.add_subplot(projection="3d")
        scatter = axis.scatter(targets[:, 0], targets[:, 1], targets[:, 2], c=distances, cmap=AnalysisPlotStyle.colormap, s=AnalysisAnimationStyle.error_point_size, alpha=AnalysisPlotStyle.volume_alpha)
        self._label_volume(axis, "Error on held-out coordinates over the detector volume")
        figure.colorbar(scatter, ax=axis, shrink=AnalysisPlotStyle.colorbar_shrink, label=f"RMS error on held-out coordinates [{CoordinateAxes.unit}]")

        self._spin(figure, axis, IoNames.rotating_error_animation)

    def _label_volume(self, axis: Axes3D, title: str) -> None:
        """Apply physical coordinate axis labels and title to a 3D axes."""
        x_axis, y_axis, z_axis = CoordinateAxes.names
        axis.set_xlabel(f"{x_axis} [{CoordinateAxes.unit}]")
        axis.set_ylabel(f"{y_axis} [{CoordinateAxes.unit}]")
        axis.set_zlabel(f"{z_axis} [{CoordinateAxes.unit}]")
        axis.set_title(title)

    def _spin(self, figure: Figure, axis: Axes3D, filename: str) -> None:
        """Animate a full azimuth rotation, write the GIF, and close the figure."""
        animation = FuncAnimation(figure, lambda frame_index: self._turn(axis, frame_index), frames=AnalysisAnimationStyle.frames, blit=False)
        animation.save(self.output_directory / filename, writer=PillowWriter(fps=AnalysisAnimationStyle.frames_per_second), dpi=AnalysisAnimationStyle.frame_dpi)
        self.generated.append(filename)
        plt.close(figure)

    def _turn(self, axis: Axes3D, frame_index: int) -> list[Artist]:
        """Update the 3D camera azimuth for one animation frame."""
        axis.view_init(elev=AnalysisAnimationStyle.elevation, azim=frame_index * (AnalysisAnimationStyle.full_turn / AnalysisAnimationStyle.frames))
        return []

    def run(self, predictions: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor) -> list[str]:
        """Render all rotating 3D animations for one dataset split.

        Args:
            predictions : Predicted vertex coordinates in physical units.
            targets     : Ground-truth vertex coordinates in physical units.
            scored      : Boolean mask selecting held-out coordinates per axis.

        Returns:
            List of generated animation filenames relative to the output directory.
        """
        prediction_array, target_array, scored_array = self._subsample(predictions.detach().cpu().numpy(), targets.detach().cpu().numpy(), scored.detach().cpu().numpy())
        scored_count                                 = np.maximum(scored_array.sum(axis=1), 1.0)
        distances                                    = np.sqrt((((prediction_array - target_array) ** 2) * scored_array).sum(axis=1) / scored_count)

        self._rotating_predictions(prediction_array, target_array)
        self._rotating_error(target_array, distances)

        self.logger.subsection(f"Generated {len(self.generated)} analysis animations in {self.output_directory}")
        return self.generated


class AnalysisReport:
    """Assemble the multi-split Markdown inference analysis report."""

    def __init__(self, output_directory: Path | str, logger: Logger | NullLogger) -> None:
        """Configure report destination directory and logger.

        Args:
            output_directory : Analysis directory receiving the Markdown report.
            logger           : Logger receiving report output notices.
        """
        self.output_directory = Path(output_directory)
        self.logger           = logger

    def _metric_table(self, document: MarkdownDoc, metrics: Mapping[str, float | int]) -> None:
        """Append the per-axis metric table and 3D RMS summary block to the document.

        Args:
            document : Markdown document builder updated in place.
            metrics  : Evaluation metrics mapping produced by ``InferenceMetrics``.
        """
        unit    = CoordinateAxes.unit
        columns = ["Coord", f"MAE [{unit}]", f"RMSE [{unit}]", f"Median [{unit}]", f"Bias [{unit}]", "R2"]
        table   = MarkdownTable(columns, align=RenderSettings.table_alignment)

        for name in CoordinateAxes.names:
            table.add_row(name, f"{metrics[f'mae_{name}']:.4f}", f"{metrics[f'rmse_{name}']:.4f}", f"{metrics[f'median_{name}']:.4f}", f"{metrics[f'bias_{name}']:.4f}", f"{metrics[f'r2_{name}']:.4f}")

        table.add_row(RenderSettings.overall_label, f"{metrics['mae']:.4f}", f"{metrics['rmse']:.4f}", f"{metrics['median_error']:.4f}", f"{metrics['bias']:.4f}", f"{metrics['r2']:.4f}")
        document.table(table)

        document.kv_table({
            "rms_3d" : f"{metrics['rms_3d']:.4f}",
            "count"  : metrics["count"],
            **{f"count_{name}": metrics[f"count_{name}"] for name in CoordinateAxes.names},
        }, header=("Metric", "Value"))

        breakdown_columns = ["Held-out axes", "Count", f"3D RMS [{unit}]", f"Euclidean mean [{unit}]", f"Euclidean median [{unit}]"]
        breakdown         = MarkdownTable(breakdown_columns, align=RenderSettings.breakdown_alignment)
        axis_count        = len(CoordinateAxes.names)

        for count in range(1, axis_count + 1):
            rms_key     = f"rms_3d_k{count}"
            rms_cell    = f"{metrics[rms_key]:.4f}" if rms_key in metrics else None
            mean_cell   = f"{metrics['euclidean_k3_mean']:.4f}"   if count == axis_count and "euclidean_k3_mean"   in metrics else None
            median_cell = f"{metrics['euclidean_k3_median']:.4f}" if count == axis_count and "euclidean_k3_median" in metrics else None
            breakdown.add_row(f"k = {count}", metrics[f"count_k{count}"], rms_cell, mean_cell, median_cell)

        document.table(breakdown)
        document.paragraph("Each axis is scored only on the events whose coordinate on that axis lies on a lattice plane held out of training; rms_3d is the square root of the sum of the three per-axis mean squared errors.")

    def build(self, per_split_results: Mapping[str, Mapping[str, object]]) -> Path:
        """Write the combined Markdown inference report across evaluated splits.

        Args:
            per_split_results : Mapping from split name to metrics, plots, and animations.

        Returns:
            Path to the written Markdown analysis report.
        """
        document = MarkdownDoc("Inference Analysis")

        for split_name, payload in per_split_results.items():
            document.heading(f"Split: {split_name}", level=RenderSettings.section_heading_level)
            self._metric_table(document, payload["metrics"])

            for filename in list(payload["plots"]) + list(payload["animations"]):
                document.image(filename, f"{split_name}/{filename}")

        report_path = self.output_directory / IoNames.analysis_report_file
        document.save(report_path)
        self.logger.subsection(f"Analysis report written to {report_path}")
        return report_path
