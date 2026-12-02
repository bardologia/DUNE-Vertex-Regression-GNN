"""Checkpoint-backed vertex prediction and held-out metric evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses     import dataclass
from pathlib         import Path

import numpy as np
import torch
from torch                  import nn
from torch_geometric.loader import DataLoader as GraphDataLoader

from configuration.data.general         import CoordinateAxes
from configuration.inference.general    import ErrorQuantiles
from pipelines.dataset.normalization    import NormalizationStats
from pipelines.shared.coordinate_errors import CoordinateErrors
from tools.monitoring.logger            import Logger, NullLogger
from tools.monitoring.tracker           import Tracker


@dataclass(frozen=True)
class MetricsDisplay:
    """Table layout defaults for logged inference metrics."""

    columns       : tuple[str, ...] = ("Coord", "MAE", "RMSE", "Median", "Bias", "R2")
    overall_label : str             = "overall"
    default_stage : str             = "test"


class Predictor:
    """Load a trained model checkpoint and produce denormalized vertex predictions."""

    def __init__(self, model: nn.Module, checkpoint_path: Path | str, stats: NormalizationStats, device: str | torch.device, logger: Logger | NullLogger) -> None:
        """Store model, checkpoint path, normalization statistics, device, and logger.

        Args:
            model           : Unloaded GNN model instance matching the checkpoint weights.
            checkpoint_path : Path to the serialized training checkpoint file.
            stats           : Training-split normalization statistics for target denormalization.
            device          : Target execution device for inference.
            logger          : Logger receiving checkpoint and prediction summaries.
        """
        self.model           = model.to(device)
        self.checkpoint_path = Path(checkpoint_path)
        self.stats           = stats
        self.device          = device
        self.logger          = logger

    def prepare(self) -> Predictor:
        """Load checkpoint weights, freeze gradients, and set evaluation mode.

        Returns:
            This prepared predictor instance.
        """
        checkpoint = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
        self.model.load_state_dict(checkpoint["params"])
        self.model.eval()
        self.model.requires_grad_(False)

        self.logger.section("[Checkpoint]")
        self.logger.kv_table({
            "Path"   : str(self.checkpoint_path),
            "Epoch"  : checkpoint["epoch"],
            "Device" : self.device,
        })
        return self

    def _denormalize(self, target: torch.Tensor) -> torch.Tensor:
        """Map normalized target coordinates back to physical detector units."""
        return self.stats.target.inverse_torch(target, self.device)

    def predict(self, loader: GraphDataLoader) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run batched inference and return physical predictions, targets, and scored masks.

        Args:
            loader : Graph data loader yielding batches to evaluate.

        Returns:
            Tuple of stacked prediction, target, and boolean scored-coordinate tensors on CPU.
        """
        prediction_segments : list[torch.Tensor] = []
        target_segments     : list[torch.Tensor] = []
        scored_segments     : list[torch.Tensor] = []

        with torch.no_grad():
            for data in loader:
                data        = data.to(self.device, non_blocking=True)
                predictions = self.model(data)

                prediction_segments.append(self._denormalize(predictions).cpu())
                target_segments.append(self._denormalize(data.y).cpu())
                scored_segments.append(data.scored.bool().cpu())

        predictions = torch.cat(prediction_segments)
        targets     = torch.cat(target_segments)
        scored      = torch.cat(scored_segments)

        self.logger.subsection(f"Predicted {len(predictions)} events")
        return predictions, targets, scored


class InferenceMetrics:
    """Compute, log, and display held-out coordinate error metrics."""

    def __init__(self, logger: Logger | NullLogger, tracker: Tracker | None = None) -> None:
        """Bind the logger and optional metric tracker.

        Args:
            logger  : Logger receiving metric tables and 3D RMS summaries.
            tracker : Optional experiment tracker for scalar metric logging.
        """
        self.logger  = logger
        self.tracker = tracker

    def _per_coordinate(self, difference: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor) -> dict[str, float | int]:
        """Compute per-axis MAE, RMSE, median, spread, bias, p90, R2, and counts.

        Args:
            difference : Residual tensor ``predictions - targets`` in physical units.
            targets    : Ground-truth vertex coordinates in physical units.
            scored     : Boolean mask selecting held-out coordinates per axis.

        Returns:
            Mapping of per-axis metric keys and 3D RMS error to scalar values.
        """
        results : dict[str, float | int] = CoordinateErrors().update(difference, scored).results()

        for index, name in enumerate(CoordinateAxes.names):
            rows     = scored[:, index]
            residual = difference[rows, index]
            absolute = residual.abs()
            truth    = targets[rows, index]

            residual_sum_of_squares = torch.sum(residual ** 2).item()
            total_sum_of_squares    = torch.sum((truth - truth.mean()) ** 2).item()
            r_squared               = 1 - (residual_sum_of_squares / total_sum_of_squares) if total_sum_of_squares > 0 else float("nan")

            results[f"count_{name}"]  = int(rows.sum().item())
            results[f"median_{name}"] = float(absolute.median().item())
            results[f"std_{name}"]    = float(absolute.std(correction=0).item())
            results[f"bias_{name}"]   = float(residual.mean().item())
            results[f"p90_{name}"]    = float(torch.quantile(absolute, ErrorQuantiles.p90).item())
            results[f"r2_{name}"]     = float(r_squared)

        return results

    def _by_held_axes(self, difference: torch.Tensor, scored: torch.Tensor) -> dict[str, float | int]:
        """Break down event counts, 3D RMS error, and exact 3D Euclidean error by held-out axis count.

        Args:
            difference : Residual tensor ``predictions - targets`` in physical units.
            scored     : Boolean mask selecting held-out coordinates per axis.

        Returns:
            Mapping of flat scalar metrics keyed by held-out axis count ``k``.
        """
        axis_count = len(CoordinateAxes.names)
        held_count = scored.sum(dim=1)
        results    : dict[str, float | int] = {}

        for count in range(1, axis_count + 1):
            mask                       = held_count == count
            results[f"count_k{count}"] = int(mask.sum().item())

            if mask.any() and (scored[mask].sum(dim=0) > 0).all():
                results[f"rms_3d_k{count}"] = CoordinateErrors().update(difference[mask], scored[mask]).results()["rms_3d"]

            if count == axis_count and mask.any():
                norms                          = torch.linalg.norm(difference[mask], dim=1)
                results["euclidean_k3_mean"]   = float(norms.mean().item())
                results["euclidean_k3_median"] = float(norms.median().item())

        return results

    def display(self, stage: str, results: Mapping[str, float | int]) -> None:
        """Log a formatted coordinate metric table and 3D RMS summary.

        Args:
            stage   : Split or evaluation stage label shown in log headers.
            results : Metric mapping produced by ``compute``.
        """
        rows : list[dict[str, float | int | str]] = []
        for name in CoordinateAxes.names:
            rows.append({
                "Coord"  : name,
                "MAE"    : results[f"mae_{name}"],
                "RMSE"   : results[f"rmse_{name}"],
                "Median" : results[f"median_{name}"],
                "Bias"   : results[f"bias_{name}"],
                "R2"     : results[f"r2_{name}"],
            })

        rows.append({
            "Coord"  : MetricsDisplay.overall_label,
            "MAE"    : results["mae"],
            "RMSE"   : results["rmse"],
            "Median" : results["median_error"],
            "Bias"   : results["bias"],
            "R2"     : results["r2"],
        })

        self.logger.metrics_table(rows, MetricsDisplay.columns, title=f"{stage} metrics (each axis scored on its held-out coordinates)")
        self.logger.subsection(f"{stage} 3D RMS error: {results['rms_3d']:.4f} {CoordinateAxes.unit}")

    def compute(self, predictions: torch.Tensor, targets: torch.Tensor, scored: torch.Tensor, stage: str = MetricsDisplay.default_stage) -> dict[str, float | int]:
        """Evaluate pooled and per-axis vertex errors on held-out coordinates.

        Args:
            predictions : Predicted vertex coordinates in physical units.
            targets     : Ground-truth vertex coordinates in physical units.
            scored      : Boolean mask selecting held-out coordinates per axis.
            stage       : Stage or split name used for logging and tracking.

        Returns:
            Dictionary of pooled, per-coordinate, and 3D RMS scalar metrics.
        """
        difference = predictions - targets
        pooled     = difference[scored]
        centred    = (targets - (targets * scored).sum(dim=0, keepdim=True) / scored.sum(dim=0, keepdim=True))[scored]

        residual_sum_of_squares = torch.sum(pooled ** 2).item()
        total_sum_of_squares    = torch.sum(centred ** 2).item()
        r_squared               = 1 - (residual_sum_of_squares / total_sum_of_squares) if total_sum_of_squares > 0 else float("nan")

        results : dict[str, float | int] = {
            "count"        : int(predictions.shape[0]),
            "mae"          : float(pooled.abs().mean().item()),
            "rmse"         : float(np.sqrt((pooled ** 2).mean().item())),
            "r2"           : float(r_squared),
            "median_error" : float(pooled.abs().median().item()),
            "bias"         : float(pooled.mean().item()),
        }
        results.update(self._per_coordinate(difference, targets, scored))
        results.update(self._by_held_axes(difference, scored))

        if self.tracker is not None:
            self.tracker.log_metrics(f"inference_{stage}", results, step=0)

        self.display(stage, results)
        return results
