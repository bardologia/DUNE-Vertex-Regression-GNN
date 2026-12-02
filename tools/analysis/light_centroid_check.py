"""Diagnostic check correlating photon-weighted sensor centroids with true vertex positions."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from configuration.data.general      import CoordinateAxes, DataConfig
from configuration.shared            import IoNames
from configuration.tools             import LightCentroidSettings
from pipelines.dataset.parquet_store import ParquetEventReader
from tools.monitoring.logger         import Logger


class LightCentroidCheck:
    """Computes linear correlations between light-weighted centroids and event coordinates."""

    def __init__(self, store_directory: str | Path, logger: Logger) -> None:
        """Initialize the centroid diagnostic for a Parquet event store.

        Args:
            store_directory : Directory containing the canonical Parquet store tables.
            logger          : Logger receiving geometry and regression summary tables.
        """
        self.store_directory = Path(store_directory)
        self.logger          = logger

        self.positions : np.ndarray | None = None
        self.light     : np.ndarray | None = None
        self.targets   : np.ndarray | None = None

    def _load(self) -> None:
        """Load channel coordinates, light matrix, and event target arrays from Parquet."""
        reader = ParquetEventReader(self.store_directory).load_store()

        self.positions = reader.geometry_frame[list(CoordinateAxes.names)].to_numpy(dtype=np.float64)
        self.light     = reader.light_matrix.astype(np.float64)
        self.targets   = reader.event_targets.astype(np.float64)

    def _report_geometry(self) -> None:
        """Log channel count, event count, and spatial coordinate extents."""
        ranges = {f"Range {axis}": f"[{self.positions[:, index].min():.2f}, {self.positions[:, index].max():.2f}]" for index, axis in enumerate(CoordinateAxes.names)}

        self.logger.section("[Light Centroid Check]")
        self.logger.kv_table({"Channels": self.positions.shape[0], "Events": self.light.shape[0], **ranges}, title="Store")

    def _report_full_detector(self) -> None:
        """Evaluate light-centroid accuracy across all detector channels."""
        full_mask        = np.ones(self.positions.shape[0], dtype=bool)
        centroid, weight = self._centroid(full_mask)
        self._report_centroid("Full detector", centroid, weight > 0)

    def _report_barrel_only(self) -> None:
        """Evaluate light-centroid accuracy excluding endcap faces near extreme z."""
        extreme     = float(np.max(np.abs(self.positions[:, 2])))
        barrel_mask = np.abs(self.positions[:, 2]) < (extreme - LightCentroidSettings.face_margin)

        centroid, weight = self._centroid(barrel_mask)
        self._report_centroid(f"Endcap faces excluded (|z| < {extreme - LightCentroidSettings.face_margin:.2f}, {int(barrel_mask.sum())} channels)", centroid, weight > 0)

    def _centroid(self, channel_mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Compute per-event photon-weighted centroid coordinates and total light weights."""
        light     = self.light[:, channel_mask]
        positions = self.positions[channel_mask]
        weight    = light.sum(axis=1, keepdims=True)
        return (light @ positions) / np.maximum(weight, LightCentroidSettings.weight_floor), weight[:, 0]

    def _axis_row(self, axis: str, centroid_values: np.ndarray, target_values: np.ndarray) -> dict[str, str]:
        """Compute correlation, linear fit, and MAE metrics along one coordinate axis."""
        pearson_r        = float(np.corrcoef(centroid_values, target_values)[0, 1])
        slope, intercept = np.polyfit(centroid_values, target_values, 1)

        return {
            "Axis"          : axis,
            "Pearson r"     : f"{pearson_r:.4f}",
            "Fit slope"     : f"{float(slope):.4f}",
            "Fit intercept" : f"{float(intercept):.4f}",
            "MAE raw"       : f"{float(np.mean(np.abs(centroid_values - target_values))):.4f}",
            "MAE fitted"    : f"{float(np.mean(np.abs((slope * centroid_values + intercept) - target_values))):.4f}",
            "Target std"    : f"{float(target_values.std()):.4f}",
        }

    def _report_centroid(self, title: str, centroid: np.ndarray, valid: np.ndarray) -> None:
        """Log per-axis centroid statistics over events with nonzero light."""
        lit_centroid = centroid[valid]
        lit_targets  = self.targets[valid]

        rows = [self._axis_row(axis, lit_centroid[:, index], lit_targets[:, index]) for index, axis in enumerate(CoordinateAxes.names)]

        self.logger.subsection(f"{title}: {int(valid.sum())}/{len(valid)} events carry light")
        self.logger.metrics_table(rows, list(rows[0]), title=title)

    def run(self) -> None:
        """Load store arrays and log full-detector and barrel-only centroid diagnostics."""
        self._load()
        self._report_geometry()
        self._report_full_detector()
        self._report_barrel_only()


if __name__ == "__main__":
    logger = Logger(log_dir=IoNames.logs_dir, name=IoNames.light_centroid_log)
    LightCentroidCheck(DataConfig().parquet_store_dir, logger).run()
    logger.close()
