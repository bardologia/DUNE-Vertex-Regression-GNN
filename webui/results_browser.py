"""Run directory discovery, metrics summarization, and artifact tree browsing."""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime        import datetime
from pathlib         import Path
from typing          import Any

from configuration.data.general     import CoordinateAxes
from configuration.shared           import IoNames
from configuration.training.general import TrainerSettings
from configuration.webui.general    import ResultsBrowsing
from webui.project_paths            import ProjectPaths
from webui.server_logger            import ServerLogger


class ResultsBrowser:
    """Scans the runs directory to build structured metadata and file trees for the web UI."""

    def __init__(self, paths: ProjectPaths, logger: ServerLogger) -> None:
        """Initializes the results browser with project paths and logger.

        Args:
            paths  : Project path resolver.
            logger : Web UI server logger.
        """
        self.paths  = paths
        self.logger = logger

    def _run_directories(self) -> list[Path]:
        """Discovers valid run directories ordered by most recent modification time."""
        if not self.paths.runs_dir.is_dir():
            return []

        directories : list[Path] = []
        for entry in sorted(self.paths.runs_dir.iterdir()):
            if entry.is_dir() and entry.name not in IoNames.browser_skipped_dirs:
                directories.extend(self._collect_runs(entry, 0))

        directories.sort(key=lambda directory: directory.stat().st_mtime, reverse=True)
        return directories

    def _collect_runs(self, directory: Path, depth: int) -> list[Path]:
        """Recursively collects run directories up to the configured nesting depth.

        Args:
            directory : Candidate directory to inspect.
            depth     : Current nesting depth below runs_dir.

        Returns:
            List of discovered run directories under directory.
        """
        if self._is_run(directory):
            return [directory]
        if depth >= ResultsBrowsing.nested_run_depth:
            return []

        try:
            entries = sorted(directory.iterdir())
        except OSError:
            return []

        nested : list[Path] = []
        for entry in entries:
            if entry.is_dir() and entry.name not in IoNames.browser_skipped_dirs and not entry.name.startswith("."):
                nested.extend(self._collect_runs(entry, depth + 1))
        return nested

    def _is_run(self, directory: Path) -> bool:
        """Returns whether a directory contains a resolved run configuration file."""
        return (directory / IoNames.metadata_dir / IoNames.resolved_config_file).is_file()

    def _run(self, run_directory: Path) -> dict[str, Any]:
        """Builds the summary payload and file tree for a single training run.

        Args:
            run_directory : Path to a verified run directory.

        Returns:
            Dictionary describing run metadata, metrics, and files.
        """
        metrics = self._metrics_payload(run_directory)

        return {
            "name"              : self._run_name(run_directory),
            "path"              : str(run_directory),
            "model"             : self._model_name(run_directory),
            "timestamp"         : self._timestamp(run_directory),
            "best_metric"       : self._best_metric(metrics),
            "coordinate_errors" : self._coordinate_errors(metrics),
            "tree"              : self._tree(run_directory, 0),
        }

    def _metrics_payload(self, run_directory: Path) -> dict[str, Any] | None:
        """Loads the serialized metrics JSON for a run if present."""
        metrics_path = run_directory / IoNames.metadata_dir / IoNames.metrics_file
        if not metrics_path.is_file():
            return None
        return json.loads(metrics_path.read_text(encoding="utf-8"))

    def _run_name(self, run_directory: Path) -> str:
        """Returns the run display name relative to the runs root directory."""
        return str(run_directory.relative_to(self.paths.runs_dir))

    def _model_name(self, run_directory: Path) -> str:
        """Reads the configured model architecture name from resolved_config.json."""
        config_path = run_directory / IoNames.metadata_dir / IoNames.resolved_config_file
        config      = json.loads(config_path.read_text(encoding="utf-8"))
        return str(config["model_name"])

    def _timestamp(self, run_directory: Path) -> str:
        """Formats the run directory modification timestamp in ISO-8601 seconds precision."""
        return datetime.fromtimestamp(run_directory.stat().st_mtime).isoformat(timespec="seconds")

    def _best_metric(self, metrics: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Extracts the primary scalar metric from the highest-priority available split.

        Args:
            metrics : Loaded metrics payload, or None when metrics are absent.

        Returns:
            Metric summary dictionary with name, value, and unit, or None.
        """
        if metrics is None:
            return None

        splits = metrics["splits"]
        for split_name in ResultsBrowsing.best_metric_splits:
            split_metrics = splits.get(split_name, {})
            if ResultsBrowsing.best_metric_name in split_metrics:
                return {"name": f"{split_name}/{ResultsBrowsing.best_metric_name}", "value": split_metrics[ResultsBrowsing.best_metric_name], "unit": metrics["unit"]}
        return None

    def _coordinate_errors(self, metrics: Mapping[str, Any] | None) -> dict[str, Any] | None:
        """Extracts per-axis error metrics from the highest-priority complete split.

        Args:
            metrics : Loaded metrics payload, or None when metrics are absent.

        Returns:
            Per-axis error table dictionary, or None if unavailable.
        """
        if metrics is None:
            return None

        splits        = metrics["splits"]
        required_keys = [f"{metric}_{name}" for metric in TrainerSettings.error_metrics for name in CoordinateAxes.names]

        for split_name in ResultsBrowsing.best_metric_splits:
            split_metrics = splits.get(split_name, {})
            if not all(key in split_metrics for key in required_keys):
                continue

            values = {metric: {name: split_metrics[f"{metric}_{name}"] for name in CoordinateAxes.names} for metric in TrainerSettings.error_metrics}
            return {"split": split_name, "unit": metrics["unit"], "values": values}
        return None

    def _tree(self, directory: Path, depth: int) -> dict[str, Any]:
        """Builds a bounded recursive directory and file tree for a run folder.

        Args:
            directory : Directory node to expand.
            depth     : Current recursion depth.

        Returns:
            Tree node dictionary containing name, files, and child directories.
        """
        children : list[dict[str, Any]] = []
        files    : list[dict[str, Any]] = []

        try:
            entries = sorted(directory.iterdir())
        except OSError:
            entries = []

        for entry in entries:
            if entry.is_dir():
                if entry.name in IoNames.browser_skipped_dirs or entry.name.startswith("."):
                    continue
                if depth < ResultsBrowsing.max_depth:
                    children.append(self._tree(entry, depth + 1))
            elif entry.is_file():
                try:
                    size = entry.stat().st_size
                except OSError:
                    size = 0
                files.append({"name": entry.name, "size": size})

        return {"name": directory.name, "files": files, "children": children}

    def list_runs(self) -> dict[str, Any]:
        """Returns the full list of discovered runs and their artifact trees."""
        runs = [self._run(directory) for directory in self._run_directories()]
        return {"ok": True, "runs_dir": str(self.paths.runs_dir), "runs": runs}
