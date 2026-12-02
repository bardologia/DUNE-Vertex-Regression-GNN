"""CLI entry point for exporting raw or octant-augmented dataset caches."""

from __future__ import annotations

from pathlib import Path

from _bootstrap import EnvironmentPinner

from configuration.entry         import DatasetExplorerEntryConfig
from configuration.shared        import IoNames
from pipelines.inference.exports import DatasetExplorerExportPipeline
from tools.monitoring.logger     import Logger
from tools.runtime.config_cli    import ConfigCli


class DatasetExplorerExportEntry:
    """Entry point writing dataset event caches for the interactive event explorer."""

    def __init__(self) -> None:
        """Initialize the dataset explorer export entry point."""
        self.config : DatasetExplorerEntryConfig | None = None

    def run(self) -> Path:
        """Pin runtime settings, apply CLI overrides, and export the dataset cache."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(DatasetExplorerEntryConfig(), description="Export raw or octant-augmented events for the event explorer").apply()

        logger = Logger(log_dir=IoNames.logs_dir, name=IoNames.dataset_explorer_log)
        path   = DatasetExplorerExportPipeline(self.config.kind, self.config.cache_dir, logger=logger, dataset_config=self.config.dataset).run()
        logger.close()
        return path


if __name__ == "__main__":
    DatasetExplorerExportEntry().run()
