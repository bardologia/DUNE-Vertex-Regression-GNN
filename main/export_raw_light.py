"""CLI entry point for exporting raw photon-count caches for preprocessing previews."""

from __future__ import annotations

from pathlib import Path

from _bootstrap import EnvironmentPinner

from configuration.entry         import RawLightExportEntryConfig
from configuration.shared        import IoNames
from pipelines.inference.exports import RawLightExportPipeline
from tools.monitoring.logger     import Logger
from tools.runtime.config_cli    import ConfigCli


class RawLightExportEntry:
    """Entry point writing mapped raw photon-count caches for the web UI preview."""

    def __init__(self) -> None:
        """Initialize the raw light export entry point."""
        self.config : RawLightExportEntryConfig | None = None

    def run(self) -> Path:
        """Pin runtime settings, apply CLI overrides, and export raw photon counts."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(RawLightExportEntryConfig(), description="Export the raw photon counts of the mapped channels for the preprocessing preview").apply()

        logger = Logger(log_dir=IoNames.logs_dir, name=IoNames.raw_light_log)
        path   = RawLightExportPipeline(self.config.raw_input_dir, self.config.cache_dir, logger=logger, dataset_config=self.config.dataset).run()
        logger.close()
        return path


if __name__ == "__main__":
    RawLightExportEntry().run()
