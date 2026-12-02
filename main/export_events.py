"""CLI entry point for exporting per-event model predictions for the explorer UI."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.entry         import InferenceEntryConfig
from pipelines.inference.exports import EventExportPipeline
from tools.runtime.config_cli    import ConfigCli


class EventExportEntry:
    """Entry point exporting per-event predictions and active sensors for a run."""

    def __init__(self) -> None:
        """Initialize the event export entry point."""
        self.config : InferenceEntryConfig | None = None

    def run(self) -> None:
        """Pin runtime settings, apply CLI overrides, and export per-event predictions."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(InferenceEntryConfig(), description="Export per-event predictions and active sensors for the event explorer").apply()

        EventExportPipeline(
            self.config.run_directory,
            device     = self.config.device,
            splits     = self.config.splits,
            batch_size = self.config.batch_size,
        ).run()


if __name__ == "__main__":
    EventExportEntry().run()
