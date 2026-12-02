"""CLI entry point for post-training inference metrics, figures, and reports."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.entry      import InferenceEntryConfig
from pipelines.inference      import InferencePipeline
from tools.runtime.config_cli import ConfigCli


class InferenceEntry:
    """Entry point running full inference analysis on a completed training run."""

    def __init__(self) -> None:
        """Initialize the inference entry point."""
        self.config : InferenceEntryConfig | None = None

    def run(self) -> dict[str, dict[str, object]]:
        """Pin runtime settings, apply CLI overrides, and run inference analysis."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(InferenceEntryConfig(), description="Run full inference analysis on a training run").apply()

        return InferencePipeline(
            self.config.run_directory,
            device     = self.config.device,
            splits     = self.config.splits,
            batch_size = self.config.batch_size,
        ).run()


if __name__ == "__main__":
    InferenceEntry().run()
