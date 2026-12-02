"""CLI entry point for tuning and training tabular gradient-boosting baselines."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.entry      import BaselineEntryConfig
from configuration.shared     import IoNames
from pipelines.baseline       import BaselinePipeline
from tools.monitoring.logger  import Logger
from tools.runtime.config_cli import ConfigCli


class BaselineEntry:
    """Entry point orchestrating LightGBM and XGBoost baseline runs."""

    def __init__(self) -> None:
        """Initialize the baseline entry point."""
        self.config : BaselineEntryConfig | None = None

    def run(self) -> dict[str, object]:
        """Pin runtime settings, apply CLI overrides, and execute the baseline pipeline."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(BaselineEntryConfig(), description="Tune and train the gradient-boosted baselines (LightGBM, XGBoost)").apply()

        logger  = Logger(log_dir=IoNames.logs_dir, name=IoNames.baseline_log)
        summary = BaselinePipeline(self.config, logger).run()
        logger.close()
        return summary


if __name__ == "__main__":
    BaselineEntry().run()
