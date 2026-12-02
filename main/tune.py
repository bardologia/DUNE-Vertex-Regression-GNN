"""CLI entry point for Optuna hyperparameter tuning of DUNE-GNN models."""

from __future__ import annotations

import optuna

from _bootstrap import EnvironmentPinner

from configuration.entry      import TuneEntryConfig
from configuration.shared     import IoNames
from pipelines.tuning         import Tuner
from tools.monitoring.logger  import Logger
from tools.runtime.config_cli import ConfigCli


class TuneEntry:
    """Entry point running an Optuna study over architecture and optimizer hyperparameters."""

    def __init__(self) -> None:
        """Initialize the hyperparameter-tuning entry point."""
        self.config : TuneEntryConfig | None = None

    def run(self) -> optuna.Study:
        """Pin runtime settings, apply CLI overrides, and execute the Optuna study."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(TuneEntryConfig(), description="Tune a DUNE-GNN model with Optuna").apply()

        logger = Logger(log_dir=IoNames.logs_dir, name=IoNames.tune_log.format(model=self.config.model_name))
        tuner  = Tuner(self.config, logger)
        study  = tuner.optimize()
        logger.close()
        return study


if __name__ == "__main__":
    TuneEntry().run()
