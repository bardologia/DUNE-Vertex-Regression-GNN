"""CLI entry point for single-model DUNE-GNN training and optional preflight probes."""

from __future__ import annotations

from collections.abc import Set
from pathlib         import Path

from _bootstrap import EnvironmentPinner

from configuration.entry      import TrainEntryConfig
from configuration.shared     import IoNames
from pipelines.shared         import PretrainPreflight
from pipelines.training       import TrainingPipeline
from tools.runtime.config_cli import ConfigCli


class TrainEntry:
    """Entry point orchestrating preflight probes and end-to-end model training."""

    def __init__(self) -> None:
        """Initialize the training entry point."""
        self.config : TrainEntryConfig | None = None

    def _preflight(self, explicit_paths: Set[str]) -> None:
        """Run optional batch-size discovery and DataLoader tuning before training."""
        run_directory = Path(self.config.training.io.log_base_dir) / IoNames.pretrain_dir / self.config.model_name

        PretrainPreflight(
            pretrain_config = self.config.training.pretrain,
            loop_config     = self.config.training.loop,
            build_trainer   = lambda logger: self._pipeline(explicit_paths).build_pretrain_trainer(run_directory / IoNames.probe_dir, logger),
            run_directory   = run_directory,
            label           = self.config.model_name,
        ).run()

    def _pipeline(self, explicit_paths: Set[str]) -> TrainingPipeline:
        """Construct a TrainingPipeline bound to the resolved entry config and explicit overrides."""
        return TrainingPipeline(self.config, explicit_paths=explicit_paths)

    def run(self) -> dict[str, object]:
        """Pin runtime settings, parse CLI overrides, run preflight probes, and train."""
        EnvironmentPinner.pin()
        cli            = ConfigCli(TrainEntryConfig(), description="Train a DUNE-GNN model")
        self.config    = cli.apply()
        explicit_paths = set(cli.overrides)

        self._preflight(explicit_paths)

        return self._pipeline(explicit_paths).run()


if __name__ == "__main__":
    TrainEntry().run()
