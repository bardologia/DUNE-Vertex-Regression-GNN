"""CLI entry point for lattice-plane cross-validation of a DUNE-GNN model."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.entry        import CrossValidationEntryConfig
from pipelines.cross_validation import CrossValidationPipeline
from tools.runtime.config_cli   import ConfigCli


class CrossValidateEntry:
    """Entry point orchestrating k-fold lattice-plane cross-validation."""

    def __init__(self) -> None:
        """Initialize the cross-validation entry point."""
        self.config : CrossValidationEntryConfig | None = None

    def run(self) -> dict[str, object]:
        """Pin runtime settings, apply CLI overrides, and execute cross-validation."""
        EnvironmentPinner.pin()
        cli         = ConfigCli(CrossValidationEntryConfig(), description="Cross-validate a DUNE-GNN model")
        self.config = cli.apply()
        return CrossValidationPipeline(self.config, explicit_paths=set(cli.overrides)).run()


if __name__ == "__main__":
    CrossValidateEntry().run()
