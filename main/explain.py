"""CLI entry point for graph node and edge feature-importance attribution."""

from __future__ import annotations

from pathlib import Path

from _bootstrap import EnvironmentPinner

from configuration.explainability import FeatureImportanceConfig
from pipelines.explainability     import FeatureImportancePipeline
from tools.runtime.config_cli     import ConfigCli


class ExplainEntry:
    """Entry point orchestrating explainability attribution and report generation."""

    def __init__(self) -> None:
        """Initialize the explainability entry point."""
        self.config : FeatureImportanceConfig | None = None

    def run(self) -> Path:
        """Pin runtime settings, apply CLI overrides, and run feature-importance attribution."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(FeatureImportanceConfig(), description="Attribute the graph node and edge features of a trained DUNE-GNN run via permutation, occlusion, and gradient saliency").apply()

        return FeatureImportancePipeline(self.config).run()


if __name__ == "__main__":
    ExplainEntry().run()
