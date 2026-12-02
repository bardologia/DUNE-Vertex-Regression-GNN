"""CLI entry point for running the full DUNE-GNN model-zoo benchmark."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.benchmark  import BenchmarkConfig
from pipelines.benchmark      import BenchmarkPipeline
from tools.runtime.config_cli import ConfigCli


class BenchmarkEntry:
    """Entry point orchestrating model-zoo capacity matching, screening, and comparison."""

    def __init__(self) -> None:
        """Initialize the benchmark entry point."""
        self.config : BenchmarkConfig | None = None

    def run(self) -> dict[str, object]:
        """Pin runtime settings, apply CLI overrides, and execute the benchmark pipeline."""
        EnvironmentPinner.pin()
        cli         = ConfigCli(BenchmarkConfig(), description="Benchmark the DUNE-GNN model zoo")
        self.config = cli.apply()
        return BenchmarkPipeline(self.config, explicit_paths=set(cli.overrides)).run()


if __name__ == "__main__":
    BenchmarkEntry().run()
