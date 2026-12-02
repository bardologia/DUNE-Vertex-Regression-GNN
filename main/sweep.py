"""CLI entry point for sweeping light-scale and detection-efficiency grids."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.sweep      import EnergyEfficiencySweepConfig
from pipelines.sweep          import EnergyEfficiencySweepPipeline
from tools.runtime.config_cli import ConfigCli


class SweepEntry:
    """Entry point evaluating a trained run across light-scale and efficiency grids."""

    def __init__(self) -> None:
        """Initialize the energy-efficiency sweep entry point."""
        self.config : EnergyEfficiencySweepConfig | None = None

    def run(self) -> list[dict[str, float | int]]:
        """Pin runtime settings, apply CLI overrides, and execute the sweep pipeline."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(EnergyEfficiencySweepConfig(), description="Sweep light scale factor and binomial detection efficiency over a trained run's evaluation split").apply()

        return EnergyEfficiencySweepPipeline(self.config).run()


if __name__ == "__main__":
    SweepEntry().run()
