"""CLI entry point for materializing raw event CSVs into the Parquet store."""

from __future__ import annotations

from _bootstrap import EnvironmentPinner

from configuration.entry      import DatasetEntryConfig
from configuration.shared     import IoNames
from pipelines.dataset        import ParquetDatasetWriter
from tools.monitoring.logger  import Logger
from tools.runtime.config_cli import ConfigCli


class ParquetStoreEntry:
    """Entry point building the canonical Parquet dataset from raw CSV files."""

    def __init__(self) -> None:
        """Initialize the Parquet store builder entry point."""
        self.config : DatasetEntryConfig | None = None

    def run(self) -> None:
        """Pin runtime settings, apply CLI overrides, and build the Parquet store."""
        EnvironmentPinner.pin()
        self.config = ConfigCli(DatasetEntryConfig(), description="Build the Parquet store from raw CSVs").apply()

        logger = Logger(log_dir=IoNames.logs_dir, name=IoNames.parquet_store_log)
        ParquetDatasetWriter(self.config.raw_input_dir, self.config.output_dir, worker_count=self.config.worker_count, logger=logger).run()
        logger.close()


if __name__ == "__main__":
    ParquetStoreEntry().run()
