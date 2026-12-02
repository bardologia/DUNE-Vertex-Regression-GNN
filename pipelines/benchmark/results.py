"""Stage result collection and comparison reporting for the model-zoo benchmark."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

from configuration.benchmark.general import BenchmarkConfig, BenchmarkReportSettings
from configuration.shared            import IoNames
from tools.monitoring.logger         import Logger
from tools.reporting.markdown        import MarkdownDoc, MarkdownTable, ScalarFormatter


@dataclass(frozen=True)
class _ReportSettings:
    """Private metric ranking constants for benchmark comparison reports."""

    higher_is_better_metrics : tuple[str, ...] = ("r2",)


class TrialCollector:
    """Merge per-stage benchmark JSON artifacts into unified per-model records.

    Attributes:
        pipeline_directory : Directory containing persisted benchmark stage JSON files.
        models             : Ordered architecture names included in the benchmark.
        logger             : Logger instance associated with the collector.
    """

    def __init__(self, pipeline_directory: Path | str, models: Sequence[str], logger: Logger) -> None:
        """Initialize the collector for one benchmark pipeline directory.

        Args:
            pipeline_directory : Directory storing stage output JSON files.
            models             : Sequence of model names to assemble records for.
            logger             : Logger instance for collection diagnostics.
        """
        self.pipeline_directory = Path(pipeline_directory)
        self.models             = list(models)
        self.logger             = logger

    def _load(self, file_name: str) -> dict[str, dict[str, Any]]:
        """Load one stage JSON file when present, returning an empty mapping if skipped."""
        path = self.pipeline_directory / file_name
        if not path.exists():
            return {}
        return json.loads(path.read_text(encoding="utf-8"))

    def _record_for(self, model_name: str, size_match: Mapping[str, Mapping[str, Any]], overfit: Mapping[str, Mapping[str, Any]], max_batch: Mapping[str, Mapping[str, Any]], training: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Assemble one model's merged summary record across all optional stages.

        Args:
            model_name : Architecture name to summarize.
            size_match : Loaded size-matching stage records keyed by model name.
            overfit    : Loaded overfit-gate stage records keyed by model name.
            max_batch  : Loaded max-batch probe records keyed by model name.
            training   : Loaded training stage records keyed by model name.

        Returns:
            Unified flat dictionary combining all available stage fields and metrics.
        """
        size_entry      = size_match.get(model_name, {})
        overfit_entry   = overfit.get(model_name, {})
        max_batch_entry = max_batch.get(model_name, {})
        training_entry  = training.get(model_name, {})
        metrics         = training_entry.get("metrics", {})

        return {
            "model"              : model_name,
            "parameters"         : size_entry.get("parameters"),
            "width"              : size_entry.get("width"),
            "size_deviation_pct" : size_entry.get("deviation_pct"),
            "size_flags"         : size_entry.get("flags", []),
            "overfit_status"     : overfit_entry.get("status"),
            "overfit_loss"       : overfit_entry.get("final_loss"),
            "max_batch"          : max_batch_entry.get("batch_size"),
            "max_batch_peak_gb"  : max_batch_entry.get("peak_gb"),
            "max_batch_status"   : max_batch_entry.get("status"),
            "train_status"       : training_entry.get("status"),
            "best_val_loss"      : training_entry.get("best_val_loss"),
            "train_batch_size"   : training_entry.get("batch_size"),
            "lr_scale"           : training_entry.get("lr_scale"),
            "duration_s"         : training_entry.get("duration_s"),
            "run_directory"      : training_entry.get("run_directory"),
            "metrics"            : metrics,
        }

    def collect(self) -> list[dict[str, Any]]:
        """Read all stage JSON outputs and return merged records in model order."""
        size_match = self._load(IoNames.size_match_file)
        overfit    = self._load(IoNames.overfit_results_file)
        max_batch  = self._load(IoNames.max_batch_file)
        training   = self._load(IoNames.training_results_file)

        return [self._record_for(model_name, size_match, overfit, max_batch, training) for model_name in self.models]


class ComparisonReport:
    """Rank benchmarked models and write Markdown and JSON comparison summaries.

    Attributes:
        records          : Merged per-model benchmark records.
        output_directory : Destination directory for report and summary files.
        config           : Benchmark configuration supplying reference and ranking settings.
        logger           : Logger used to display the final leaderboard table.
        rank_metric      : Metric key used to rank scored models.
    """

    def __init__(self, records: Sequence[Mapping[str, Any]], output_directory: Path | str, configuration: BenchmarkConfig, logger: Logger) -> None:
        """Initialize the comparison report writer.

        Args:
            records          : Sequence of per-model records produced by ``TrialCollector``.
            output_directory : Output directory for Markdown and JSON artifacts.
            configuration    : Benchmark configuration containing comparison settings.
            logger           : Logger instance for displaying the leaderboard.
        """
        self.records          = [dict(record) for record in records]
        self.output_directory = Path(output_directory)
        self.config           = configuration
        self.logger           = logger
        self.rank_metric      = configuration.comparison.rank_metric

    def _ranked_records(self) -> list[dict[str, Any]]:
        """Filter scored models and sort them according to ``self.rank_metric``."""
        scored    = [record for record in self.records if record["metrics"].get(self.rank_metric) is not None]
        ascending = self.rank_metric not in _ReportSettings.higher_is_better_metrics
        return sorted(scored, key=lambda record: record["metrics"][self.rank_metric], reverse=not ascending)

    def _leaderboard_table(self, ranked: Sequence[Mapping[str, Any]]) -> MarkdownTable:
        """Build the held-out test leaderboard Markdown table."""
        table = MarkdownTable(["Rank", "Model", *BenchmarkReportSettings.leaderboard_metrics], align=["right", "left"] + ["right"] * len(BenchmarkReportSettings.leaderboard_metrics))
        for position, record in enumerate(ranked, start=1):
            cells = [ScalarFormatter.format_scalar(record["metrics"].get(key)) for key in BenchmarkReportSettings.leaderboard_metrics]
            table.add_row(position, record["model"], *cells)
        return table

    def _capacity_table(self) -> MarkdownTable:
        """Build the capacity-matching summary table across all benchmarked models."""
        table = MarkdownTable(["Model", "Parameters", "Width", "Deviation", "Flags"], align=["left", "right", "right", "right", "left"])
        for record in self.records:
            deviation  = f"{record['size_deviation_pct']:+.2f} %" if record["size_deviation_pct"] is not None else None
            flags      = "; ".join(record["size_flags"]) or None
            parameters = f"{record['parameters']:,}" if record["parameters"] is not None else None
            table.add_row(record["model"], parameters, record["width"], deviation, flags)
        return table

    def _diagnostics_table(self) -> MarkdownTable:
        """Build the overfit-gate and maximum-batch diagnostics table."""
        table = MarkdownTable(["Model", "Overfit", "Overfit loss", "Max batch", "Peak (GB)"], align=["left", "left", "right", "right", "right"])
        for record in self.records:
            overfit_loss = ScalarFormatter.format_scalar(record["overfit_loss"])
            peak         = ScalarFormatter.format_scalar(record["max_batch_peak_gb"])
            table.add_row(record["model"], record["overfit_status"], overfit_loss, record["max_batch"], peak)
        return table

    def _training_table(self) -> MarkdownTable:
        """Build the per-model training status, batch size, LR scale, and duration table."""
        table = MarkdownTable(["Model", "Status", "Best val loss", "Batch", "LR scale", "Duration (s)"], align=["left", "left", "right", "right", "right", "right"])
        for record in self.records:
            lr_scale = f"{record['lr_scale']:.4f}" if record.get("lr_scale") is not None else None
            table.add_row(
                record["model"],
                record["train_status"],
                ScalarFormatter.format_scalar(record["best_val_loss"]),
                record.get("train_batch_size"),
                lr_scale,
                ScalarFormatter.format_scalar(record["duration_s"]),
            )
        return table

    def _write_markdown(self, ranked: Sequence[Mapping[str, Any]]) -> Path:
        """Render and save the full benchmark comparison Markdown report.

        Args:
            ranked : Scored model records sorted by ``self.rank_metric``.

        Returns:
            Path to the written Markdown benchmark report.
        """
        document = MarkdownDoc(title="Model Zoo Benchmark Report")
        document.bold_kv("Models", len(self.records))
        document.bold_kv("Reference model", self.config.size_match.reference_model)
        document.bold_kv("Ranking metric", self.rank_metric)
        document.blank()

        if ranked:
            document.heading("Leaderboard (held-out test)", level=2)
            document.table(self._leaderboard_table(ranked))

        document.heading("Capacity matching", level=2)
        document.table(self._capacity_table())

        document.heading("Overfit gate and maximum batch", level=2)
        document.table(self._diagnostics_table())

        document.heading("Training", level=2)
        document.table(self._training_table())

        report_path = self.output_directory / IoNames.benchmark_report_file
        return document.save(report_path)

    def _write_json(self) -> Path:
        """Serialize all merged benchmark records to ``benchmark_summary.json``."""
        summary_path = self.output_directory / IoNames.benchmark_summary_file
        summary_path.parent.mkdir(parents=True, exist_ok=True)
        summary_path.write_text(json.dumps({"records": self.records}, indent=IoNames.json_indent), encoding="utf-8")
        return summary_path

    def _log_leaderboard(self, ranked: Sequence[Mapping[str, Any]]) -> None:
        """Log the ranked benchmark leaderboard table when scored models exist."""
        rows = [{"Rank": position, "Model": record["model"], self.rank_metric: record["metrics"][self.rank_metric]} for position, record in enumerate(ranked, start=1)]
        if rows:
            self.logger.metrics_table(rows, ["Rank", "Model", self.rank_metric], title="Benchmark Leaderboard")

    def write_all(self) -> dict[str, Any]:
        """Write Markdown and JSON comparison artifacts and log the leaderboard.

        Returns:
            Dictionary containing ``report_path``, ``summary_path``, and ``ranked`` records.
        """
        self.output_directory.mkdir(parents=True, exist_ok=True)
        ranked = self._ranked_records()

        report_path  = self._write_markdown(ranked)
        summary_path = self._write_json()
        self._log_leaderboard(ranked)

        return {"report_path": str(report_path), "summary_path": str(summary_path), "ranked": ranked}
