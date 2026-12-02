import json
from collections.abc import Collection, Mapping
from pathlib         import Path

from configuration               import DatasetConfig
from configuration.architectures import ModelConfigRegistry
from configuration.benchmark     import BenchmarkConfig
from pipelines.benchmark         import BenchmarkPipeline, ComparisonReport, ModelSizer, TrialCollector
from pipelines.benchmark.stages  import BenchmarkStage
from pipelines.dataset           import ParquetEventReader
from pipelines.dataset.graph     import FeatureSchema
from pipelines.shared            import StoreGeometryRecord
from tools.monitoring            import Logger


def _model_overrides(config: BenchmarkConfig) -> dict[str, dict[str, object]]:
    node_dim, edge_dim, graph_dim = FeatureSchema(config.dataset).dimensions()
    base: dict[str, object]       = {"input_dim": node_dim, "edge_dim": edge_dim, "graph_dim": graph_dim, "clamp_lower": (-2.0, -2.0, -2.0), "clamp_upper": (2.0, 2.0, 2.0)}
    return {model_name: dict(base) for model_name in ModelConfigRegistry.by_name()}


def _small_benchmark_config(dataset_config: DatasetConfig, tmp_path: Path, keep: Collection[str]) -> BenchmarkConfig:
    config = BenchmarkConfig()

    config.skip_models                = tuple(model_name for model_name in ModelConfigRegistry.by_name() if model_name not in keep)
    config.size_match.reference_model = "graphsage"
    config.size_match.tolerance       = 0.20

    config.overfit.sample_count        = 8
    config.overfit.epochs              = 2
    config.overfit.batch_size          = 4
    config.overfit.require_convergence = False
    config.overfit.abort_on_fail       = False

    config.benchmark_training.epochs    = 1
    config.dataset                      = dataset_config
    config.dataset.data.subset_fraction = 0.6

    config.training.loop.device             = "cpu"
    config.training.loop.batch_size         = 8
    config.training.loop.num_workers        = 0
    config.training.loop.use_amp            = False
    config.training.loop.pin_memory         = False
    config.training.loop.persistent_workers = False
    config.training.io.log_base_dir         = tmp_path
    return config


def test_model_sizer_matches_reference(quiet_logger: Logger) -> None:
    config                            = BenchmarkConfig()
    config.size_match.reference_model = "gps"

    sizer  = ModelSizer(config, quiet_logger, _model_overrides(config))
    target = sizer.reference_count()
    result = sizer.match("graphsage", target)

    assert result.parameters > 0
    assert abs(result.deviation_pct) < 5.0
    assert result.overrides["hidden_dim"] == result.width


def test_model_sizer_produces_head_divisible_width(quiet_logger: Logger) -> None:
    config                            = BenchmarkConfig()
    config.size_match.reference_model = "gps"

    sizer  = ModelSizer(config, quiet_logger, _model_overrides(config))
    target = sizer.reference_count()
    result = sizer.match("gps_lite", target)

    heads = ModelConfigRegistry.by_name()["gps_lite"]().heads

    assert result.parameters > 0
    assert result.width % heads == 0
    assert abs(result.deviation_pct) < 5.0
    assert result.overrides["hidden_dim"] == result.width


def test_comparison_report_ranks_and_writes(quiet_logger: Logger, tmp_path: Path) -> None:
    records = [
        {"model": "a", "parameters": 100, "width": 64, "size_deviation_pct": 1.0, "size_flags": [], "overfit_status": "PASS", "overfit_loss": 0.01, "max_batch": 64, "max_batch_peak_gb": 2.0, "max_batch_status": "PASS", "train_status": "DONE", "best_val_loss": 0.5, "duration_s": 10.0, "run_directory": "x", "metrics": {"rms_3d": 7.0, "mae": 3.0, "rmse": 4.0, "r2": 0.7, "median_error": 2.0}},
        {"model": "b", "parameters": 110, "width": 70, "size_deviation_pct": -1.0, "size_flags": [], "overfit_status": "PASS", "overfit_loss": 0.02, "max_batch": 32, "max_batch_peak_gb": 2.5, "max_batch_status": "PASS", "train_status": "DONE", "best_val_loss": 0.4, "duration_s": 11.0, "run_directory": "y", "metrics": {"rms_3d": 5.0, "mae": 2.0, "rmse": 3.0, "r2": 0.8, "median_error": 1.0}},
    ]

    config  = BenchmarkConfig()
    written = ComparisonReport(records, tmp_path, config, quiet_logger).write_all()

    assert [record["model"] for record in written["ranked"]] == ["b", "a"]
    assert Path(written["report_path"]).exists()
    assert Path(written["summary_path"]).exists()


def test_trial_collector_merges_stage_files(quiet_logger: Logger, tmp_path: Path) -> None:
    (tmp_path / "size_match.json").write_text(json.dumps({"a": {"model": "a", "parameters": 100, "width": 64, "deviation_pct": 0.5, "flags": []}}), encoding="utf-8")
    (tmp_path / "training_results.json").write_text(json.dumps({"a": {"model": "a", "status": "DONE", "best_val_loss": 0.3, "run_directory": "r", "metrics": {"rms_3d": 4.2, "mae": 1.1}}}), encoding="utf-8")

    records = TrialCollector(tmp_path, ["a"], quiet_logger).collect()

    assert len(records) == 1
    assert records[0]["parameters"] == 100
    assert records[0]["train_status"] == "DONE"
    assert records[0]["metrics"]["rms_3d"] == 4.2


def test_benchmark_stage_resume_retries_non_reusable_records(quiet_logger: Logger, tmp_path: Path) -> None:
    class ProbeStage(BenchmarkStage):
        RESULT_FILE = "probe.json"

        def _reusable(self, record: Mapping[str, object]) -> bool:
            return record.get("status") == "PASS"

        def _compute(self, model_name: str) -> dict[str, object]:
            return {"model": model_name, "status": "PASS", "recomputed": True}

    config        = BenchmarkConfig()
    config.resume = True
    (tmp_path / "probe.json").write_text(json.dumps({"a": {"status": "FAILED"}, "b": {"status": "PASS"}}), encoding="utf-8")

    records = ProbeStage(config, tmp_path, tmp_path, quiet_logger, ["a", "b"], {"a": {}, "b": {}}, set()).run()

    assert records["a"] == {"model": "a", "status": "PASS", "recomputed": True}
    assert records["b"] == {"status": "PASS"}


def test_benchmark_model_overrides_isolate_the_pna_histogram(dataset_config: DatasetConfig, quiet_logger: Logger) -> None:
    config         = BenchmarkConfig()
    config.dataset = dataset_config

    pipeline        = BenchmarkPipeline(config)
    pipeline.logger = quiet_logger
    pipeline.models = ["graphsage", "pna"]
    pipeline._prepare_data()

    assert "degree_histogram" in pipeline.model_overrides["pna"]
    assert "degree_histogram" not in pipeline.model_overrides["graphsage"]
    assert pipeline.model_overrides["graphsage"]["input_dim"] > 0


def test_benchmark_pipeline_runs(dataset_config: DatasetConfig, quiet_logger: Logger, tmp_path: Path) -> None:
    keep    = {"graphsage", "gine"}
    config  = _small_benchmark_config(dataset_config, tmp_path, keep)
    summary = BenchmarkPipeline(config, logger=quiet_logger).run()

    assert Path(summary["report_path"]).exists()
    assert Path(summary["summary_path"]).exists()
    assert {record["model"] for record in summary["ranked"]} == keep

    store_geometry = {"geometry_fingerprint": ParquetEventReader(dataset_config.data.parquet_store_dir).load_geometry().geometry_fingerprint, "channel_count": 6909}
    assert StoreGeometryRecord(Path(summary["run_directory"]) / "pipeline").recorded() == store_geometry

    payload = json.loads(Path(summary["summary_path"]).read_text(encoding="utf-8"))
    assert len(payload["records"]) == 2

    for record in payload["records"]:
        assert record["train_status"] == "DONE"
        assert record["parameters"] is not None
        assert "rms_3d" in record["metrics"]
        assert (Path(record["run_directory"]) / "metadata" / "metrics.json").exists()
        assert StoreGeometryRecord(Path(record["run_directory"]) / "metadata").recorded() == store_geometry

        resolved = json.loads((Path(record["run_directory"]) / "metadata" / "resolved_config.json").read_text(encoding="utf-8"))
        assert resolved["training.loop.batch_size"] == (record["max_batch"] or config.training.loop.batch_size)
