import math
from pathlib import Path

import numpy as np
import pytest
import torch

from configuration                   import TrainEntryConfig
from pipelines.inference             import EventExportPipeline, InferenceMetrics, InferencePipeline
from pipelines.shared.store_geometry import StoreGeometryRecord
from pipelines.training              import TrainingPipeline
from tools.monitoring                import Logger, NullLogger
from webui.event_explorer            import EventExplorer
from webui.project_paths             import ProjectPaths
from webui.server_logger             import ServerLogger


def _train_small_run(parquet_store: Path, runs_dir: Path) -> Path:
    entry                                = TrainEntryConfig()
    entry.model_name                     = "graphsage"
    entry.dataset.data.parquet_store_dir = parquet_store
    entry.dataset.data.stats_sample_size = 32
    entry.training.io.log_base_dir       = runs_dir
    entry.training.loop.device           = "cpu"
    entry.training.loop.epochs           = 1
    entry.training.loop.batch_size       = 8
    entry.training.loop.num_workers      = 0
    entry.training.warmup.warmup_steps   = 2

    summary = TrainingPipeline(entry, logger=Logger(log_dir="", name="train", level="ERROR")).run()
    return Path(summary["run_directory"])


def test_inference_metrics_by_held_axes() -> None:
    targets = torch.tensor([
        [0.0, 0.0, 0.0],
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
        [3.0, 3.0, 3.0],
        [4.0, 4.0, 4.0],
        [5.0, 5.0, 5.0],
        [6.0, 6.0, 6.0],
        [7.0, 7.0, 7.0],
    ], dtype=torch.float32)
    residuals = torch.tensor([
        [1.0,  99.0, 99.0],
        [99.0,  2.0, 99.0],
        [99.0, 99.0,  2.0],
        [3.0,   0.0, 50.0],
        [50.0,  0.0,  4.0],
        [3.0,   0.0,  0.0],
        [0.0,   4.0,  3.0],
        [0.0,   0.0,  7.0],
    ], dtype=torch.float32)
    scored = torch.tensor([
        [True,  False, False],
        [False, True,  False],
        [False, False, True],
        [True,  True,  False],
        [False, True,  True],
        [True,  True,  True],
        [True,  True,  True],
        [True,  True,  True],
    ], dtype=torch.bool)
    predictions = targets + residuals

    results = InferenceMetrics(NullLogger()).compute(predictions, targets, scored, stage="test")

    assert results["count_k1"] == 3
    assert results["count_k2"] == 2
    assert results["count_k3"] == 3
    assert results["rms_3d_k1"] == pytest.approx(3.0, rel=1e-5)
    assert results["rms_3d_k2"] == pytest.approx(5.0, rel=1e-5)
    assert results["rms_3d_k3"] == pytest.approx(math.sqrt(83.0 / 3.0), rel=1e-5)
    assert results["euclidean_k3_mean"]   == pytest.approx(5.0, rel=1e-5)
    assert results["euclidean_k3_median"] == pytest.approx(5.0, rel=1e-5)
    assert all(isinstance(value, (int, float)) and not math.isnan(float(value)) for value in results.values())

    partial_scored = torch.tensor([
        [True,  False, False],
        [False, True,  False],
        [False, False, True],
        [True,  True,  False],
    ], dtype=torch.bool)
    partial_results = InferenceMetrics(NullLogger()).compute(predictions[:4], targets[:4], partial_scored, stage="test")

    assert partial_results["count_k1"] == 3
    assert partial_results["count_k2"] == 1
    assert partial_results["count_k3"] == 0
    assert "rms_3d_k1"           in partial_results
    assert "rms_3d_k2"           not in partial_results
    assert "rms_3d_k3"           not in partial_results
    assert "euclidean_k3_mean"   not in partial_results
    assert "euclidean_k3_median" not in partial_results


def test_inference_pipeline_outputs(parquet_store: Path, tmp_path: Path) -> None:
    run_directory = _train_small_run(parquet_store, tmp_path / "runs")
    results       = InferencePipeline(run_directory, logger=Logger(log_dir="", name="infer", level="ERROR"), device="cpu", splits=("test",), batch_size=8).run()

    assert "test" in results
    metrics = results["test"]["metrics"]
    assert "rms_3d"   in metrics
    assert "mae_x"    in metrics
    assert "count_k1" in metrics
    assert "count_k2" in metrics
    assert "count_k3" in metrics
    assert metrics["count_k1"] + metrics["count_k2"] + metrics["count_k3"] == metrics["count"]
    assert all(isinstance(value, (int, float)) for value in metrics.values())

    analysis_directory = run_directory / "analysis" / "test"
    assert any(analysis_directory.glob("*.png"))
    assert any(analysis_directory.glob("*.gif"))
    assert (run_directory / "metadata" / "metrics.json").exists()


def test_event_export_and_explorer_scored_mask(parquet_store: Path, tmp_path: Path) -> None:
    runs_dir      = tmp_path / "runs"
    run_directory = _train_small_run(parquet_store, runs_dir)

    EventExportPipeline(run_directory, device="cpu", splits=("test",), batch_size=8).run()

    cache = run_directory / "analysis" / "test" / "event_explorer.npz"
    assert cache.is_file()

    with np.load(cache, allow_pickle=False) as archive:
        assert "scored" in archive.files
        scored       = archive["scored"]
        residual     = archive["pred"] - archive["gt"]
        scored_count = np.maximum(scored.sum(axis=1), 1)
        expected_rms = np.sqrt((((residual ** 2) * scored).sum(axis=1)) / scored_count).astype(np.float32)

        assert scored.dtype == np.bool_
        assert scored.shape == archive["gt"].shape
        np.testing.assert_allclose(archive["error"], expected_rms, rtol=1e-5, atol=1e-6)
        legacy_payload = {key: archive[key] for key in archive.files if key != "scored"}

    paths          = ProjectPaths()
    paths.runs_dir = runs_dir
    explorer       = EventExplorer(paths, ServerLogger())
    data, meta     = explorer._load_run(run_directory.name, "test")

    explorer.loaded = {"kind": "run", "name": run_directory.name, "split": "test", "data": data, "meta": meta}
    events_payload  = explorer.events("run", run_directory.name, "test")
    detail_payload  = explorer.detail("run", run_directory.name, "test", 0)

    assert events_payload["ok"]
    assert events_payload["scored"] == data["scored"].tolist()
    assert detail_payload["ok"]
    assert detail_payload["scored"] == data["scored"][0].tolist()

    legacy_cache = tmp_path / "legacy_event_explorer.npz"
    np.savez_compressed(legacy_cache, **legacy_payload)
    fingerprint = StoreGeometryRecord(run_directory / "metadata").recorded()["geometry_fingerprint"]

    with pytest.raises(ValueError, match="predates per-axis scored masks"):
        explorer._read_run_cache(legacy_cache, run_directory.name, "test", fingerprint)
