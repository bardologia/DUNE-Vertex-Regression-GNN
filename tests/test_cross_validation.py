import json
import tempfile
from pathlib import Path

import numpy as np

from configuration              import CrossValidationConfig, CrossValidationEntryConfig, DatasetConfig
from pipelines.cross_validation import CrossValidationPipeline, CrossValidationReport
from pipelines.dataset          import LatticePlanes, PlaneSplitter
from tools.monitoring           import Logger


def _lattice(count_per_axis: int = 12, spacing: float = 0.5) -> np.ndarray:
    axis  = np.arange(count_per_axis, dtype=np.float32) * spacing
    grids = np.meshgrid(axis, axis, axis, indexing="ij")
    return np.stack([grid.ravel() for grid in grids], axis=1)


def test_plane_split_keeps_train_val_and_test_planes_pairwise_disjoint(quiet_logger: Logger) -> None:
    targets = _lattice()
    n_folds = 6

    for fold_index in range(n_folds):
        split_config     = LatticePlanes.cv_split_config(n_folds, fold_index, 42)
        train, val, test = PlaneSplitter(quiet_logger, split_config).split(targets)
        masks            = LatticePlanes.masks(targets, split_config)

        train_set = set(train.tolist())
        val_set   = set(val.tolist())
        test_set  = set(test.tolist())

        assert train_set.isdisjoint(val_set)
        assert train_set.isdisjoint(test_set)
        assert val_set.isdisjoint(test_set)
        assert not masks.val_held[train].any()
        assert not masks.test_held[train].any()
        assert masks.val_held[val].any(axis=1).all()
        assert masks.test_held[test].any(axis=1).all()

        for axis in range(targets.shape[1]):
            train_planes = set(np.unique(targets[train, axis]).tolist())
            val_planes   = set(np.unique(targets[masks.val_held[:, axis], axis]).tolist())
            test_planes  = set(np.unique(targets[masks.test_held[:, axis], axis]).tolist())

            assert train_planes.isdisjoint(val_planes)
            assert train_planes.isdisjoint(test_planes)
            assert val_planes.isdisjoint(test_planes)


def test_plane_folds_score_every_coordinate_in_out_of_fold_test_once() -> None:
    targets    = _lattice()
    n_folds    = 6
    oof_counts = np.zeros_like(targets, dtype=np.int64)

    for fold_index in range(n_folds):
        split_config = LatticePlanes.cv_split_config(n_folds, fold_index, 42)
        masks        = LatticePlanes.masks(targets, split_config)
        oof_counts  += (masks.test[:, None] & masks.scored).astype(np.int64)

    assert (oof_counts == 1).all()


def test_cv_split_config_six_folds_uses_interior_multi_plane_validation() -> None:
    targets = _lattice(12)
    n_folds = 6

    for fold_index in range(n_folds):
        split_config = LatticePlanes.cv_split_config(n_folds, fold_index, 42)
        masks        = LatticePlanes.masks(targets, split_config)
        cyclic       = min((split_config.val_offset - fold_index) % n_folds, (fold_index - split_config.val_offset) % n_folds)

        assert split_config.val_stride == n_folds
        assert 1 <= split_config.val_offset <= n_folds - 2
        assert cyclic >= 2
        assert not (masks.val_held & masks.test_held).any()

        for axis in range(3):
            val_planes = np.unique(targets[masks.val & masks.val_held[:, axis], axis])
            assert len(val_planes) >= 2
            assert float(np.var(val_planes)) > 0.0


def test_report_separates_interior_and_boundary_aggregates(quiet_logger: Logger, tmp_path: Path) -> None:
    fold_records = [
        {"fold": 0, "regime": "boundary", "extrapolated_planes": {"x": [0.0], "y": [], "z": []}, "val_stride": 6, "val_offset": 3, "run_directory": "a", "metrics": {"rms_3d": 15.0, "mae": 6.0, "count": 50}},
        {"fold": 1, "regime": "interior", "extrapolated_planes": {"x": [], "y": [], "z": []},    "val_stride": 6, "val_offset": 4, "run_directory": "b", "metrics": {"rms_3d": 10.0, "mae": 4.0, "count": 50}},
        {"fold": 2, "regime": "interior", "extrapolated_planes": {"x": [], "y": [], "z": []},    "val_stride": 6, "val_offset": 5, "run_directory": "c", "metrics": {"rms_3d": 12.0, "mae": 5.0, "count": 50}},
    ]
    report  = CrossValidationReport(tmp_path, quiet_logger, CrossValidationConfig(n_folds=3))
    summary = report.build(fold_records)

    assert summary["aggregate_interior"]["rms_3d"]["mean"] == 11.0
    assert summary["aggregate_boundary"]["rms_3d"]["mean"] == 15.0
    assert summary["aggregate"]["mae"]["min"]              == 4.0
    assert summary["aggregate"]["mae"]["max"]              == 6.0

    metrics_path = tmp_path / "cross_validation_metrics.json"
    report_path  = tmp_path / "cross_validation_report.md"
    assert metrics_path.exists()
    assert report_path.exists()

    payload = json.loads(metrics_path.read_text(encoding="utf-8"))
    assert "val_share" not in payload
    assert payload["aggregate_interior"]["rms_3d"]["mean"] == 11.0
    assert payload["aggregate_boundary"]["rms_3d"]["mean"] == 15.0

    markdown = report_path.read_text(encoding="utf-8")
    assert "Validation share" not in markdown
    assert "(val_stride = 6)" in markdown
    assert "Regime" in markdown
    assert "Aggregate across interior folds" in markdown
    assert "Aggregate across boundary folds" in markdown
    assert "Aggregate across all folds" in markdown
    assert "x=0" in markdown

    k6_dir      = tmp_path / "k6"
    k6_dir.mkdir()
    k6_summary  = CrossValidationReport(k6_dir, quiet_logger, CrossValidationConfig(n_folds = 6)).build(fold_records)
    k6_markdown = Path(k6_summary["report_path"]).read_text(encoding = "utf-8")
    assert "(val_stride = 6)" in k6_markdown


def test_cv_folds_are_group_aware_on_base_event(dataset_config: DatasetConfig, quiet_logger: Logger, tmp_path: Path) -> None:
    entry                              = CrossValidationEntryConfig(model_name="graphsage")
    entry.dataset                      = dataset_config
    entry.dataset.data.augment_octants = True
    entry.cross_validation             = CrossValidationConfig(n_folds=3)
    entry.training.io.log_base_dir     = tmp_path

    pipeline = CrossValidationPipeline(entry, logger=quiet_logger)
    pipeline._prepare_run()
    pipeline._prepare_folds()

    base_ids = pipeline.samples[:, 7].astype(int)
    targets  = pipeline.dataset_pipeline.event_targets

    for fold_index, (train_indices, validation_indices, test_indices) in enumerate(pipeline.folds):
        train_ids      = set(base_ids[train_indices].tolist())
        validation_ids = set(base_ids[validation_indices].tolist())
        test_ids       = set(base_ids[test_indices].tolist())
        masks          = LatticePlanes.masks(targets, pipeline.fold_configs[fold_index])

        assert train_ids.isdisjoint(validation_ids)
        assert train_ids.isdisjoint(test_ids)
        assert validation_ids.isdisjoint(test_ids)
        assert not masks.test_held[sorted(train_ids)].any()
        assert not masks.val_held[sorted(train_ids)].any()


def test_pipeline_runs_two_folds(dataset_config: DatasetConfig, quiet_logger: Logger) -> None:
    entry                                = CrossValidationEntryConfig(model_name="graphsage")
    entry.dataset                        = dataset_config
    entry.dataset.data.subset_fraction   = 0.5
    entry.dataset.data.stats_sample_size = 16
    entry.cross_validation               = CrossValidationConfig(n_folds=3)

    entry.training.loop.epochs             = 1
    entry.training.loop.batch_size         = 8
    entry.training.loop.num_workers        = 0
    entry.training.loop.use_amp            = False
    entry.training.loop.pin_memory         = False
    entry.training.loop.persistent_workers = False
    entry.training.loop.device             = "cpu"

    with tempfile.TemporaryDirectory() as temporary_directory:
        entry.training.io.log_base_dir = Path(temporary_directory)

        summary = CrossValidationPipeline(entry, logger=quiet_logger).run()

        assert len(summary["folds"]) == 3
        assert "rms_3d" in summary["aggregate"]
        assert "aggregate_interior" in summary
        assert "aggregate_boundary" in summary
        for record in summary["folds"]:
            assert record["regime"] in ("interior", "boundary")
            assert "extrapolated_planes" in record
            assert "val_stride" in record
            assert "val_offset" in record
        assert Path(summary["report_path"]).exists()
        assert Path(summary["metrics_path"]).exists()


def test_pna_pipeline_injects_degree_histogram_per_fold(dataset_config: DatasetConfig, quiet_logger: Logger) -> None:
    entry                                = CrossValidationEntryConfig(model_name="pna")
    entry.dataset                        = dataset_config
    entry.dataset.data.subset_fraction   = 0.5
    entry.dataset.data.stats_sample_size = 16
    entry.cross_validation               = CrossValidationConfig(n_folds=3)

    entry.training.loop.epochs             = 1
    entry.training.loop.batch_size         = 8
    entry.training.loop.num_workers        = 0
    entry.training.loop.use_amp            = False
    entry.training.loop.pin_memory         = False
    entry.training.loop.persistent_workers = False
    entry.training.loop.device             = "cpu"

    with tempfile.TemporaryDirectory() as temporary_directory:
        entry.training.io.log_base_dir = Path(temporary_directory)

        summary = CrossValidationPipeline(entry, logger=quiet_logger).run()

        assert len(summary["folds"]) == 3
        assert entry.model_overrides.get("degree_histogram")
