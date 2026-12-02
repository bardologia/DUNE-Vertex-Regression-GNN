import json
from pathlib import Path

import numpy as np
import torch
from torch                import nn
from torch_geometric.data import Data

from configuration                import DatasetConfig, TrainEntryConfig
from configuration.explainability import FeatureImportanceConfig
from pipelines.dataset            import FeatureLayout
from pipelines.explainability     import EvaluationGraphTensors, FeatureImportancePipeline, GradientSaliency
from pipelines.training           import TrainingPipeline
from tools.monitoring             import Logger, NullLogger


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


def _explain_config(run_directory: Path) -> FeatureImportanceConfig:
    config                     = FeatureImportanceConfig()
    config.run_directory       = run_directory
    config.device              = "cpu"
    config.split               = "test"
    config.batch_size          = 8
    config.max_events          = 12
    config.permutation_repeats = 2
    config.eg_samples          = 4
    config.eg_events           = 8
    config.shap_nsamples       = 32
    config.shap_events         = 4
    config.top_k               = 5
    return config


def test_feature_layout_matches_default_dimensions() -> None:
    layout = FeatureLayout(DatasetConfig())

    assert len(layout.node_features())  == 17
    assert len(layout.edge_features())  == 23
    assert len(layout.graph_features()) == 33

    node_groups = FeatureLayout.group_index(layout.node_features())
    assert node_groups["position"]               == [0, 1, 2]
    assert node_groups["direction_to_centroid"]  == [7, 8, 9]
    assert node_groups["direction_to_brightest"] == [10, 11, 12]


def test_feature_layout_respects_toggles() -> None:
    config                             = DatasetConfig()
    config.graph.inertia_features      = False
    config.graph.rank_features         = False
    config.graph.graph_scalar_features = False
    config.graph.edge_rbf_count        = 0

    layout = FeatureLayout(config)

    assert len(layout.node_features()) == 13
    assert len(layout.edge_features()) == 7
    assert not layout.graph_features()
    assert all(name != "intensity_rank" for name, _ in layout.node_features())


def test_feature_importance_pipeline_outputs(parquet_store: Path, tmp_path: Path) -> None:
    run_directory    = _train_small_run(parquet_store, tmp_path / "runs")
    config           = _explain_config(run_directory)
    output_directory = FeatureImportancePipeline(config, logger=Logger(log_dir="", name="explain", level="ERROR")).run()

    assert (output_directory / "report.md").exists()
    assert (output_directory / "results.json").exists()
    assert (output_directory / "node_importance.csv").exists()
    assert (output_directory / "edge_importance.csv").exists()
    assert any((output_directory / "plots").glob("permutation_*.png"))
    assert any((output_directory / "plots").glob("gradient_*.png"))
    assert any((output_directory / "plots").glob("expected_gradients_*.png"))
    assert any((output_directory / "plots").glob("kernel_shap_*.png"))
    assert any((output_directory / "plots" / "shap").glob("shap_beeswarm_*.png"))
    assert any((output_directory / "plots" / "shap").glob("shap_bar_*_overall.png"))

    payload = json.loads((output_directory / "results.json").read_text(encoding="utf-8"))
    assert "expected_gradients" in payload["analysis"]
    assert set(payload["analysis"]["expected_gradients"]["completeness"]) == {"x", "y", "z"}

    kernel_shap = payload["analysis"]["kernel_shap"]
    assert len(kernel_shap["node"]) == 17
    assert all(abs(kernel_shap["completeness"][axis] - 1.0) < 0.1 for axis in ("x", "y", "z"))


class _TinyEdgeGraphModel(nn.Module):

    def __init__(self, node_features: int, edge_features: int) -> None:
        super().__init__()
        self.node_projection = nn.Linear(node_features, 3)
        self.edge_projection = nn.Linear(edge_features, 3)

    def forward(self, data: Data) -> torch.Tensor:
        batch_size   = int(data.batch.max().item()) + 1
        node_out     = self.node_projection(data.x)
        edge_out     = self.edge_projection(data.edge_attr)
        edge_batch   = data.batch[data.edge_index[0]]
        output       = torch.zeros((batch_size, 3), dtype=node_out.dtype, device=node_out.device)
        output.index_add_(0, data.batch, node_out)
        output.index_add_(0, edge_batch, edge_out)
        return output


def _synthetic_graph(y: torch.Tensor, scored: torch.Tensor) -> Data:
    return Data(
        x          = torch.tensor([[1.0, 2.0, -0.5, 0.25], [0.5, -1.0, 1.5, 0.75]], dtype=torch.float32),
        edge_index = torch.tensor([[0, 1], [1, 0]], dtype=torch.long),
        edge_attr  = torch.tensor([[0.4, -0.2, 0.8], [-0.3, 0.6, 0.1]], dtype=torch.float32),
        y          = y.clone(),
        scored     = scored.clone(),
    )


def test_gradient_saliency_ignores_unscored_targets() -> None:
    torch.manual_seed(0)
    model = _TinyEdgeGraphModel(node_features=4, edge_features=3)
    model.eval()

    y_first       = torch.tensor([[0.2, -0.4, 0.6]], dtype=torch.float32)
    y_second      = torch.tensor([[-0.5, 0.3, 0.1]], dtype=torch.float32)
    scored_first  = torch.tensor([[True, False, True]], dtype=torch.bool)
    scored_second = torch.tensor([[False, True, False]], dtype=torch.bool)

    base_graphs     = [_synthetic_graph(y_first, scored_first), _synthetic_graph(y_second, scored_second)]
    unscored_graphs = [
        _synthetic_graph(y_first  + torch.tensor([[0.0, 100.0, 0.0]],   dtype=torch.float32), scored_first),
        _synthetic_graph(y_second + torch.tensor([[100.0, 0.0, -50.0]], dtype=torch.float32), scored_second),
    ]
    scored_graphs = [
        _synthetic_graph(y_first  + torch.tensor([[10.0, 0.0, 0.0]], dtype=torch.float32), scored_first),
        _synthetic_graph(y_second + torch.tensor([[0.0, 10.0, 0.0]], dtype=torch.float32), scored_second),
    ]

    logger            = Logger(log_dir="", name="saliency", level="ERROR")
    base_saliency     = GradientSaliency(model, "cpu", EvaluationGraphTensors(base_graphs,     batch_size=2, max_events=0, logger=NullLogger()).prepare(), logger).run()
    unscored_saliency = GradientSaliency(model, "cpu", EvaluationGraphTensors(unscored_graphs, batch_size=2, max_events=0, logger=NullLogger()).prepare(), logger).run()
    scored_saliency   = GradientSaliency(model, "cpu", EvaluationGraphTensors(scored_graphs,   batch_size=2, max_events=0, logger=NullLogger()).prepare(), logger).run()

    for key in ("node_saliency", "node_input_times_grad", "edge_saliency", "edge_input_times_grad"):
        assert np.array_equal(base_saliency[key], unscored_saliency[key])

    assert not np.allclose(base_saliency["node_saliency"], scored_saliency["node_saliency"])
    assert not np.allclose(base_saliency["edge_saliency"], scored_saliency["edge_saliency"])
