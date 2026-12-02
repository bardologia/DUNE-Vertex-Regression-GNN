import numpy as np
import torch
from torch_geometric.data   import Batch, Data
from torch_geometric.loader import DataLoader

from configuration                   import LossConfig
from pipelines.dataset.normalization import FeatureGroupNormalizer, NormalizationStats
from pipelines.training.trainer      import Loss
from tools.monitoring                import Logger


def _stats() -> NormalizationStats:
    generator = np.random.default_rng(0)
    node      = FeatureGroupNormalizer.fit(generator.normal(size=(500, 8)).astype(np.float32))
    edge      = FeatureGroupNormalizer.fit(generator.normal(size=(500, 7)).astype(np.float32))
    graph     = FeatureGroupNormalizer.fit(generator.normal(size=(500, 9)).astype(np.float32))
    target    = FeatureGroupNormalizer.fit(generator.normal(size=(500, 3)).astype(np.float32))
    return NormalizationStats(node, edge, graph, target)


def _batch(scored: torch.Tensor | None = None) -> Batch:
    graphs = []
    for index in range(3):
        node_count = 20
        graphs.append(Data(
            x          = torch.randn(node_count, 8),
            edge_index = torch.randint(0, node_count, (2, node_count * 4)),
            edge_attr  = torch.randn(node_count * 4, 7),
            y          = torch.randn(1, 3),
            scored     = torch.ones(1, 3) if scored is None else scored[index:index + 1],
        ))
    return next(iter(DataLoader(graphs, batch_size=3)))


def _loss(config: LossConfig) -> Loss:
    return Loss(config, _stats(), Logger(log_dir="", name="loss", level="ERROR"))


def test_physics_loss_is_finite_and_differentiable() -> None:
    batch       = _batch()
    predictions = torch.randn(3, 3, requires_grad=True)
    config      = LossConfig(euclidean_weight=0.5, light_falloff_weight=0.5)

    result = _loss(config)(predictions, batch)
    result["total_loss"].backward()

    assert torch.isfinite(result["total_loss"])
    assert predictions.grad is not None
    assert torch.isfinite(predictions.grad).all()


def test_data_only_loss_matches_mse() -> None:
    batch       = _batch()
    predictions = torch.randn(3, 3)
    result      = _loss(LossConfig())(predictions, batch)
    expected    = torch.nn.functional.mse_loss(predictions, batch.y)
    assert abs(result["total_loss"].item() - expected.item()) < 1e-5


def test_data_loss_averages_only_scored_coordinates() -> None:
    scored      = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 1.0], [1.0, 1.0, 0.0]])
    batch       = _batch(scored)
    predictions = torch.randn(3, 3)
    result      = _loss(LossConfig())(predictions, batch)
    expected    = (((predictions - batch.y) ** 2)[scored.bool()]).mean()
    assert abs(result["total_loss"].item() - expected.item()) < 1e-5


def test_euclidean_term_scales_partial_masks_to_3d_equivalent() -> None:
    criterion     = _loss(LossConfig(euclidean_weight=1.0))
    error         = 1.5
    targets       = torch.zeros(1, 3)
    pred_one_axis = torch.tensor([[error, 0.0, 0.0]])
    pred_two_axes = torch.tensor([[error, error, 0.0]])
    pred_all_axes = torch.tensor([[error, error, error]])
    mask_one_axis = torch.tensor([[1.0, 0.0, 0.0]])
    mask_two_axes = torch.tensor([[1.0, 1.0, 0.0]])
    mask_all_axes = torch.tensor([[1.0, 1.0, 1.0]])

    term_one_axis = criterion._euclidean_term(pred_one_axis, targets, mask_one_axis)
    term_two_axes = criterion._euclidean_term(pred_two_axes, targets, mask_two_axes)
    term_all_axes = criterion._euclidean_term(pred_all_axes, targets, mask_all_axes)

    assert torch.isclose(term_one_axis, term_all_axes, atol=1e-6)
    assert torch.isclose(term_two_axes, term_all_axes, atol=1e-6)
