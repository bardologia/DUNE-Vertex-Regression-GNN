from dataclasses import dataclass, field

import pytest

from configuration               import CrossValidationConfig, ModelConfigRegistry, SplitConfig, TrainEntryConfig
from configuration.architectures import GPSCascadeConfig, GPSConfig
from configuration.data          import SplitModes
from pipelines.training.trainer  import OptimizerOverrideApplier
from tools.runtime.config_cli    import ConfigCli


class _SilentLogger:
    def section(self, *args: object) -> None:
        pass

    def kv_table(self, *args: object) -> None:
        pass

    def subsection(self, *args: object) -> None:
        pass


def test_model_config_registry_complete() -> None:
    expected = {
        "gps", "gps_lite", "gps_cascade", "gatv2", "gatv2_cascade", "gine", "gine_cascade",
        "graphsage", "pna", "gcn", "transformer", "edgeconv", "general_conv", "res_gated",
    }
    assert set(ModelConfigRegistry.by_name()) == expected


def test_cascade_head_type() -> None:
    assert GPSCascadeConfig().head_type == "cascade"


def test_model_configs_declare_tunable_params() -> None:
    for name, config_class in ModelConfigRegistry.by_name().items():
        space = config_class.tunable_params()
        assert isinstance(space, dict) and space
        for specification in space.values():
            assert specification["type"] in ("float", "int", "categorical")

    assert "heads" in ModelConfigRegistry.by_name()["gatv2"].tunable_params()
    assert "heads" not in ModelConfigRegistry.by_name()["gcn"].tunable_params()
    assert "sag_ratio" not in ModelConfigRegistry.by_name()["gps"].tunable_params()


def test_sagpool_config_exposes_sag_ratio() -> None:
    @dataclass
    class SagPoolConfig(GPSConfig):
        pooling : str = "sagpool_multiscale"

    assert "sag_ratio" in SagPoolConfig.tunable_params()


def test_gps_declares_lower_optimizer_overrides() -> None:
    overrides = GPSConfig().optimizer_overrides
    assert overrides["learning_rate_encoder"] < 1e-3
    assert overrides["learning_rate_regression_head"] < 1e-2
    assert ModelConfigRegistry.by_name()["gcn"]().optimizer_overrides == {}


def test_optimizer_overrides_applied_and_cli_wins() -> None:
    entry = TrainEntryConfig()
    OptimizerOverrideApplier(entry.training, GPSConfig(), explicit_paths=set(), logger=_SilentLogger()).run()
    assert entry.training.optimizer.learning_rate_encoder == GPSConfig().optimizer_overrides["learning_rate_encoder"]

    entry                                          = TrainEntryConfig()
    entry.training.optimizer.learning_rate_encoder = 5e-4
    OptimizerOverrideApplier(entry.training, GPSConfig(), explicit_paths={"training.optimizer.learning_rate_encoder"}, logger=_SilentLogger()).run()
    assert entry.training.optimizer.learning_rate_encoder == 5e-4
    assert entry.training.optimizer.learning_rate_pool    == GPSConfig().optimizer_overrides["learning_rate_pool"]


def test_optimizer_overrides_reject_unknown_field() -> None:
    @dataclass
    class BadConfig(GPSConfig):
        optimizer_overrides : dict[str, float] = field(default_factory=lambda: {"nonexistent_lr": 1.0})

    with pytest.raises(ValueError):
        OptimizerOverrideApplier(TrainEntryConfig().training, BadConfig(), set(), _SilentLogger()).run()


def test_default_gps_config_dimensions() -> None:
    config = GPSConfig()
    assert config.input_dim      == 17
    assert config.edge_dim       == 23
    assert config.output_dim     == 3
    assert config.pooling        == "mean_max_sum"
    assert config.drop_path_rate == 0.0


def test_configcli_nested_overrides() -> None:
    config = TrainEntryConfig()
    argv   = [
        "--model_name", "gatv2",
        "--training.loop.epochs", "7",
        "--training.optimizer.learning_rate_encoder", "2e-3",
        "--dataset.split.plane_stride", "5",
        "--dataset.data.subset_fraction", "0.5",
        "--dataset.augmentation.enabled", "true",
        "--model_overrides", "{'hidden_dim': 64, 'num_layers': 3}",
    ]
    config = ConfigCli(config).apply(argv)

    assert config.model_name                                           == "gatv2"
    assert config.training.loop.epochs                                 == 7
    assert abs(config.training.optimizer.learning_rate_encoder - 2e-3) < 1e-12
    assert config.dataset.split.plane_stride                           == 5
    assert abs(config.dataset.data.subset_fraction - 0.5)              < 1e-12
    assert config.dataset.augmentation.enabled                         is True
    assert config.model_overrides                                      == {"hidden_dim": 64, "num_layers": 3}


def test_configcli_mapping_roundtrip() -> None:
    config  = TrainEntryConfig()
    mapping = ConfigCli.to_mapping(config)
    assert "training.loop.epochs" in mapping
    assert "model_name" in mapping


def test_split_and_cv_config_defaults() -> None:
    split = SplitConfig()
    cv    = CrossValidationConfig()

    assert split.mode         == SplitModes.planes
    assert split.plane_stride == 6
    assert split.plane_offset == 3
    assert split.val_stride   == 12
    assert split.val_offset   == 6
    assert split.gap_width    == 1
    assert split.block_bounds == (3, 6, 3, 6, 18, 36)
    assert split.random_state == 42
    assert not hasattr(split, "val_share")
    assert cv.n_folds         == 6
    assert cv.random_state    == 42
    assert not hasattr(cv, "val_share")
