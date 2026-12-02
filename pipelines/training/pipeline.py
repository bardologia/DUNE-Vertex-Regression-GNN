"""End-to-end single-run GNN training pipeline."""

from __future__ import annotations

import copy
from collections.abc import Collection, Mapping
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

import torch
from torch.utils.data     import Dataset
from torch_geometric.data import Data

from configuration.entry           import TrainEntryConfig
from configuration.shared          import IoNames
from models                        import get_model
from tools.monitoring.logger       import Logger
from tools.runtime.reproducibility import Reproducibility

from pipelines.dataset.pipeline     import DatasetPipeline
from pipelines.inference            import InferencePipeline
from pipelines.shared.overfit_check import OverfitCheck
from pipelines.shared.run_metadata  import LightweightRunContext, TrainingRunMetadata
from pipelines.training.trainer     import OptimizerOverrideApplier, Trainer


@dataclass(frozen=True)
class _TrainingSplitKeys:
    """Dictionary keys shared across dataset preparation, model overrides, and summaries."""

    train_split       : str = "train"
    input_dim_key     : str = "input_dim"
    edge_dim_key      : str = "edge_dim"
    run_directory_key : str = "run_directory"


class TrainingPipeline:
    """Orchestrates dataset loading, model construction, overfit gating, training, and inference.

    Attributes:
        entry           : Entry configuration specifying model, dataset, and training settings.
        training_config : Training hyperparameter block extracted from ``entry``.
        external_logger : Optional caller-provided logger overriding run-local file logging.
        explicit_paths  : Dotted config paths explicitly passed on the CLI.
    """

    def __init__(
        self,
        entry_config   : TrainEntryConfig,
        logger         : Logger | None          = None,
        explicit_paths : Collection[str] | None = None,
    ) -> None:
        """Store entry configuration, optional logger, and explicit CLI override paths.

        Args:
            entry_config   : Resolved training entry configuration.
            logger         : Optional external logger; defaults to the run directory logger.
            explicit_paths : Dotted CLI override paths preserved over model defaults.
        """
        self.entry           = entry_config
        self.training_config = entry_config.training
        self.external_logger = logger
        self.explicit_paths  = explicit_paths

    def _prepare_run(self) -> None:
        """Seed RNGs, create run directories and metadata handles, and log run settings."""
        Reproducibility.seed_everything(self.entry.seed)

        self.run_metadata = TrainingRunMetadata(
            self.training_config,
            self.entry.model_name,
            self.training_config.io.log_base_dir,
            run_name = self.entry.run_name or None,
            logger   = self.external_logger,
        )
        self.logger = self.run_metadata.logger

        self.logger.section("[Training Pipeline]")
        self.logger.kv_table({
            "Model"       : self.entry.model_name,
            "Seed"        : self.entry.seed,
            "Device"      : self.training_config.loop.device,
            "Epochs"      : self.training_config.loop.epochs,
            "Infer after" : self.entry.infer_after,
        })

    def _prepare_data(self) -> None:
        """Build train/val/test graph datasets, normalization stats, and PyG DataLoaders."""
        self.dataset_pipeline     = DatasetPipeline(self.entry.dataset, self.logger)
        self.datasets, self.stats = self.dataset_pipeline.run()

        loop         = self.training_config.loop
        self.loaders = DatasetPipeline.build_loaders(self.datasets, loop.batch_size, num_workers=loop.num_workers, pin_memory=loop.pin_memory, persistent_workers=loop.persistent_workers, prefetch_factor=loop.prefetch_factor, seed=self.entry.seed, logger=self.logger)

        train_loader, val_loader, test_loader = self.loaders
        self.logger.section("[Data Loaders]")
        self.logger.kv_table({
            "Train batches"   : len(train_loader),
            "Val batches"     : len(val_loader),
            "Test batches"    : len(test_loader),
            "Batch size"      : loop.batch_size,
            "Workers"         : train_loader.num_workers,
            "Pin memory"      : loop.pin_memory,
            "Prefetch factor" : loop.prefetch_factor,
        })

    def _build_model(self) -> None:
        """Resolve feature dimensions and construct the target GNN architecture."""
        self.entry.model_overrides    = self.dataset_pipeline.resolve_model_overrides(self.entry.model_name, self.entry.model_overrides, self.datasets[_TrainingSplitKeys.train_split])
        self.model, self.model_config = get_model(self.entry.model_name, **self.entry.model_overrides)

        total_params = sum(p.numel() for p in self.model.parameters())
        self.logger.section("[Model Architecture]")
        self.logger.kv_table({
            "Architecture" : self.entry.model_name,
            "Input dim"    : self.entry.model_overrides[_TrainingSplitKeys.input_dim_key],
            "Edge dim"     : self.entry.model_overrides[_TrainingSplitKeys.edge_dim_key],
            "Parameters"   : f"{total_params:,}",
        })

    def _run_overfit_check(self) -> None:
        """Execute the optional single-batch overfit sanity check before full training."""
        check = OverfitCheck(self.training_config.overfit_check, self.run_metadata.run_directory, self.run_metadata.metadata_directory, self.logger)
        if not check.enabled:
            return

        gate_config    = check.sanitized_training_config(self.training_config)
        gate_overrides = check.sanitized_model_overrides(self.model_config, self.entry.model_overrides)

        gate_model, gate_model_config = get_model(self.entry.model_name, **gate_overrides)

        OptimizerOverrideApplier(gate_config, gate_model_config, self.explicit_paths, self.logger).run()

        gate_context = LightweightRunContext(self.logger, check.work_directory / IoNames.best_model_file)
        gate_trainer = Trainer(gate_model, self.stats, gate_config, gate_context)

        check.run(gate_trainer, self.datasets[_TrainingSplitKeys.train_split])

    def _train(self) -> dict[str, Any]:
        """Apply optimizer overrides, save run metadata, and run the training loop."""
        OptimizerOverrideApplier(self.training_config, self.model_config, self.explicit_paths, self.logger).run()

        self.run_metadata.save_store_geometry(self.dataset_pipeline.store_geometry())
        self.run_metadata.save_resolved_config(self.entry)
        self.run_metadata.save_normalization_stats(self.stats)
        self.run_metadata.save_split(self.dataset_pipeline.split_base_ids)

        trainer                     = Trainer(self.model, self.stats, self.training_config, self.run_metadata)
        train_loader, val_loader, _ = self.loaders
        return trainer.train(train_loader, val_loader)

    def _infer(self, summary: Mapping[str, Any]) -> None:
        """Run post-training inference evaluation against the completed run directory."""
        InferencePipeline(
            summary[_TrainingSplitKeys.run_directory_key],
            logger     = self.logger,
            device     = self.training_config.loop.device,
            batch_size = self.training_config.loop.batch_size,
        ).run()

    def build_pretrain_trainer(self, work_directory: Path | str, logger: Logger) -> tuple[Trainer, Dataset[Data], torch.nn.Module]:
        """Build an isolated probe trainer, training dataset, and model for preflight sizing.

        Args:
            work_directory : Directory hosting temporary preflight probe checkpoints.
            logger         : Logger bound to the preflight log file.

        Returns:
            Tuple of ``(trainer, train_dataset, model)`` configured for probing.
        """
        Reproducibility.seed_everything(self.entry.seed)

        dataset_pipeline = DatasetPipeline(self.entry.dataset, logger)
        datasets, stats  = dataset_pipeline.run()

        train_dataset       = datasets[_TrainingSplitKeys.train_split]
        overrides           = dataset_pipeline.resolve_model_overrides(self.entry.model_name, self.entry.model_overrides, train_dataset)
        model, model_config = get_model(self.entry.model_name, **overrides)

        probe_config                   = copy.deepcopy(self.training_config)
        probe_config.loop.tuning_mode  = True
        probe_config.resources.enabled = False

        OptimizerOverrideApplier(probe_config, model_config, self.explicit_paths, logger).run()

        trainer = Trainer(model, stats, probe_config, LightweightRunContext(logger, Path(work_directory) / IoNames.probe_checkpoint_file))

        return trainer, train_dataset, model

    def run(self) -> dict[str, Any]:
        """Execute all training stages and optionally launch post-training inference.

        Returns:
            Training summary dictionary returned by ``Trainer.train``.
        """
        self._prepare_run()
        try:
            self._prepare_data()
            self._build_model()
            self._run_overfit_check()
            summary = self._train()
            if self.entry.infer_after:
                self._infer(summary)
        finally:
            self.run_metadata.close()

        return summary
