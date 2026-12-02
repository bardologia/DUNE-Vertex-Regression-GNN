"""Optuna-based hyperparameter optimization pipeline for GNN architectures."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping
from copy            import deepcopy
from dataclasses     import dataclass
from pathlib         import Path
from typing          import Any

import optuna
from optuna.pruners  import MedianPruner
from optuna.samplers import TPESampler

from configuration.architectures    import ModelConfigRegistry
from configuration.entry            import TuneEntryConfig
from configuration.shared           import IoNames
from configuration.training.general import OptimizerConfig
from models                         import get_model
from tools.monitoring.logger        import Logger
from tools.runtime.reproducibility  import Reproducibility

from pipelines.dataset.pipeline    import DatasetPipeline
from pipelines.shared.run_metadata import LightweightRunContext
from pipelines.training.trainer    import Trainer


@dataclass(frozen=True)
class _TunerConstants:
    """Fixed Optuna study direction, parameter kinds, and file encoding for ``Tuner``."""

    study_direction  : str = "minimize"
    float_kind       : str = "float"
    int_kind         : str = "int"
    categorical_kind : str = "categorical"
    train_split      : str = "train"
    text_encoding    : str = "utf-8"


class Tuner:
    """Searches architecture and optimizer hyperparameters with TPE sampling and median pruning.

    Attributes:
        entry           : Tuning entry configuration.
        logger          : Structured logger for study progress.
        tuning          : Tuning trial budget and pruner configuration.
        training_config : Base training configuration cloned per trial.
        tuner_directory : Output directory holding trial checkpoints and ``best_trial.json``.
        study           : Active Optuna study once ``optimize`` starts, else ``None``.
        model_space     : Search space declared by the selected model architecture.
        optimizer_space : Search space declared by ``OptimizerConfig``.
    """

    def __init__(self, entry_config: TuneEntryConfig, logger: Logger) -> None:
        """Initialize the tuner, create its output directory, and load search spaces.

        Args:
            entry_config : Resolved tuning configuration naming the target model and budgets.
            logger       : Logger for study diagnostics and summaries.
        """
        self.entry           = entry_config
        self.logger          = logger
        self.tuning          = entry_config.tuning
        self.training_config = entry_config.training
        self.tuner_directory = Path(entry_config.training.io.tuner_base_dir) / entry_config.model_name

        self.tuner_directory.mkdir(parents=True, exist_ok=True)

        self.study : optuna.Study | None = None

        self.model_space     = ModelConfigRegistry.by_name()[entry_config.model_name].tunable_params()
        self.optimizer_space = OptimizerConfig.tunable_params()

    def _prepare_data(self) -> None:
        """Build cached datasets and single-worker train/validation loaders for tuning trials."""
        self.dataset_pipeline                 = DatasetPipeline(self.entry.dataset, self.logger)
        self.datasets, self.stats             = self.dataset_pipeline.run()
        self.train_loader, self.val_loader, _ = DatasetPipeline.build_loaders(self.datasets, self.tuning.batch_size, num_workers=0, logger=self.logger)

    def _objective(self, trial: optuna.Trial) -> float:
        """Train one trial configuration and return its best validation loss.

        Args:
            trial : Active Optuna trial providing parameter suggestions and pruning hooks.

        Returns:
            Lowest validation loss observed across the trial's epochs.

        Raises:
            optuna.TrialPruned : If validation loss becomes non-finite or the pruner stops the trial.
        """
        Reproducibility.seed_everything(self.tuning.random_state + trial.number)

        model_overrides, optimizer_overrides = self._suggest(trial)

        training_config = deepcopy(self.training_config)
        for field_name, value in optimizer_overrides.items():
            setattr(training_config.optimizer, field_name, value)

        training_config.loop.epochs               = self.tuning.epochs
        training_config.loop.tuning_mode          = True
        training_config.loop.batch_size           = self.tuning.batch_size
        training_config.loop.validation_frequency = 1

        model_overrides = self.dataset_pipeline.resolve_model_overrides(self.entry.model_name, model_overrides, self.datasets[_TunerConstants.train_split])

        model, _ = get_model(self.entry.model_name, **model_overrides)
        context  = LightweightRunContext(self.logger, self.tuner_directory / IoNames.trial_dir.format(number=trial.number) / IoNames.best_model_file)
        trainer  = Trainer(model, self.stats, training_config, context)

        best_validation_loss = float("inf")
        for epoch in range(self.tuning.epochs):
            _, validation_loss, _ = trainer.run_epoch(self.train_loader, self.val_loader, epoch)

            if not math.isfinite(validation_loss):
                self.logger.warning(f"Trial {trial.number}: non-finite validation loss at epoch {epoch + 1}; pruning the trial.")
                raise optuna.TrialPruned()

            best_validation_loss = min(best_validation_loss, validation_loss)

            trial.report(validation_loss, epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()

        return best_validation_loss

    def _suggest(self, trial: optuna.Trial) -> tuple[dict[str, Any], dict[str, Any]]:
        """Sample architecture and optimizer overrides for one Optuna trial."""
        return self._sample(trial, self.model_space), self._sample(trial, self.optimizer_space)

    def _sample(self, trial: optuna.Trial, space: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
        """Draw parameter values from a search-space mapping via Optuna suggestion APIs.

        Args:
            trial : Active Optuna trial.
            space : Mapping from parameter name to type/bounds/choices descriptor.

        Returns:
            Dictionary mapping each parameter name to its sampled value.

        Raises:
            ValueError : If a parameter descriptor declares an unsupported ``type``.
        """
        sampled: dict[str, Any] = {}
        for name, specification in space.items():
            kind = specification["type"]
            if kind == _TunerConstants.float_kind:
                sampled[name] = trial.suggest_float(name, specification["low"], specification["high"], step=specification.get("step"), log=specification.get("log", False))
            elif kind == _TunerConstants.int_kind:
                sampled[name] = trial.suggest_int(name, specification["low"], specification["high"])
            elif kind == _TunerConstants.categorical_kind:
                sampled[name] = trial.suggest_categorical(name, specification["choices"])
            else:
                raise ValueError(f"Unknown tunable type '{kind}' for '{name}'")

        return sampled

    def _persist_results(self) -> None:
        """Write the best trial metrics and separated overrides to ``best_trial.json``."""
        model_overrides, optimizer_overrides = self.build_best_overrides()

        record = {
            "model_name"          : self.entry.model_name,
            "best_value"          : self.study.best_value,
            "best_trial_number"   : self.study.best_trial.number,
            "random_state"        : self.tuning.random_state,
            "n_trials"            : self.tuning.n_trials,
            "best_params"         : self.study.best_params,
            "model_overrides"     : model_overrides,
            "optimizer_overrides" : optimizer_overrides,
        }

        results_path = self.tuner_directory / IoNames.best_trial_file
        results_path.write_text(json.dumps(record, indent=IoNames.json_indent), encoding=_TunerConstants.text_encoding)
        self.logger.subsection(f"Best hyperparameters saved to {results_path}")

    def build_best_overrides(self) -> tuple[dict[str, Any], dict[str, Any]]:
        """Split ``self.study.best_params`` into architecture and optimizer override dictionaries.

        Returns:
            Tuple of ``(model_overrides, optimizer_overrides)``.
        """
        best_parameters     = self.study.best_params
        optimizer_keys      = set(self.optimizer_space)
        model_overrides     = {key: value for key, value in best_parameters.items() if key not in optimizer_keys}
        optimizer_overrides = {key: value for key, value in best_parameters.items() if key in optimizer_keys}
        return model_overrides, optimizer_overrides

    def optimize(self) -> optuna.Study:
        """Validate budgets, run the Optuna study, persist best parameters, and return the study.

        Returns:
            Completed ``optuna.Study`` instance.

        Raises:
            ValueError : If ``warmup_trials`` or ``startup_trials`` is not smaller than ``n_trials``.
        """
        self.logger.section("[Hyperparameter Tuning]")

        if self.tuning.warmup_trials >= self.tuning.n_trials:
            raise ValueError(f"warmup_trials ({self.tuning.warmup_trials}) must be smaller than n_trials ({self.tuning.n_trials}) for the median pruner to ever activate.")

        if self.tuning.startup_trials >= self.tuning.n_trials:
            raise ValueError(f"startup_trials ({self.tuning.startup_trials}) must be smaller than n_trials ({self.tuning.n_trials}) for the TPE sampler to ever model the objective; otherwise every trial is random search.")

        self._prepare_data()

        sampler    = TPESampler(seed=self.tuning.random_state, n_startup_trials=self.tuning.startup_trials)
        pruner     = MedianPruner(n_startup_trials=self.tuning.warmup_trials, n_warmup_steps=self.tuning.warmup_steps)
        self.study = optuna.create_study(direction=_TunerConstants.study_direction, sampler=sampler, pruner=pruner)

        self.study.optimize(self._objective, n_trials=self.tuning.n_trials)

        self.logger.subsection(f"Best value: {self.study.best_value:.4f}")
        self.logger.kv_table(self.study.best_params, title="Best Hyperparameters")
        self._persist_results()
        return self.study
