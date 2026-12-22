"""Hyperparameter tuning, artifact writing, and orchestration for tabular baselines."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from datetime        import datetime
from pathlib         import Path
from typing          import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy             as np
import optuna
import torch
from optuna.samplers import TPESampler

from configuration.baseline.general     import BaselineBoosterConfig, BaselineImportance, BaselineLabels, BaselineSearchConfig
from configuration.data.general         import CoordinateAxes, DatasetSplits
from configuration.entry                import BaselineEntryConfig
from configuration.shared               import IoNames
from pipelines.baseline.boosters        import BaselineFamilies, BoostedAxisEnsemble
from pipelines.baseline.features        import TabularSplitBuilder
from pipelines.inference.report         import PublicationStyle
from pipelines.inference.scoring        import InferenceMetrics
from pipelines.shared.coordinate_errors import CoordinateErrors
from pipelines.shared.store_geometry    import StoreGeometryRecord
from tools.monitoring.logger            import Logger
from tools.reporting.markdown           import MarkdownDoc, MarkdownTable
from tools.runtime.config_cli           import ConfigCli
from tools.runtime.reproducibility      import Reproducibility


@dataclass(frozen=True)
class _BaselineSettings:
    """Private runtime literals for baseline tuning and figure generation."""

    optuna_direction : str = "minimize"
    plot_backend     : str = "Agg"


class BoosterTuner:
    """Tune one booster family via Optuna TPE optimization on validation 3D RMS.

    Attributes:
        family  : Baseline ensemble class being tuned.
        booster : Booster training limits and hardware settings.
        search  : Optuna trial count, startup count, and RNG seed.
        seed    : Random seed passed to each fitted ensemble.
        logger  : Logger for best-trial summaries.
    """

    def __init__(self, family: type[BoostedAxisEnsemble], booster_config: BaselineBoosterConfig, search_config: BaselineSearchConfig, seed: int, splits: Mapping[str, tuple[np.ndarray, np.ndarray, np.ndarray]], logger: Logger) -> None:
        """Bind data splits and tuning settings for one baseline family.

        Args:
            family         : Booster ensemble class implementing ``search_space`` and ``fit``.
            booster_config : Booster estimator and early-stopping limits.
            search_config  : Optuna TPE trial budget and seed.
            seed           : Random seed propagated into ensemble fitting.
            splits         : Mapping containing ``"train"`` and ``"val"`` feature tuples.
            logger         : Logger for reporting the best trial.
        """
        self.family  = family
        self.booster = booster_config
        self.search  = search_config
        self.seed    = seed
        self.logger  = logger

        self.train_features, self.train_targets, _                                = splits["train"]
        self.validation_features, self.validation_targets, self.validation_scored = splits["val"]

    def _objective(self, trial: optuna.Trial) -> float:
        """Fit one trial candidate and return its held-out validation 3D RMS."""
        params      = self.family.search_space(trial)
        model       = self.family(self.booster, self.seed).fit(self.train_features, self.train_targets, self.validation_features, self.validation_targets, self.validation_scored, params)
        predictions = model.predict(self.validation_features)
        return float(CoordinateErrors().update(torch.from_numpy(predictions - self.validation_targets), torch.from_numpy(self.validation_scored)).results()["rms_3d"])

    def optimize(self) -> optuna.Study:
        """Execute Optuna hyperparameter search and log the winning trial.

        Returns:
            Completed Optuna study object.

        Raises:
            ValueError : If ``startup_trials`` is not smaller than ``n_trials``.
        """
        if self.search.startup_trials >= self.search.n_trials:
            raise ValueError(f"startup_trials ({self.search.startup_trials}) must be smaller than n_trials ({self.search.n_trials}) for the TPE sampler to ever model the objective; otherwise every trial is random search.")

        sampler = TPESampler(seed=self.search.random_state, n_startup_trials=self.search.startup_trials)
        study   = optuna.create_study(direction=_BaselineSettings.optuna_direction, sampler=sampler)
        study.optimize(self._objective, n_trials=self.search.n_trials)

        self.logger.subsection(f"{self.family.LABEL} best val 3D RMS: {study.best_value:.4f} m (trial {study.best_trial.number})")
        self.logger.kv_table(study.best_params, title=f"{self.family.LABEL} Best Hyperparameters")
        return study


class BaselineRunWriter:
    """Persist metadata, metrics, feature importances, and reports for a baseline run.

    Attributes:
        run_directory      : Root output directory for the baseline run.
        metadata_directory : Subdirectory holding JSON configuration and metric records.
        checkpoint_dir     : Subdirectory holding serialized booster checkpoints.
        analysis_directory : Subdirectory holding reports and feature-importance figures.
        logger             : Logger for reporting written artifacts.
    """

    def __init__(self, run_directory: Path | str, logger: Logger) -> None:
        """Create an empty run directory layout for one baseline model family.

        Args:
            run_directory : Target directory for the run artifacts.
            logger        : Logger for report notifications.

        Raises:
            FileExistsError : If ``run_directory`` already exists and is non-empty.
        """
        self.run_directory      = Path(run_directory)
        self.metadata_directory = self.run_directory / IoNames.metadata_dir
        self.checkpoint_dir     = self.run_directory / IoNames.checkpoints_dir
        self.analysis_directory = self.run_directory / IoNames.analysis_dir
        self.logger             = logger

        if self.run_directory.exists() and any(self.run_directory.iterdir()):
            raise FileExistsError(f"Run directory {self.run_directory} already exists and is not empty; remove it or choose a different run_name so metrics, models, and reports cannot be mixed across separate runs.")

        for directory in (self.metadata_directory, self.checkpoint_dir, self.analysis_directory):
            directory.mkdir(parents=True, exist_ok=True)

    def write_resolved_config(self, model_name: str, entry_config: BaselineEntryConfig) -> Path:
        """Write the flattened baseline configuration and model name to JSON."""
        return self._write_json(self.metadata_directory / IoNames.resolved_config_file, {"model_name": model_name, **ConfigCli.to_mapping(entry_config)})

    def write_store_geometry(self, store_geometry: Mapping[str, Any]) -> Path:
        """Save the sensor store geometry fingerprint and channel count."""
        return StoreGeometryRecord(self.metadata_directory).save(dict(store_geometry))

    def write_split(self, split_base_ids: Mapping[str, Sequence[int]]) -> Path:
        """Persist the base event identifiers assigned to each dataset split."""
        return self._write_json(self.metadata_directory / IoNames.split_base_ids_file, {split: list(ids) for split, ids in split_base_ids.items()})

    def write_best_trial(self, record: Mapping[str, Any]) -> Path:
        """Save the winning Optuna trial summary to JSON."""
        return self._write_json(self.metadata_directory / IoNames.best_trial_file, record)

    def write_metrics(self, per_split_metrics: Mapping[str, Mapping[str, float | int]]) -> Path:
        """Save evaluation metrics for every split alongside physical units."""
        return self._write_json(self.metadata_directory / IoNames.metrics_file, {"unit": CoordinateAxes.unit, "splits": per_split_metrics})

    def _plot_importances(self, label: str, ranked: Sequence[tuple[str, float]]) -> None:
        """Render a horizontal bar chart of the top gain-ranked features.

        Args:
            label  : Display label of the baseline model family.
            ranked : Ordered ``(feature_name, gain_share)`` pairs, highest first.
        """
        matplotlib.use(_BaselineSettings.plot_backend)
        PublicationStyle.apply()

        names  = [name for name, _ in ranked][::-1]
        shares = [share for _, share in ranked][::-1]

        figure, axes = plt.subplots(figsize=BaselineImportance.figure)
        axes.barh(names, shares, color=BaselineImportance.bar_color)
        axes.set_xlabel("Mean gain share across coordinate models")
        axes.set_title(f"{label} feature importance")

        figure.tight_layout()
        figure.savefig(self.analysis_directory / IoNames.feature_importance_figure, bbox_inches="tight")
        plt.close(figure)

    def write_importances(self, label: str, importances: Mapping[str, float]) -> None:
        """Write ranked gain importances to JSON and plot the top features."""
        ranked = sorted(importances.items(), key=lambda item: item[1], reverse=True)
        self._write_json(self.analysis_directory / IoNames.feature_importance_file, dict(ranked))
        self._plot_importances(label, ranked[: BaselineImportance.top_count])

    def _write_json(self, path: Path, payload: Mapping[str, Any]) -> Path:
        """Serialize ``payload`` as UTF-8 indented JSON to ``path``."""
        path.write_text(json.dumps(payload, indent=IoNames.json_indent), encoding="utf-8")
        return path

    def _metrics_table(self, per_split_metrics: Mapping[str, Mapping[str, float | int]]) -> MarkdownTable:
        """Build the per-split coordinate error table for the baseline report."""
        columns = ["Split", "3D RMS [m]", "MAE x [m]", "MAE y [m]", "MAE z [m]"]
        table   = MarkdownTable(columns, align=["left"] + ["right"] * (len(columns) - 1))
        for split_name, metrics in per_split_metrics.items():
            table.add_row(split_name, f"{metrics['rms_3d']:.4f}", f"{metrics['mae_x']:.4f}", f"{metrics['mae_y']:.4f}", f"{metrics['mae_z']:.4f}")
        return table

    def write_report(self, family: type[BoostedAxisEnsemble], entry_config: BaselineEntryConfig, study: optuna.Study, model: BoostedAxisEnsemble, per_split_metrics: Mapping[str, Mapping[str, float | int]]) -> Path:
        """Generate the Markdown summary report for one fitted baseline run.

        Args:
            family            : Baseline ensemble class evaluated in this run.
            entry_config      : Resolved baseline entry configuration.
            study             : Completed Optuna hyperparameter study.
            model             : Final fitted ensemble for the winning trial.
            per_split_metrics : Evaluation metrics keyed by dataset split name.

        Returns:
            Path to the saved Markdown report.
        """
        document = MarkdownDoc(f"{family.LABEL} baseline")
        document.paragraph(f"Tuned {family.LABEL} baseline for vertex regression: one booster per coordinate, trained on summary features of the realized light with early stopping on the validation split. The training split is octant-expanded when data.augment_octants is on; validation and test contain clean base events only.")

        document.kv_table({
            "trials"          : len(study.trials),
            "best_trial"      : study.best_trial.number,
            "best_val_rms_3d" : f"{study.best_value:.4f} m",
            "best_iterations" : ", ".join(str(value) for value in model.best_iterations()),
            "octants"         : entry_config.dataset.data.augment_octants,
            "seed"            : entry_config.seed,
        }, header=("Search", "Value"))

        document.heading("Best hyperparameters", level=2)
        document.kv_table(study.best_params)

        document.heading("Metrics", level=2)
        document.table(self._metrics_table(per_split_metrics))

        document.heading("Feature importance", level=2)
        document.image("feature importance", IoNames.feature_importance_figure)

        report_path = document.save(self.analysis_directory / IoNames.report_file)
        self.logger.subsection(f"Baseline report written to {report_path}")
        return report_path


class BaselinePipeline:
    """Orchestrate feature extraction, tuning, final fit, evaluation, and reporting.

    Attributes:
        entry         : Resolved baseline entry configuration.
        logger        : Logger for progress, metrics tables, and artifact paths.
        resolved_name : Run tag resolved from ``entry.run_name`` or current timestamp.
        builder       : Tabular split builder populated during data preparation.
        splits        : Extracted tabular splits keyed by dataset split name.
    """

    def __init__(self, entry_config: BaselineEntryConfig, logger: Logger) -> None:
        """Initialize the baseline pipeline with configuration and logger.

        Args:
            entry_config : Baseline entry configuration specifying models and dataset.
            logger       : Logger instance for the run.
        """
        self.entry  = entry_config
        self.logger = logger

        stamp              = datetime.now().strftime(IoNames.run_stamp_format)
        self.resolved_name = entry_config.run_name if entry_config.run_name else stamp

        self.builder : TabularSplitBuilder | None                                       = None
        self.splits  : dict[str, tuple[np.ndarray, np.ndarray, np.ndarray]] | None      = None

    def _validate_models(self) -> tuple[str, ...]:
        """Validate requested baseline model keys against the family registry.

        Returns:
            Tuple of validated baseline family keys.

        Raises:
            ValueError : If no baseline model family is selected.
            KeyError   : If any requested model key is unknown.
        """
        families = BaselineFamilies.by_key()
        models   = tuple(self.entry.models)
        unknown  = tuple(key for key in models if key not in families)

        if not models:
            raise ValueError(f"models is empty; select at least one of {tuple(families)}.")
        if unknown:
            raise KeyError(f"Unknown baseline model(s) {unknown}. Expected any of {tuple(families)}.")
        return models

    def _prepare_data(self) -> None:
        """Seed RNG state and extract tabular train, validation, and test splits."""
        Reproducibility.seed_everything(self.entry.seed)

        self.builder = TabularSplitBuilder(self.entry.dataset, self.entry.baseline.features, self.logger)
        self.splits  = self.builder.run()

    def _tune(self, family: type[BoostedAxisEnsemble]) -> optuna.Study:
        """Run hyperparameter optimization for one baseline family."""
        self.logger.section(f"[Hyperparameter Search | {family.LABEL}]")
        return BoosterTuner(family, self.entry.baseline.booster, self.entry.baseline.search, self.entry.seed, self.splits, self.logger).optimize()

    def _final_fit(self, family: type[BoostedAxisEnsemble], best_params: Mapping[str, float | int]) -> BoostedAxisEnsemble:
        """Fit the final ensemble for ``family`` using the best trial hyperparameters."""
        self.logger.section(f"[Final Fit | {family.LABEL}]")

        train_features, train_targets, _                           = self.splits["train"]
        validation_features, validation_targets, validation_scored = self.splits["val"]
        return family(self.entry.baseline.booster, self.entry.seed).fit(train_features, train_targets, validation_features, validation_targets, validation_scored, best_params)

    def _evaluate(self, family: type[BoostedAxisEnsemble], model: BoostedAxisEnsemble) -> dict[str, dict[str, float | int]]:
        """Score a fitted baseline ensemble across train, validation, and test splits."""
        per_split_metrics: dict[str, dict[str, float | int]] = {}
        for split_name in DatasetSplits.names:
            features, targets, scored     = self.splits[split_name]
            predictions                   = model.predict(features)
            per_split_metrics[split_name] = InferenceMetrics(self.logger).compute(torch.from_numpy(predictions), torch.from_numpy(targets), torch.from_numpy(scored), stage=f"{family.KEY}/{split_name}")
        return per_split_metrics

    def _write_run(self, family: type[BoostedAxisEnsemble], study: optuna.Study, model: BoostedAxisEnsemble, per_split_metrics: Mapping[str, Mapping[str, float | int]]) -> Path:
        """Persist all configuration, metrics, importance plots, reports, and models.

        Args:
            family            : Baseline ensemble class for the completed run.
            study             : Completed Optuna hyperparameter study.
            model             : Final fitted baseline ensemble.
            per_split_metrics : Split-keyed evaluation metrics.

        Returns:
            Path to the created baseline run directory.
        """
        run_directory = Path(self.entry.baseline.io.log_base_dir) / IoNames.baseline_run_dir.format(family=family.KEY, run=self.resolved_name)
        writer        = BaselineRunWriter(run_directory, self.logger)

        writer.write_resolved_config(BaselineLabels.model_name.format(family=family.KEY), self.entry)
        writer.write_store_geometry(self.builder.store_geometry)
        writer.write_split(self.builder.split_base_ids)
        writer.write_best_trial({
            "model_name"        : BaselineLabels.model_name.format(family=family.KEY),
            "best_value"        : study.best_value,
            "best_trial_number" : study.best_trial.number,
            "random_state"      : self.entry.baseline.search.random_state,
            "n_trials"          : self.entry.baseline.search.n_trials,
            "best_params"       : study.best_params,
            "best_iterations"   : model.best_iterations(),
        })
        writer.write_metrics(per_split_metrics)
        writer.write_importances(family.LABEL, model.importances(self.builder.feature_names))
        writer.write_report(family, self.entry, study, model, per_split_metrics)
        model.save(writer.checkpoint_dir)

        self.logger.subsection(f"Baseline run written to {run_directory}")
        return run_directory

    def _log_comparison(self, summary: Mapping[str, Mapping[str, Any]]) -> str:
        """Log a comparison table across families and return the best family key."""
        rows: list[dict[str, str]] = []
        for key, payload in summary.items():
            rows.append({
                "Model"          : BaselineFamilies.by_key()[key].LABEL,
                "Val 3D RMS"     : f"{payload['metrics']['val']['rms_3d']:.4f}",
                "Test 3D RMS"    : f"{payload['metrics']['test']['rms_3d']:.4f}",
                "Test MAE x/y/z" : " / ".join(f"{payload['metrics']['test'][f'mae_{name}']:.4f}" for name in CoordinateAxes.names),
            })
        self.logger.metrics_table(rows, ["Model", "Val 3D RMS", "Test 3D RMS", "Test MAE x/y/z"], title="Baseline Comparison [m]")

        strongest = min(summary, key=lambda key: summary[key]["metrics"]["val"]["rms_3d"])
        self.logger.subsection(f"Strongest baseline by val 3D RMS: {BaselineFamilies.by_key()[strongest].LABEL} (test 3D RMS {summary[strongest]['metrics']['test']['rms_3d']:.4f} m)")
        return strongest

    def run(self) -> dict[str, Any]:
        """Run the end-to-end tabular baseline pipeline for all selected families.

        Returns:
            Summary dictionary containing per-family run metadata and ``"strongest"``.
        """
        self.logger.section("[Baseline Pipeline]")

        models = self._validate_models()
        self._prepare_data()

        summary: dict[str, Any] = {}
        for key in models:
            family            = BaselineFamilies.by_key()[key]
            study             = self._tune(family)
            model             = self._final_fit(family, study.best_params)
            per_split_metrics = self._evaluate(family, model)
            run_directory     = self._write_run(family, study, model, per_split_metrics)

            summary[key] = {"run_directory": str(run_directory), "best_value": study.best_value, "metrics": per_split_metrics}

        summary["strongest"] = self._log_comparison(summary)
        return summary
