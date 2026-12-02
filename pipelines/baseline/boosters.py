"""Per-coordinate gradient-boosted regression ensembles for tabular baselines."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses     import dataclass
from pathlib         import Path

import lightgbm
import numpy as np
import optuna
import xgboost

from configuration.baseline.general import BaselineBoosterConfig, BaselineImportance, BaselineLabels, LightGbmSearchSpace, XgBoostSearchSpace
from configuration.data.general     import CoordinateAxes
from configuration.shared           import IoNames


@dataclass(frozen=True)
class _BoosterDefaults:
    """Fixed estimator options shared across baseline booster backends."""

    importance_type      : str = "gain"
    lightgbm_eval_metric : str = "l2"
    xgboost_tree_method  : str = "hist"
    xgboost_eval_metric  : str = "rmse"


class BoostedAxisEnsemble:
    """Per-coordinate ensemble fitting one gradient-boosted regressor per axis.

    Attributes:
        booster : Hyperparameter and execution limits for the booster backend.
        seed    : Base random seed offset by axis index during fitting.
        models  : Fitted per-coordinate regressors in coordinate-axis order.
    """

    KEY   : str
    LABEL : str

    def __init__(self, booster_config: BaselineBoosterConfig, seed: int) -> None:
        """Initialize an unfitted per-axis booster ensemble.

        Args:
            booster_config : Booster training limits and hardware settings.
            seed           : Base random seed used for deterministic fitting.
        """
        self.booster = booster_config
        self.seed    = int(seed)

        self.models : list[lightgbm.LGBMRegressor | xgboost.XGBRegressor] = []

    @staticmethod
    def search_space(trial: optuna.Trial) -> dict[str, float | int]:
        """Sample backend-specific hyperparameters from an Optuna trial."""
        raise NotImplementedError

    def _fit_axis(self, features: np.ndarray, target: np.ndarray, validation_features: np.ndarray, validation_target: np.ndarray, params: Mapping[str, float | int], axis_index: int) -> lightgbm.LGBMRegressor | xgboost.XGBRegressor:
        """Fit one regressor for a single coordinate axis."""
        raise NotImplementedError

    def fit(self, features: np.ndarray, targets: np.ndarray, validation_features: np.ndarray, validation_targets: np.ndarray, validation_scored: np.ndarray, params: Mapping[str, float | int]) -> BoostedAxisEnsemble:
        """Fit one booster per target coordinate using held-out validation rows.

        Args:
            features            : Training feature matrix of shape ``(n_train, n_features)``.
            targets             : Training coordinate targets of shape ``(n_train, n_axes)``.
            validation_features : Validation feature matrix of shape ``(n_val, n_features)``.
            validation_targets  : Validation coordinate targets of shape ``(n_val, n_axes)``.
            validation_scored   : Boolean mask selecting scored validation rows per axis.
            params              : Hyperparameter mapping passed to the underlying booster.

        Returns:
            Fitted ensemble instance.
        """
        self.models = []
        features    = np.ascontiguousarray(features)

        for axis_index in range(targets.shape[1]):
            rows              = validation_scored[:, axis_index]
            target            = np.ascontiguousarray(targets[:, axis_index])
            validation_axis   = np.ascontiguousarray(validation_features[rows])
            validation_target = np.ascontiguousarray(validation_targets[rows, axis_index])

            self.models.append(self._fit_axis(features, target, validation_axis, validation_target, params, axis_index))

        return self

    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict three-dimensional coordinates for each row in ``features``."""
        return np.column_stack([model.predict(features) for model in self.models]).astype(np.float32)

    def _best_iteration(self, model: lightgbm.LGBMRegressor | xgboost.XGBRegressor) -> int:
        """Extract the early-stopped best iteration from a fitted axis regressor."""
        raise NotImplementedError

    def best_iterations(self) -> list[int]:
        """Return the early-stopped best iteration index for each coordinate model."""
        return [int(self._best_iteration(model)) for model in self.models]

    def importances(self, feature_names: Sequence[str]) -> dict[str, float]:
        """Compute normalized mean gain importances across all coordinate models.

        Args:
            feature_names : Ordered feature names matching the training matrix columns.

        Returns:
            Mapping from feature name to normalized mean gain share.
        """
        gains = np.mean([np.asarray(model.feature_importances_, dtype=np.float64) for model in self.models], axis=0)
        share = gains / (gains.sum() + BaselineImportance.gain_epsilon)
        return {name: float(value) for name, value in zip(feature_names, share)}

    def save(self, directory: Path) -> list[Path]:
        """Serialize all fitted coordinate boosters into ``directory``."""
        raise NotImplementedError


class LightGbmBaseline(BoostedAxisEnsemble):
    """Per-coordinate LightGBM baseline ensemble."""

    KEY   = BaselineLabels.lightgbm_key
    LABEL = BaselineLabels.lightgbm_label

    @staticmethod
    def search_space(trial: optuna.Trial) -> dict[str, float | int]:
        """Sample LightGBM hyperparameters from ``LightGbmSearchSpace``.

        Args:
            trial : Active Optuna trial supplying hyperparameter draws.

        Returns:
            Hyperparameter dictionary for ``lightgbm.LGBMRegressor``.
        """
        return {
            "learning_rate"     : trial.suggest_float("learning_rate", *LightGbmSearchSpace.learning_rate, log=True),
            "num_leaves"        : trial.suggest_int("num_leaves", *LightGbmSearchSpace.num_leaves, log=True),
            "min_child_samples" : trial.suggest_int("min_child_samples", *LightGbmSearchSpace.min_child_samples, log=True),
            "subsample"         : trial.suggest_float("subsample", *LightGbmSearchSpace.subsample),
            "colsample_bytree"  : trial.suggest_float("colsample_bytree", *LightGbmSearchSpace.colsample_bytree),
            "reg_alpha"         : trial.suggest_float("reg_alpha", *LightGbmSearchSpace.reg_alpha, log=True),
            "reg_lambda"        : trial.suggest_float("reg_lambda", *LightGbmSearchSpace.reg_lambda, log=True),
        }

    def _fit_axis(self, features: np.ndarray, target: np.ndarray, validation_features: np.ndarray, validation_target: np.ndarray, params: Mapping[str, float | int], axis_index: int) -> lightgbm.LGBMRegressor:
        """Fit a single LightGBM regressor with early stopping on one axis.

        Args:
            features            : Contiguous training feature matrix.
            target              : Contiguous training targets for one coordinate.
            validation_features : Scored validation feature matrix for the coordinate.
            validation_target   : Scored validation targets for the coordinate.
            params              : LightGBM hyperparameter mapping.
            axis_index          : Coordinate axis index offsetting the random seed.

        Returns:
            Fitted ``lightgbm.LGBMRegressor`` instance.
        """
        model = lightgbm.LGBMRegressor(
            n_estimators    = self.booster.max_estimators,
            subsample_freq  = 1,
            importance_type = _BoosterDefaults.importance_type,
            random_state    = self.seed + axis_index,
            n_jobs          = self.booster.thread_count,
            verbose         = -1,
            **params,
        )
        model.fit(
            features,
            target,
            eval_X      = validation_features,
            eval_y      = validation_target,
            eval_metric = _BoosterDefaults.lightgbm_eval_metric,
            callbacks   = [lightgbm.early_stopping(self.booster.early_stopping_rounds, verbose=False), lightgbm.log_evaluation(period=0)],
        )
        return model

    def _best_iteration(self, model: lightgbm.LGBMRegressor | xgboost.XGBRegressor) -> int:
        """Return the early-stopped best iteration of a LightGBM regressor."""
        return int(model.best_iteration_)

    def save(self, directory: Path) -> list[Path]:
        """Write each coordinate LightGBM booster model to ``directory``.

        Args:
            directory : Target checkpoint directory for serialized booster files.

        Returns:
            List of written model file paths in coordinate-axis order.
        """
        saved: list[Path] = []
        for axis, model in zip(CoordinateAxes.names, self.models):
            path = directory / IoNames.lightgbm_model_file.format(axis=axis)
            model.booster_.save_model(str(path))
            saved.append(path)
        return saved


class XgBoostBaseline(BoostedAxisEnsemble):
    """Per-coordinate XGBoost baseline ensemble."""

    KEY   = BaselineLabels.xgboost_key
    LABEL = BaselineLabels.xgboost_label

    @staticmethod
    def search_space(trial: optuna.Trial) -> dict[str, float | int]:
        """Sample XGBoost hyperparameters from ``XgBoostSearchSpace``.

        Args:
            trial : Active Optuna trial supplying hyperparameter draws.

        Returns:
            Hyperparameter dictionary for ``xgboost.XGBRegressor``.
        """
        return {
            "learning_rate"    : trial.suggest_float("learning_rate", *XgBoostSearchSpace.learning_rate, log=True),
            "max_depth"        : trial.suggest_int("max_depth", *XgBoostSearchSpace.max_depth),
            "min_child_weight" : trial.suggest_float("min_child_weight", *XgBoostSearchSpace.min_child_weight, log=True),
            "subsample"        : trial.suggest_float("subsample", *XgBoostSearchSpace.subsample),
            "colsample_bytree" : trial.suggest_float("colsample_bytree", *XgBoostSearchSpace.colsample_bytree),
            "reg_alpha"        : trial.suggest_float("reg_alpha", *XgBoostSearchSpace.reg_alpha, log=True),
            "reg_lambda"       : trial.suggest_float("reg_lambda", *XgBoostSearchSpace.reg_lambda, log=True),
            "gamma"            : trial.suggest_float("gamma", *XgBoostSearchSpace.gamma, log=True),
        }

    def _fit_axis(self, features: np.ndarray, target: np.ndarray, validation_features: np.ndarray, validation_target: np.ndarray, params: Mapping[str, float | int], axis_index: int) -> xgboost.XGBRegressor:
        """Fit a single XGBoost regressor with early stopping on one axis.

        Args:
            features            : Contiguous training feature matrix.
            target              : Contiguous training targets for one coordinate.
            validation_features : Scored validation feature matrix for the coordinate.
            validation_target   : Scored validation targets for the coordinate.
            params              : XGBoost hyperparameter mapping.
            axis_index          : Coordinate axis index offsetting the random seed.

        Returns:
            Fitted ``xgboost.XGBRegressor`` instance.
        """
        model = xgboost.XGBRegressor(
            n_estimators          = self.booster.max_estimators,
            early_stopping_rounds = self.booster.early_stopping_rounds,
            tree_method           = _BoosterDefaults.xgboost_tree_method,
            device                = self.booster.device,
            eval_metric           = _BoosterDefaults.xgboost_eval_metric,
            importance_type       = _BoosterDefaults.importance_type,
            random_state          = self.seed + axis_index,
            n_jobs                = self.booster.thread_count,
            verbosity             = 0,
            **params,
        )
        model.fit(features, target, eval_set=[(validation_features, validation_target)], verbose=False)
        return model

    def _best_iteration(self, model: lightgbm.LGBMRegressor | xgboost.XGBRegressor) -> int:
        """Return the early-stopped best iteration of an XGBoost regressor."""
        return int(model.best_iteration)

    def save(self, directory: Path) -> list[Path]:
        """Write each coordinate XGBoost regressor model to ``directory``.

        Args:
            directory : Target checkpoint directory for serialized booster files.

        Returns:
            List of written model file paths in coordinate-axis order.
        """
        saved: list[Path] = []
        for axis, model in zip(CoordinateAxes.names, self.models):
            path = directory / IoNames.xgboost_model_file.format(axis=axis)
            model.save_model(str(path))
            saved.append(path)
        return saved


class BaselineFamilies:
    """Registry of supported gradient-boosted baseline model families."""

    @staticmethod
    def by_key() -> dict[str, type[BoostedAxisEnsemble]]:
        """Return a mapping from family key to baseline ensemble class."""
        return {family.KEY: family for family in (LightGbmBaseline, XgBoostBaseline)}
