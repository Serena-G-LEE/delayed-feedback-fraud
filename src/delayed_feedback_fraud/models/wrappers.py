"""Model backends behind one small interface.

Three things matter here beyond "wrap LightGBM":

1. **Soft targets.** The EM correction fits on labels in ``[0, 1]``. The scikit-learn
   wrappers reject a continuous target as "Unknown label type", so both boosters are
   driven through their native training APIs, where ``objective="cross_entropy"``
   (LightGBM) and ``objective="reg:logistic"`` (XGBoost) accept fractional labels.
   Logistic regression cannot take them and refuses instead of rounding.
2. **`lightgbm>=4.0`.** Custom objectives go through ``params`` in 4.x and the
   ``fobj`` argument was removed; this module never passes it.
3. **Config in sklearn spelling.** The YAML uses ``n_estimators`` / ``subsample`` /
   ``colsample_bytree`` / ``reg_lambda``; the mapping to native parameter names lives
   here, in one place, and unknown names are passed through rather than dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

SUPPORTED_MODELS = ("lightgbm", "xgboost", "logreg")

_LIGHTGBM_ALIASES = {
    "n_estimators": None,  # -> num_boost_round
    "learning_rate": "learning_rate",
    "num_leaves": "num_leaves",
    "max_depth": "max_depth",
    "min_child_samples": "min_data_in_leaf",
    "min_child_weight": "min_sum_hessian_in_leaf",
    "subsample": "bagging_fraction",
    "colsample_bytree": "feature_fraction",
    "reg_lambda": "lambda_l2",
    "reg_alpha": "lambda_l1",
    "max_bin": "max_bin",
    "min_split_gain": "min_gain_to_split",
}

_XGBOOST_ALIASES = {
    "n_estimators": None,  # -> num_boost_round
    "learning_rate": "eta",
    "max_depth": "max_depth",
    "subsample": "subsample",
    "colsample_bytree": "colsample_bytree",
    "min_child_weight": "min_child_weight",
    "reg_lambda": "lambda",
    "reg_alpha": "alpha",
    "gamma": "gamma",
    "max_bin": "max_bin",
}

# `C` and `penalty` are the pre-1.10 spelling; `alpha` replaced `C` in scikit-learn 1.10
# (with alpha = 1/C) and `penalty` was dropped. The wrapper accepts the config spelling
# and translates to whatever the installed scikit-learn's constructor takes.
_LOGREG_ALLOWED = {
    "C", "alpha", "max_iter", "solver", "penalty", "tol", "fit_intercept", "class_weight",
    "l1_ratio", "intercept_scaling", "n_jobs", "verbose", "warm_start", "dual",
}


class ModelError(RuntimeError):
    """Raised for an unusable backend/parameter combination."""


def _is_soft(y: np.ndarray) -> bool:
    arr = np.asarray(y, dtype="float64")
    return bool(np.any((arr > 0.0) & (arr < 1.0)))


def _translate(params: dict[str, Any], aliases: dict[str, str | None]) -> tuple[dict[str, Any], int | None]:
    native: dict[str, Any] = {}
    rounds: int | None = None
    for key, value in params.items():
        if key in aliases:
            target = aliases[key]
            if target is None:
                rounds = int(value)
            else:
                native[target] = value
        else:
            native[key] = value
    return native, rounds


@dataclass
class LightGBMModel:
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    n_jobs: int = -1
    name: str = "lightgbm"

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "LightGBMModel":
        import lightgbm as lgb

        native, rounds = _translate(self.params, _LIGHTGBM_ALIASES)
        params: dict[str, Any] = {
            "objective": "cross_entropy" if _is_soft(y) else "binary",
            "learning_rate": 0.05,
            "num_leaves": 63,
            "min_data_in_leaf": 50,
            "feature_fraction": 0.8,
            "bagging_fraction": 0.8,
            "bagging_freq": 1,
            "lambda_l2": 1.0,
            "verbose": -1,
            "num_threads": self.n_jobs,
            "seed": self.seed,
            "deterministic": True,
            "force_col_wise": True,
        }
        params.update(native)
        if float(params.get("bagging_fraction", 1.0)) < 1.0:
            params.setdefault("bagging_freq", 1)
        dtrain = lgb.Dataset(np.ascontiguousarray(X), label=np.asarray(y, dtype="float64"), weight=sample_weight)
        self._booster = lgb.train(params, dtrain, num_boost_round=int(rounds or 300))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._booster.predict(np.ascontiguousarray(X)), dtype="float64").ravel()


@dataclass
class XGBoostModel:
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    n_jobs: int = -1
    name: str = "xgboost"

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "XGBoostModel":
        import xgboost as xgb

        native, rounds = _translate(self.params, _XGBOOST_ALIASES)
        params: dict[str, Any] = {
            "objective": "reg:logistic" if _is_soft(y) else "binary:logistic",
            "eta": 0.05,
            "max_depth": 6,
            "subsample": 0.8,
            "colsample_bytree": 0.8,
            "min_child_weight": 1.0,
            "lambda": 1.0,
            "tree_method": "hist",
            "nthread": self.n_jobs,
            "seed": self.seed,
            "verbosity": 0,
        }
        params.update(native)
        dtrain = xgb.DMatrix(np.ascontiguousarray(X), label=np.asarray(y, dtype="float64"), weight=sample_weight)
        self._booster = xgb.train(params, dtrain, num_boost_round=int(rounds or 300))
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        import xgboost as xgb

        return np.asarray(self._booster.predict(xgb.DMatrix(np.ascontiguousarray(X))), dtype="float64").ravel()


@dataclass
class LogRegModel:
    params: dict[str, Any] = field(default_factory=dict)
    seed: int = 0
    n_jobs: int = -1
    name: str = "logreg"

    def _estimator(self):
        import inspect

        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler

        unknown = sorted(set(self.params) - _LOGREG_ALLOWED)
        if unknown:
            raise ModelError(
                f"logreg does not accept parameter(s) {unknown}; allowed: {sorted(_LOGREG_ALLOWED)}. "
                "Model parameter blocks are per-backend (see configs/base.yaml)."
            )
        supported = set(inspect.signature(LogisticRegression.__init__).parameters)
        base: dict[str, Any] = {"max_iter": 1000, "solver": "lbfgs"}
        c_value = self.params.get("C")
        alpha_value = self.params.get("alpha")
        if "alpha" in supported:  # scikit-learn >= 1.10
            if c_value is not None and alpha_value is not None:
                raise ModelError("logreg: set either C or alpha, not both (alpha = 1/C)")
            base["alpha"] = (
                float(alpha_value) if alpha_value is not None
                else 1.0 / float(c_value if c_value is not None else 1.0)
            )
        else:
            if alpha_value is not None:
                raise ModelError(
                    "logreg: this scikit-learn uses C (alpha is only available from 1.10); "
                    "set C in configs/base.yaml instead"
                )
            base["C"] = float(c_value if c_value is not None else 1.0)
        for key, value in self.params.items():
            if key in ("C", "alpha"):
                continue
            if key not in supported:
                raise ModelError(f"logreg: parameter '{key}' is not accepted by scikit-learn {__import__('sklearn').__version__}")
            base[key] = value
        base.setdefault("random_state", self.seed)
        return Pipeline([("scale", StandardScaler()), ("clf", LogisticRegression(**base))])

    def fit(self, X: np.ndarray, y: np.ndarray, sample_weight: np.ndarray | None = None) -> "LogRegModel":
        if _is_soft(y):
            raise ModelError(
                "logreg cannot fit soft labels in [0, 1]; use lightgbm or xgboost for soft_label_em, "
                "or drop logreg from run.models"
            )
        self._model = self._estimator()
        kwargs = {"clf__sample_weight": sample_weight} if sample_weight is not None else {}
        self._model.fit(np.asarray(X, dtype="float64"), np.asarray(y).astype("int64"), **kwargs)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(self._model.predict_proba(np.asarray(X, dtype="float64")))[:, 1].astype("float64")


MODEL_CLASSES = {"lightgbm": LightGBMModel, "xgboost": XGBoostModel, "logreg": LogRegModel}


def build_model(name: str, params: dict[str, Any] | None = None, *, seed: int = 0, n_jobs: int = -1):
    if name not in MODEL_CLASSES:
        raise ModelError(f"unknown model '{name}'; known: {', '.join(SUPPORTED_MODELS)}")
    return MODEL_CLASSES[name](params=dict(params or {}), seed=seed, n_jobs=n_jobs)
