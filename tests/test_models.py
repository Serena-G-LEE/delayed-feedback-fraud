from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from delayed_feedback_fraud.models.wrappers import ModelError, build_model


@pytest.fixture
def toy_data():
    rng = np.random.default_rng(0)
    n = 600
    X = rng.normal(size=(n, 5)).astype("float32")
    y = (X[:, 0] + 0.5 * X[:, 1] + 0.3 * rng.normal(size=n) > 0.8).astype(int)
    return X, y


PARAMS = {"lightgbm": {"n_estimators": 20}, "xgboost": {"n_estimators": 20}, "logreg": {"max_iter": 200}}


@pytest.mark.parametrize("name", ["lightgbm", "xgboost", "logreg"])
def test_backends_fit_and_predict(name: str, toy_data) -> None:
    X, y = toy_data
    model = build_model(name, PARAMS[name], seed=1, n_jobs=1)
    model.fit(X, y)
    scores = model.predict_proba(X)
    assert scores.shape == (X.shape[0],)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0 and scores.max() <= 1
    # a learnable toy problem should beat chance
    from sklearn.metrics import roc_auc_score

    assert roc_auc_score(y, scores) > 0.7


@pytest.mark.parametrize("name", ["lightgbm", "xgboost"])
def test_tree_backends_accept_soft_targets(name: str, toy_data) -> None:
    X, y = toy_data
    soft = y.astype("float64") * 0.8 + 0.1  # values in [0.1, 0.9]
    model = build_model(name, {"n_estimators": 10}, seed=1, n_jobs=1)
    model.fit(X, soft)
    scores = model.predict_proba(X)
    assert np.isfinite(scores).all()
    assert scores.min() >= 0 and scores.max() <= 1


def test_logreg_refuses_soft_targets(toy_data) -> None:
    X, y = toy_data
    soft = y.astype("float64") * 0.8 + 0.1
    model = build_model("logreg", {"max_iter": 100}, seed=1, n_jobs=1)
    with pytest.raises(ModelError, match="soft labels"):
        model.fit(X, soft)


def test_sample_weights_are_accepted(toy_data) -> None:
    X, y = toy_data
    weight = np.where(y == 1, 5.0, 1.0)
    for name in ("lightgbm", "xgboost", "logreg"):
        model = build_model(name, PARAMS[name], seed=1, n_jobs=1)
        model.fit(X, y, weight)
        assert model.predict_proba(X).shape == (len(y),)


def test_logreg_parameter_translation_has_no_future_warning(toy_data) -> None:
    """C (config spelling) must be translated to alpha on scikit-learn >= 1.10 silently."""
    import inspect
    import warnings

    from sklearn.linear_model import LogisticRegression

    X, y = toy_data
    model = build_model("logreg", {"C": 2.0}, seed=1, n_jobs=1)
    with warnings.catch_warnings():
        warnings.simplefilter("error", FutureWarning)
        model.fit(X, y)
    estimator = model._model.named_steps["clf"]
    if "alpha" in set(inspect.signature(LogisticRegression.__init__).parameters):
        assert estimator.alpha == pytest.approx(0.5)
    else:
        assert estimator.C == pytest.approx(2.0)


def test_unknown_model() -> None:
    with pytest.raises(ModelError, match="unknown model"):
        build_model("catboost")


def test_no_removed_lightgbm_arguments_in_source() -> None:
    """lightgbm>=4.0 removed the ``fobj`` argument; this project must never pass it."""
    source = Path("src/delayed_feedback_fraud/models/wrappers.py").read_text(encoding="utf-8")
    assert "fobj=" not in source and "fobj =" not in source
    assert "objective" in source
