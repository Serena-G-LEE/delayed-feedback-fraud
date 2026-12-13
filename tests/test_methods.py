from __future__ import annotations

import numpy as np
import pytest

from delayed_feedback_fraud.config import DelaySpec, MethodSpec
from delayed_feedback_fraud.methods.base import FitContext, MethodError, build_method
from delayed_feedback_fraud.methods.corrections import fake_negative_posterior


@pytest.fixture
def delay_spec() -> DelaySpec:
    return DelaySpec.from_dict(
        {
            "components": [
                {"name": "instant", "prob": 0.5, "days": 0.0},
                {"name": "slow", "prob": 0.4, "days": {"uniform": [1, 4]}},
                {"name": "never", "prob": 0.1, "days": None},
            ],
            "seed": 5,
        }
    )


@pytest.fixture
def arrays():
    rng = np.random.default_rng(0)
    n_train, n_test, k = 800, 200, 4
    X_train = rng.normal(size=(n_train, k)).astype("float32")
    X_test = rng.normal(size=(n_test, k)).astype("float32")
    y = (X_train[:, 0] + 0.4 * rng.normal(size=n_train) > 1.0).astype("int64")
    ages = rng.uniform(0, 10, size=n_train)
    return X_train, X_test, y, ages


def make_ctx(arrays, delay_spec, *, model="lightgbm", true_labels=None, method_params=None, confirmed=None):
    X_train, X_test, y, ages = arrays
    return FitContext(
        X_train=X_train,
        y_obs=y,
        age_days=ages,
        X_test=X_test,
        cutoff="2019-01-20",
        model_name=model,
        model_params={"n_estimators": 10},
        n_jobs=1,
        seed=1,
        delay_spec=delay_spec,
        delay_cdf="oracle",
        confirmed_delays=np.array([0.0, 1.0, 2.0, 3.0]) if confirmed is None else confirmed,
        method_params=method_params or {},
        maturity_days=4.0,
        true_labels=true_labels,
    )


@pytest.mark.parametrize(
    "name,params",
    [
        ("oracle", {}),
        ("naive", {}),
        ("waiting_window", {"maturity_days": 2.0, "min_rows": 10}),
        ("importance_weighted", {"max_weight": 5.0}),
        ("fake_negative_reweighted", {"min_prior_rows": 10}),
        ("soft_label_em", {"n_iter": 1, "min_prior_rows": 10}),
    ],
)
def test_every_method_returns_valid_scores(name: str, params: dict, arrays, delay_spec) -> None:
    true_labels = arrays[2] if name == "oracle" else None
    ctx = make_ctx(arrays, delay_spec, true_labels=true_labels, method_params=params)
    method = build_method(MethodSpec(name=name, params=params))
    out = method.run(ctx)
    assert out.scores.shape == (arrays[1].shape[0],)
    assert np.isfinite(out.scores).all()
    assert 0.0 <= out.scores.min() and out.scores.max() <= 1.0
    assert out.meta["n_train_used"] > 0


def test_oracle_requires_true_labels(arrays, delay_spec) -> None:
    ctx = make_ctx(arrays, delay_spec, true_labels=None)
    with pytest.raises(MethodError, match="ground-truth"):
        build_method(MethodSpec(name="oracle")).run(ctx)


def test_non_oracle_methods_ignore_true_labels(arrays, delay_spec) -> None:
    """The pipeline passes true labels only to the oracle; results must not change."""
    for name, params in [
        ("naive", {}),
        ("waiting_window", {"maturity_days": 2.0, "min_rows": 10}),
        ("importance_weighted", {"max_weight": 5.0}),
        ("fake_negative_reweighted", {"min_prior_rows": 10}),
        ("soft_label_em", {"n_iter": 1, "min_prior_rows": 10}),
    ]:
        without = build_method(MethodSpec(name=name, params=params)).run(make_ctx(arrays, delay_spec))
        with_truth = build_method(MethodSpec(name=name, params=params)).run(
            make_ctx(arrays, delay_spec, true_labels=arrays[2])
        )
        np.testing.assert_allclose(without.scores, with_truth.scores)


def test_waiting_window_falls_back_when_nothing_is_matured(arrays, delay_spec) -> None:
    ctx = make_ctx(arrays, delay_spec, method_params={"maturity_days": 100.0, "min_rows": 10})
    out = build_method(MethodSpec(name="waiting_window", params={"maturity_days": 100.0, "min_rows": 10})).run(ctx)
    assert out.meta["fallback"] is True


def test_waiting_window_uses_only_matured_rows(arrays, delay_spec) -> None:
    params = {"maturity_days": 3.0, "min_rows": 10}
    ctx = make_ctx(arrays, delay_spec, method_params=params)
    out = build_method(MethodSpec(name="waiting_window", params=params)).run(ctx)
    expected = int((ctx.age_days >= 3.0).sum())
    assert out.meta["fallback"] is False
    assert out.meta["n_train_used"] == expected


def test_importance_weighting_caps_and_only_touches_positives(arrays, delay_spec) -> None:
    params = {"max_weight": 3.0}
    ctx = make_ctx(arrays, delay_spec, method_params=params)
    method = build_method(MethodSpec(name="importance_weighted", params=params))
    X, y, weight, meta = method.training_data(ctx)
    assert weight.min() >= 0.0
    assert weight[y == 0].max() == pytest.approx(1.0)
    assert weight.max() <= 3.0 + 1e-9
    assert meta["max_weight"] == 3.0


def test_importance_weighting_increases_for_recent_positives(arrays, delay_spec) -> None:
    params = {"max_weight": 100.0}
    ctx = make_ctx(arrays, delay_spec, method_params=params)
    X, y, weight, _ = ctx_as_method(ctx, params)
    positive = y == 1
    if positive.sum() < 4:
        pytest.skip("toy data has too few positives")
    recent = positive & (ctx.age_days < 0.5)
    older = positive & (ctx.age_days > 3.0)
    if recent.sum() and older.sum():
        assert weight[recent].mean() >= weight[older].mean()


def ctx_as_method(ctx, params):
    method = build_method(MethodSpec(name="importance_weighted", params=params))
    frame = method.training_data(ctx)
    return frame[0], frame[1], frame[2], frame[3]


def test_fake_negative_reweighting_downweights_young_negatives(arrays, delay_spec) -> None:
    params = {"min_prior_rows": 10}
    ctx = make_ctx(arrays, delay_spec, method_params=params)
    method = build_method(MethodSpec(name="fake_negative_reweighted", params=params))
    X, y, weight, meta = method.training_data(ctx)
    negative = y == 0
    young = negative & (ctx.age_days < 1.0)
    mature = negative & (ctx.age_days > 6.0)
    if young.sum() and mature.sum():
        assert weight[young].mean() < weight[mature].mean()
    assert meta["prior_positive_rate"] > 0


def test_soft_label_em_rejects_logreg(arrays, delay_spec) -> None:
    ctx = make_ctx(arrays, delay_spec, model="logreg")
    with pytest.raises(MethodError, match="logreg"):
        build_method(MethodSpec(name="soft_label_em", params={"n_iter": 1})).run(ctx)


def test_posterior_increases_with_immaturity() -> None:
    pi = np.array([0.05, 0.3, 0.9])
    q = fake_negative_posterior(0.01, pi)
    assert q[0] < q[1] < q[2]
    assert np.all((q >= 0) & (q <= 1))


def test_unknown_method() -> None:
    from delayed_feedback_fraud.config import ConfigError

    with pytest.raises(ConfigError, match="unknown method"):
        MethodSpec.from_dict({"name": "does_not_exist"})
