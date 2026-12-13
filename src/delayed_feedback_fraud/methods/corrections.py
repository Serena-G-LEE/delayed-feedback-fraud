"""Corrections for delayed labels.

All three start from the same observation: with a delay survival curve
``pi(a) = P(d > a)``, a positive of age ``a`` is observed with probability
``s(a) = 1 - pi(a)``, and an observed negative of age ``a`` is a hidden positive
with posterior

    q(a, p) = p * pi(a) / (1 - p * s(a)),      p = P(y = 1 | x).

* ``importance_weighted``  — inverse-probability-of-observation weights on the
  observed positives (each recent positive stands in for the positives of that age
  that have not confirmed yet).
* ``fake_negative_reweighted`` — model-free down-weighting of observed negatives by
  ``1 - q``, using a prior ``p`` estimated from *matured* rows only.
* ``soft_label_em`` — the same posterior, but with ``p`` taken from the model and
  iterated (EM / Chapelle-style delayed-feedback correction).
"""

from __future__ import annotations

import numpy as np

from ..models.wrappers import build_model
from .base import FitContext, LabelMethod, MethodError, MethodOutput

_EPS = 1e-6


def _delay_cdf_kind(params: dict) -> str:
    kind = str(params.get("delay_cdf", "empirical"))
    if kind not in ("empirical", "oracle"):
        raise MethodError(f"delay_cdf must be 'empirical' or 'oracle', got {kind!r}")
    return kind


def fake_negative_posterior(p: np.ndarray | float, survival_pi: np.ndarray) -> np.ndarray:
    """``q = P(y = 1 | observed negative, age)`` given ``p = P(y = 1)`` and ``pi(a)``.

    ``p`` is either a vector of model scores or a scalar prior.
    """
    pi = np.clip(np.asarray(survival_pi, dtype="float64"), 0.0, 1.0)
    p_arr = np.clip(np.asarray(p, dtype="float64"), _EPS, 1.0 - _EPS)
    denom = np.clip(1.0 - p_arr * (1.0 - pi), _EPS, None)
    return np.clip(p_arr * pi / denom, 0.0, 1.0)


class ImportanceWeighted(LabelMethod):
    """Inverse-probability weighting of observed positives."""

    name = "importance_weighted"

    def __init__(self, params=None):
        super().__init__(params)
        self.delay_cdf = _delay_cdf_kind(self.params)
        self.max_weight = float(self.params.get("max_weight", 20.0))
        if self.max_weight < 1.0:
            raise MethodError("importance_weighted.max_weight must be >= 1.0")

    def training_data(self, ctx: FitContext):
        n = ctx.X_train.shape[0]
        weight = np.ones(n, dtype="float64")
        positive = ctx.y_obs == 1
        mean_w = 1.0
        if positive.any():
            ages = ctx.age_days[positive]
            observed_prob = np.clip(ctx.maturity(ages), 1.0 / self.max_weight, 1.0)
            w_pos = np.clip(1.0 / observed_prob, 1.0, self.max_weight)
            weight[positive] = w_pos
            mean_w = float(np.mean(w_pos))
        return (
            ctx.X_train,
            ctx.y_obs,
            weight,
            {
                "label_source": "observed",
                "delay_cdf": self.delay_cdf,
                "max_weight": self.max_weight,
                "mean_positive_weight": mean_w,
                "n_positive": int(positive.sum()),
            },
        )


class FakeNegativeReweighted(LabelMethod):
    """Down-weight observed negatives by the probability they are hidden positives."""

    name = "fake_negative_reweighted"

    def __init__(self, params=None):
        super().__init__(params)
        self.delay_cdf = _delay_cdf_kind(self.params)
        self.min_prior_rows = int(self.params.get("min_prior_rows", 50))

    def training_data(self, ctx: FitContext):
        prior = ctx.prior_positive_rate(min_rows=self.min_prior_rows)
        negative = ctx.y_obs == 0
        weight = np.ones(ctx.X_train.shape[0], dtype="float64")
        mean_q = 0.0
        if negative.any():
            pi = ctx.survival(ctx.age_days[negative])
            q = fake_negative_posterior(prior, pi)
            weight[negative] = 1.0 - q
            mean_q = float(np.mean(q))
        return (
            ctx.X_train,
            ctx.y_obs,
            weight,
            {
                "label_source": "observed",
                "delay_cdf": self.delay_cdf,
                "prior_positive_rate": prior,
                "mean_fake_negative_prob": mean_q,
                "min_negative_weight": float(weight[negative].min()) if negative.any() else 1.0,
            },
        )


class SoftLabelEM(LabelMethod):
    """EM on soft labels: E-step estimates hidden positives, M-step refits."""

    name = "soft_label_em"

    def __init__(self, params=None):
        super().__init__(params)
        self.delay_cdf = _delay_cdf_kind(self.params)
        self.n_iter = int(self.params.get("n_iter", 2))
        self.min_prior_rows = int(self.params.get("min_prior_rows", 50))
        if self.n_iter < 0:
            raise MethodError("soft_label_em.n_iter must be >= 0")

    def run(self, ctx: FitContext) -> MethodOutput:
        if ctx.model_name == "logreg":
            raise MethodError(
                "soft_label_em needs fractional targets; use lightgbm or xgboost "
                "(logreg raises on soft labels instead of rounding them)"
            )
        prior = ctx.prior_positive_rate(min_rows=self.min_prior_rows)
        model = build_model(ctx.model_name, ctx.model_params, seed=ctx.seed, n_jobs=ctx.n_jobs)
        model.fit(ctx.X_train, ctx.y_obs)
        mean_q = 0.0
        for _ in range(self.n_iter):
            scores = model.predict_proba(ctx.X_train)
            target = self._expectation(scores, ctx)
            mean_q = float(np.mean(target[ctx.y_obs == 0])) if np.any(ctx.y_obs == 0) else 0.0
            model = build_model(ctx.model_name, ctx.model_params, seed=ctx.seed, n_jobs=ctx.n_jobs)
            model.fit(ctx.X_train, target)
        scores = model.predict_proba(ctx.X_test)
        return MethodOutput(
            scores=scores,
            meta={
                "label_source": "observed_soft",
                "delay_cdf": self.delay_cdf,
                "n_iter": self.n_iter,
                "prior_positive_rate": prior,
                "mean_fake_negative_prob": mean_q,
                "n_train_used": int(ctx.X_train.shape[0]),
                "n_pos_used": int(ctx.y_obs.sum()),
            },
        )

    @staticmethod
    def _expectation(scores: np.ndarray, ctx: FitContext) -> np.ndarray:
        target = np.where(ctx.y_obs == 1, 1.0, 0.0).astype("float64")
        negative = ctx.y_obs == 0
        if not np.any(negative):
            return target
        pi = ctx.survival(ctx.age_days[negative])
        target[negative] = fake_negative_posterior(scores[negative], pi)
        return target
