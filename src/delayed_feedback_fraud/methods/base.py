"""The interface every label treatment implements, and the factory that builds them.

A method receives a :class:`FitContext` — the training matrix, the *observed* labels,
the label ages, the test matrix, and the delay information the method is allowed to
use — fits one model, and returns scores for the test window plus a small metadata
dict. Methods other than ``oracle`` never receive ground-truth training labels; that
is enforced here, not by convention.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from ..config import DelaySpec, MethodSpec
from ..models.wrappers import build_model
from ..simulation.delay import SurvivalCurve


class MethodError(RuntimeError):
    """Raised when a method is misconfigured or cannot be run."""


@dataclass
class FitContext:
    """Everything a method may use, and nothing else."""

    X_train: np.ndarray
    y_obs: np.ndarray
    age_days: np.ndarray
    X_test: np.ndarray
    cutoff: str
    model_name: str
    model_params: dict[str, Any]
    n_jobs: int
    seed: int
    delay_spec: DelaySpec
    delay_cdf: str
    confirmed_delays: np.ndarray
    method_params: dict[str, Any] = field(default_factory=dict)
    maturity_days: float = 7.0
    true_labels: np.ndarray | None = None  # only populated for methods with uses_true_labels

    def __post_init__(self) -> None:
        n = self.X_train.shape[0]
        for name in ("y_obs", "age_days"):
            if getattr(self, name).shape[0] != n:
                raise MethodError(f"{name} has {getattr(self, name).shape[0]} rows but X_train has {n}")
        if self.X_train.shape[1] != self.X_test.shape[1]:
            raise MethodError("train and test matrices have different numbers of features")
        self._curve: SurvivalCurve | None = None

    @property
    def survival_curve(self) -> SurvivalCurve:
        if self._curve is None:
            self._curve = SurvivalCurve(self.delay_cdf, self.delay_spec, self.confirmed_delays)
        return self._curve

    def survival(self, ages: np.ndarray) -> np.ndarray:
        """``P(d > age)``: probability a positive of this age is still unconfirmed."""
        return self.survival_curve(ages)

    def maturity(self, ages: np.ndarray) -> np.ndarray:
        """``P(d <= age)``: probability a positive of this age is already confirmed."""
        return 1.0 - self.survival(ages)

    def prior_positive_rate(self, min_rows: int = 50) -> float:
        """Observed fraud rate among *matured* training rows.

        A deployed system can only estimate the base rate from rows whose labels are
        old enough to be trusted, so the estimate uses ``age >= maturity_days``.
        """
        matured = self.age_days >= self.maturity_days
        if int(matured.sum()) >= min_rows and float(self.y_obs[matured].mean()) > 0:
            return float(self.y_obs[matured].mean())
        rate = float(self.y_obs.mean()) if self.y_obs.size else 0.0
        if rate <= 0.0:
            rate = 1.0 / max(self.y_obs.size, 1)
        return rate


@dataclass
class MethodOutput:
    scores: np.ndarray
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.scores = np.asarray(self.scores, dtype="float64")
        if not np.isfinite(self.scores).all():
            raise MethodError("scores contain NaN or inf")
        if self.scores.min() < 0.0 or self.scores.max() > 1.0:
            self.scores = np.clip(self.scores, 0.0, 1.0)


class LabelMethod:
    """Base class: fit the model on (possibly reweighted) observed labels."""

    name = "base"
    uses_true_labels = False

    def __init__(self, params: dict[str, Any] | None = None):
        self.params = dict(params or {})

    # subclasses override -----------------------------------------------------
    def training_data(self, ctx: FitContext) -> tuple[np.ndarray, np.ndarray, np.ndarray | None, dict[str, Any]]:
        """Return ``(X, y, sample_weight, meta)``."""
        return ctx.X_train, ctx.y_obs, None, {}

    def run(self, ctx: FitContext) -> MethodOutput:
        X, y, weight, meta = self.training_data(ctx)
        if X.shape[0] == 0:
            raise MethodError(f"{self.name}: no training rows selected")
        model = build_model(ctx.model_name, ctx.model_params, seed=ctx.seed, n_jobs=ctx.n_jobs)
        model.fit(X, y, weight)
        scores = model.predict_proba(ctx.X_test)
        meta = {
            **meta,
            "n_train_used": int(X.shape[0]),
            "n_pos_used": int(np.sum(np.asarray(y) >= 0.5)),
        }
        return MethodOutput(scores=scores, meta=meta)


def build_method(spec: MethodSpec) -> LabelMethod:
    from .corrections import FakeNegativeReweighted, ImportanceWeighted, SoftLabelEM
    from .simple import Naive, Oracle, WaitingWindow

    classes: dict[str, type[LabelMethod]] = {
        "oracle": Oracle,
        "naive": Naive,
        "waiting_window": WaitingWindow,
        "importance_weighted": ImportanceWeighted,
        "fake_negative_reweighted": FakeNegativeReweighted,
        "soft_label_em": SoftLabelEM,
    }
    try:
        cls = classes[spec.name]
    except KeyError as exc:
        raise MethodError(f"unknown method '{spec.name}'") from exc
    return cls(spec.params)
