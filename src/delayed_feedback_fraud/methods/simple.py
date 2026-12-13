"""The reference treatments: the upper bound, the status quo, and the waiting window."""

from __future__ import annotations

import numpy as np

from .base import FitContext, LabelMethod, MethodError


class Oracle(LabelMethod):
    """Train on ground-truth labels — the delay-free upper bound, not deployable.

    This is the only method that receives ``true_labels``; the pipeline passes
    ``None`` to every other method, so the oracle gap cannot be closed by an
    accidental leak.
    """

    name = "oracle"
    uses_true_labels = True

    def training_data(self, ctx: FitContext):
        if ctx.true_labels is None:
            raise MethodError("oracle requires ground-truth labels; the pipeline must provide them")
        return ctx.X_train, np.asarray(ctx.true_labels, dtype="float64"), None, {"label_source": "truth"}


class Naive(LabelMethod):
    """The status quo: observed labels as they are, fake negatives included."""

    name = "naive"

    def training_data(self, ctx: FitContext):
        return ctx.X_train, ctx.y_obs, None, {"label_source": "observed"}


class WaitingWindow(LabelMethod):
    """Drop rows younger than the label-maturity window, train on the rest.

    Buys label completeness with recency. If the matured slice is too small to fit
    (no positives, or fewer than ``min_rows`` rows), it falls back to all rows and
    records ``fallback=True`` instead of silently returning a constant model.
    """

    name = "waiting_window"

    def __init__(self, params=None):
        super().__init__(params)
        self.maturity_days = float(self.params.get("maturity_days", 7.0))
        self.min_rows = int(self.params.get("min_rows", 100))

    def training_data(self, ctx: FitContext):
        mask = ctx.age_days >= self.maturity_days
        n_selected = int(mask.sum())
        n_pos = int(ctx.y_obs[mask].sum())
        fallback = False
        if n_selected < self.min_rows or n_pos == 0:
            mask = np.ones(ctx.X_train.shape[0], dtype=bool)
            fallback = True
        return (
            ctx.X_train[mask],
            ctx.y_obs[mask],
            None,
            {
                "label_source": "observed_matured",
                "maturity_days": self.maturity_days,
                "n_matured_rows": n_selected,
                "n_matured_positives": n_pos,
                "fallback": fallback,
            },
        )
