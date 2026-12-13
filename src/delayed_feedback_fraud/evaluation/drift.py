"""Drift diagnostics: Population Stability Index per feature.

PSI is a coarse, widely used "has this column moved" number: below 0.1 is usually
read as stable, above 0.25 as a real shift. It is reported next to the fraud-rate
change so a method's loss can be attributed to drift rather than guessed at.
"""

from __future__ import annotations

import numpy as np

DEFAULT_BINS = 10
_EPS = 1e-6


def population_stability_index(
    expected: np.ndarray,
    actual: np.ndarray,
    bins: int = DEFAULT_BINS,
) -> float:
    """PSI between a reference sample (training window) and a new sample."""
    expected = np.asarray(expected, dtype="float64")
    actual = np.asarray(actual, dtype="float64")
    expected = expected[np.isfinite(expected)]
    actual = actual[np.isfinite(actual)]
    if expected.size == 0 or actual.size == 0:
        return float("nan")

    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    if edges.size < 3:  # constant or near-constant column
        return 0.0
    edges[0], edges[-1] = -np.inf, np.inf
    exp_share = np.histogram(expected, bins=edges)[0] / expected.size
    act_share = np.histogram(actual, bins=edges)[0] / actual.size
    exp_share = np.clip(exp_share, _EPS, None)
    act_share = np.clip(act_share, _EPS, None)
    return float(np.sum((act_share - exp_share) * np.log(act_share / exp_share)))


def feature_drift(
    X_train: np.ndarray,
    X_test: np.ndarray,
    feature_names: list[str] | tuple[str, ...],
    bins: int = DEFAULT_BINS,
) -> dict[str, float]:
    """PSI for every feature, in the feature order of the model matrix."""
    if X_train.shape[1] != len(feature_names):
        raise ValueError("feature_names does not match the matrix width")
    return {
        name: population_stability_index(X_train[:, i], X_test[:, i], bins=bins)
        for i, name in enumerate(feature_names)
    }


def summarize_drift(psi_by_feature: dict[str, float]) -> dict[str, float | str]:
    values = {k: v for k, v in psi_by_feature.items() if np.isfinite(v)}
    if not values:
        return {"psi_mean": float("nan"), "psi_max": float("nan"), "psi_top_feature": "", "psi_n_above_0_2": 0}
    top = max(values, key=values.get)
    return {
        "psi_mean": float(np.mean(list(values.values()))),
        "psi_max": float(values[top]),
        "psi_top_feature": top,
        "psi_n_above_0_2": int(sum(v > 0.2 for v in values.values())),
    }
