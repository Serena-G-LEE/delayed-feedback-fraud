"""Metrics used in the benchmark.

Ranking quality (PR-AUC, ROC-AUC) is the main signal because the operating
threshold is a business decision; recall at a fixed false-positive budget is the
operating point a fraud team actually argues about; Brier and ECE say whether the
scores can be read as probabilities, which matters because a delayed-label
correction can change calibration without changing the ranking.
"""

from __future__ import annotations

from typing import Iterable

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score, roc_curve


def recall_at_fpr(y_true: np.ndarray, scores: np.ndarray, target_fpr: float) -> float:
    """Maximum recall achievable while FPR <= ``target_fpr``."""
    y_true = np.asarray(y_true, dtype="int64")
    scores = np.asarray(scores, dtype="float64")
    if y_true.min() == y_true.max():
        return float("nan")
    if not 0.0 < target_fpr < 1.0:
        raise ValueError("target_fpr must be in (0, 1)")
    fpr, tpr, _ = roc_curve(y_true, scores)
    allowed = fpr <= target_fpr + 1e-12
    if not allowed.any():
        return 0.0
    return float(np.max(tpr[allowed]))


def expected_calibration_error(y_true: np.ndarray, scores: np.ndarray, bins: int = 15) -> float:
    """Equal-width ECE over ``bins`` bins of predicted probability."""
    y_true = np.asarray(y_true, dtype="float64")
    scores = np.asarray(scores, dtype="float64")
    if scores.size == 0:
        return float("nan")
    edges = np.linspace(0.0, 1.0, bins + 1)
    index = np.clip(np.digitize(scores, edges[1:-1], right=False), 0, bins - 1)
    total = scores.size
    ece = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        confidence = float(scores[mask].mean())
        accuracy = float(y_true[mask].mean())
        ece += (mask.sum() / total) * abs(accuracy - confidence)
    return float(ece)


def evaluate_scores(
    y_true: np.ndarray,
    scores: np.ndarray,
    *,
    fpr_targets: Iterable[float] = (0.01, 0.05),
    ece_bins: int = 15,
) -> dict[str, float]:
    """All metrics for one (dataset, cutoff, model, method) cell.

    Degenerate windows (a single class) return ``nan`` for the ranking metrics rather
    than a fabricated number.
    """
    y_true = np.asarray(y_true, dtype="int64")
    scores = np.asarray(scores, dtype="float64")
    if y_true.shape != scores.shape:
        raise ValueError(f"shape mismatch: y_true {y_true.shape} vs scores {scores.shape}")
    if scores.size == 0:
        raise ValueError("cannot evaluate an empty window")

    out: dict[str, float] = {}
    single_class = y_true.min() == y_true.max()
    out["pr_auc"] = float("nan") if single_class else float(average_precision_score(y_true, scores))
    out["roc_auc"] = float("nan") if single_class else float(roc_auc_score(y_true, scores))
    for target in fpr_targets:
        out[f"recall_at_fpr_{target * 100:g}"] = (
            float("nan") if single_class else recall_at_fpr(y_true, scores, target)
        )
    out["brier"] = float(brier_score_loss(y_true, scores))
    out["ece"] = expected_calibration_error(y_true, scores, ece_bins)
    out["mean_score"] = float(scores.mean())
    out["pos_rate"] = float(y_true.mean())
    return out


def fpr_column(target: float) -> str:
    return f"recall_at_fpr_{target * 100:g}"
