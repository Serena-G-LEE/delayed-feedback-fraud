from __future__ import annotations

import numpy as np
import pytest

from delayed_feedback_fraud.evaluation.metrics import (
    evaluate_scores,
    expected_calibration_error,
    fpr_column,
    recall_at_fpr,
)


def test_perfect_classifier_gets_perfect_scores() -> None:
    y = np.array([0, 0, 0, 1, 1])
    scores = np.array([0.0, 0.0, 0.0, 1.0, 1.0])
    out = evaluate_scores(y, scores, fpr_targets=(0.01, 0.05), ece_bins=10)
    assert out["pr_auc"] == pytest.approx(1.0)
    assert out["roc_auc"] == pytest.approx(1.0)
    assert out["recall_at_fpr_1"] == pytest.approx(1.0)
    assert out["brier"] < 1e-3
    assert out["ece"] < 1e-3


def test_inverted_scores_rank_last() -> None:
    y = np.array([0, 0, 0, 1, 1])
    scores = 1.0 - np.array([0.01, 0.02, 0.03, 0.97, 0.98])
    out = evaluate_scores(y, scores)
    assert out["roc_auc"] == pytest.approx(0.0)
    assert out["pr_auc"] <= 1.0


def test_recall_at_fpr_respects_budget() -> None:
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, size=5000)
    scores = rng.random(5000) + 0.3 * y
    tight = recall_at_fpr(y, scores, 0.01)
    loose = recall_at_fpr(y, scores, 0.10)
    assert 0.0 <= tight <= loose <= 1.0


def test_single_class_window_returns_nan_for_ranking() -> None:
    y = np.zeros(10, dtype=int)
    scores = np.full(10, 0.2)
    out = evaluate_scores(y, scores, fpr_targets=(0.01,))
    assert np.isnan(out["pr_auc"])
    assert np.isnan(out["roc_auc"])
    assert np.isnan(out["recall_at_fpr_1"])
    assert out["brier"] == pytest.approx(0.04)


def test_ece_known_value() -> None:
    # 2 bins: one with confidence 0.2 and accuracy 0, one with 0.8 and accuracy 1
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.2, 0.2, 0.8, 0.8])
    assert expected_calibration_error(y, scores, bins=5) == pytest.approx(0.2)


def test_fpr_column_names() -> None:
    assert fpr_column(0.01) == "recall_at_fpr_1"
    assert fpr_column(0.05) == "recall_at_fpr_5"
    assert fpr_column(0.005) == "recall_at_fpr_0.5"


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="shape mismatch"):
        evaluate_scores(np.array([0, 1]), np.array([0.5]))


def test_invalid_fpr_target() -> None:
    with pytest.raises(ValueError):
        recall_at_fpr(np.array([0, 1]), np.array([0.2, 0.8]), 0.0)
