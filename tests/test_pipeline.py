from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.config import ConfigError, ExperimentConfig
from delayed_feedback_fraud.evaluation.report import DRIFT_COLUMNS, LABEL_COLUMNS, SUMMARY_COLUMNS
from delayed_feedback_fraud.pipeline import run_experiment
from tests.conftest import standard_paysim_frame, standard_ulb_frame


def make_config(tmp_path, **overrides) -> ExperimentConfig:
    raw = {
        "dataset": {"name": "paysim"},
        "seed": 3,
        "data_dir": str(tmp_path / "data"),
        "output_dir": str(tmp_path / "results"),
        "delay": {
            "components": [
                {"name": "instant", "prob": 0.5, "days": 0.0},
                {"name": "slow", "prob": 0.4, "days": {"uniform": [1, 3]}},
                {"name": "never", "prob": 0.1, "days": None},
            ],
            "seed": 17,
        },
        "split": {"start_frac": 0.45, "end_frac": 0.85, "n_cutoffs": 2, "min_train_rows": 100, "min_test_rows": 50},
        "evaluation": {"fpr_targets": [0.01, 0.05], "ece_bins": 10},
        "models": {"lightgbm": {"n_estimators": 15, "num_leaves": 7}, "xgboost": {"n_estimators": 15, "max_depth": 3},
                   "logreg": {"max_iter": 200}},
        "methods": [
            "oracle",
            "naive",
            {"name": "waiting_window", "maturity_days": 3.0, "min_rows": 20},
            {"name": "importance_weighted", "max_weight": 10.0},
            {"name": "fake_negative_reweighted", "min_prior_rows": 20},
            {"name": "soft_label_em", "n_iter": 1, "min_prior_rows": 20},
        ],
        "run": {"models": ["lightgbm"], "negatives_per_cutoff": 3000, "n_jobs": 1},
    }
    raw.update(overrides)
    return ExperimentConfig.from_dict(raw)


def test_pipeline_writes_every_file_and_column(tmp_path) -> None:
    frame = standard_paysim_frame(n=5000, fraud_rate=0.03, seed=4)
    cfg = make_config(tmp_path)
    out = run_experiment(cfg, frame=frame)

    for key in ("summary_metrics", "aggregate", "label_observation", "drift", "metadata"):
        assert out.files[key].exists(), key

    summary = pd.read_csv(out.files["summary_metrics"])
    assert list(summary.columns) == list(SUMMARY_COLUMNS)
    assert len(summary) == 2 * 1 * 6  # cutoffs x models x methods
    assert set(summary["method"]) == {"oracle", "naive", "waiting_window", "importance_weighted",
                                      "fake_negative_reweighted", "soft_label_em"}
    assert summary["pr_auc"].notna().all(), summary[["method", "pr_auc"]]
    assert summary["recall_at_fpr_1"].between(0, 1).all()
    assert summary["n_test"].gt(0).all()

    labels = pd.read_csv(out.files["label_observation"])
    assert list(labels.columns) == list(LABEL_COLUMNS)
    assert len(labels) == 2
    assert labels["n_fake_negative"].sum() >= 0
    assert labels["fake_negative_rate"].between(0, 1).all()

    drift = pd.read_csv(out.files["drift"])
    assert list(drift.columns) == list(DRIFT_COLUMNS)
    assert len(drift) == 2
    assert drift["psi_max"].notna().all()

    metadata = json.loads(out.files["metadata"].read_text(encoding="utf-8"))
    assert metadata["dataset"]["name"] == "paysim"
    assert metadata["cells"] == len(summary)
    assert metadata["packages"]["pandas"]
    assert metadata["config"]["run"]["negatives_per_cutoff"] == 3000
    assert len(metadata["cutoffs"]) == 2


def test_oracle_beats_or_matches_naive_on_average(tmp_path) -> None:
    frame = standard_paysim_frame(n=6000, fraud_rate=0.04, seed=5)
    cfg = make_config(tmp_path)
    out = run_experiment(cfg, frame=frame)
    agg = out.aggregate.set_index("method")
    # Not guaranteed in every single window, but on this fixture the delay-free
    # labels must not rank worse on average than the fake-negative labels.
    assert agg.loc["oracle", "pr_auc_mean"] >= agg.loc["naive", "pr_auc_mean"] - 0.02


def test_fake_negatives_exist_in_the_simulation(tmp_path) -> None:
    frame = standard_paysim_frame(n=6000, fraud_rate=0.03, seed=6)
    cfg = make_config(tmp_path)
    out = run_experiment(cfg, frame=frame)
    labels = out.label_observation
    assert labels["n_fake_negative"].sum() > 0, "the delay simulation produced no fake negatives"
    assert (labels["observed_pos_rate"] < labels["true_pos_rate"]).all()


def test_ulb_fixture_runs_end_to_end(tmp_path) -> None:
    frame = standard_ulb_frame(n=5000, fraud_rate=0.02, seed=7)
    cfg = make_config(
        tmp_path,
        dataset={"name": "ulb_creditcard"},
        split={"start_frac": 0.4, "end_frac": 0.85, "n_cutoffs": 2, "min_train_rows": 100, "min_test_rows": 50},
        methods=["oracle", "naive", {"name": "importance_weighted", "max_weight": 10.0}],
    )
    out = run_experiment(cfg, frame=frame)
    summary = out.summary
    assert set(summary["dataset"]) == {"ulb_creditcard"}
    assert len(summary) == 2 * 1 * 3
    assert summary["pr_auc"].notna().all()


def test_soft_label_em_with_logreg_is_rejected_before_running(tmp_path) -> None:
    frame = standard_paysim_frame(n=3000)
    cfg = make_config(
        tmp_path,
        methods=[{"name": "soft_label_em", "n_iter": 1}],
        **{"run": {"models": ["logreg"], "negatives_per_cutoff": 1000, "n_jobs": 1}},
    )
    with pytest.raises(ConfigError, match="logreg"):
        run_experiment(cfg, frame=frame)


def test_runs_are_deterministic(tmp_path) -> None:
    frame = standard_paysim_frame(n=4000, seed=8)
    cfg = make_config(tmp_path, methods=["naive"])
    first = run_experiment(cfg, frame=frame).summary["pr_auc"].to_numpy()
    second = run_experiment(cfg, frame=frame).summary["pr_auc"].to_numpy()
    np.testing.assert_allclose(first, second, rtol=0, atol=0)


def test_pipeline_reports_progress(tmp_path) -> None:
    messages: list[str] = []
    frame = standard_paysim_frame(n=3000, seed=9)
    cfg = make_config(tmp_path, methods=["oracle", "naive"])
    run_experiment(cfg, frame=frame, progress=messages.append)
    joined = "\n".join(messages)
    assert "cutoff" in joined
    assert "results written" in joined
