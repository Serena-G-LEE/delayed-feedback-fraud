"""Real-data tests: run only when a verified copy of a dataset is present.

These are the tests that would have caught a renamed column, a changed mirror or a
silently different row count. They are skipped (not failed) when the data has not
been downloaded, so `pytest` stays green on a fresh clone; CI-style verification
runs them after `python scripts/download_data.py`.

Data directory: ``DFF_DATA_DIR`` environment variable, else ``data/raw``.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.config import DelaySpec
from delayed_feedback_fraud.data.download import verify_dataset
from delayed_feedback_fraud.data.loaders import build_features, load_dataset
from delayed_feedback_fraud.data.registry import get_spec
from delayed_feedback_fraud.simulation.stream import assign_delays, observed_labels

DATA_DIR = Path(os.environ.get("DFF_DATA_DIR", "data/raw"))


def _require(name: str) -> None:
    spec = get_spec(name)
    path = spec.path_in(DATA_DIR)
    if not path.exists():
        pytest.skip(f"{name} not downloaded ({path}); run scripts/download_data.py")
    ok, message = verify_dataset(path, spec)
    if not ok:  # a corrupted or replaced file is a failure, not a skip
        pytest.fail(f"{name}: {message}")


@pytest.mark.real_data
def test_paysim_row_and_label_counts() -> None:
    _require("paysim")
    frame, report = load_dataset("paysim", DATA_DIR)
    assert report.rows == 6_362_620
    assert report.positives == 8_213
    assert report.fraud_rate == pytest.approx(8_213 / 6_362_620)
    assert report.span_days == pytest.approx(30.92, abs=0.05)
    assert "isFlaggedFraud" not in frame.columns
    assert "nameOrig" not in frame.columns
    assert frame["label"].dtype == np.int8
    assert frame["event_time"].is_monotonic_increasing
    # fraud only in CASH_OUT / TRANSFER is a property of the simulator
    fraud_types = set(frame.loc[frame["label"] == 1, "type"].astype(str).unique())
    assert fraud_types <= {"CASH_OUT", "TRANSFER"}


@pytest.mark.real_data
def test_paysim_termination_artifact_is_outside_the_evaluation_grid() -> None:
    _require("paysim")
    frame, _ = load_dataset("paysim", DATA_DIR)
    last_day = frame[frame["event_time"] >= frame["event_time"].max() - pd.Timedelta(hours=23)]
    assert last_day["label"].mean() > 0.9  # the artefact the design documents
    with pytest.raises(Exception):  # noqa: B017 - any SplitError is fine here
        from delayed_feedback_fraud.data.split import make_cutoffs
        from delayed_feedback_fraud.config import SplitSpec

        make_cutoffs(frame["event_time"], SplitSpec(start_frac=0.5, end_frac=1.0, n_cutoffs=2))


@pytest.mark.real_data
def test_paysim_features_are_finite() -> None:
    _require("paysim")
    frame, _ = load_dataset("paysim", DATA_DIR)
    features = build_features(frame, "paysim")
    assert features.shape == (len(frame), 14)
    assert np.isfinite(features.to_numpy()).sum() == features.size


@pytest.mark.real_data
def test_ulb_row_and_label_counts() -> None:
    _require("ulb_creditcard")
    frame, report = load_dataset("ulb_creditcard", DATA_DIR)
    assert report.rows == 283_726
    assert report.positives == 473
    assert report.span_days == pytest.approx(2.0, abs=0.01)
    features = build_features(frame, "ulb_creditcard")
    assert features.shape == (283_726, 31)


@pytest.mark.real_data
def test_delay_assignment_is_deterministic_on_real_data() -> None:
    _require("ulb_creditcard")
    frame, _ = load_dataset("ulb_creditcard", DATA_DIR, max_rows=20_000)
    spec = DelaySpec.from_dict(
        {"components": [{"name": "instant", "prob": 0.5, "days": 0.0},
                        {"name": "slow", "prob": 0.4, "days": 1.0},
                        {"name": "never", "prob": 0.1, "days": None}], "seed": 1}
    )
    a = assign_delays(frame["event_time"], frame["label"], spec, seed=99)
    b = assign_delays(frame["event_time"], frame["label"], spec, seed=99)
    np.testing.assert_array_equal(np.isnan(a.delay_days), np.isnan(b.delay_days))
    obs_a = observed_labels(frame["label"], a, frame["event_time"].iloc[-1])
    obs_b = observed_labels(frame["label"], b, frame["event_time"].iloc[-1])
    np.testing.assert_array_equal(obs_a, obs_b)
    assert int(obs_a.sum()) <= int(frame["label"].sum())
