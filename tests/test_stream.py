from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.config import DelaySpec
from delayed_feedback_fraud.simulation.stream import (
    assign_delays,
    confirmed_delays,
    observation_stats,
    observed_labels,
)


@pytest.fixture
def spec() -> DelaySpec:
    return DelaySpec.from_dict(
        {"components": [{"name": "instant", "prob": 0.5, "days": 0.0},
                        {"name": "slow", "prob": 0.3, "days": 5.0},
                        {"name": "never", "prob": 0.2, "days": None}], "seed": 1}
    )


@pytest.fixture
def tiny_frame() -> pd.DataFrame:
    labels = np.array([1, 1, 1, 0, 0, 1, 0, 0], dtype="int8")
    times = pd.to_datetime(
        ["2020-01-01 00:00", "2020-01-01 01:00", "2020-01-02 00:00", "2020-01-02 01:00",
         "2020-01-03 00:00", "2020-01-03 01:00", "2020-01-04 00:00", "2020-01-04 01:00"]
    )
    return pd.DataFrame({"event_time": times, "label": labels})


def test_assign_delays_only_positive_rows(spec: DelaySpec, tiny_frame: pd.DataFrame) -> None:
    assignment = assign_delays(tiny_frame["event_time"], tiny_frame["label"], spec, seed=4)
    negatives = tiny_frame["label"].to_numpy() == 0
    np.testing.assert_allclose(assignment.delay_days[negatives], 0.0)
    assert np.all(np.isfinite(assignment.confirm_time[negatives]))
    positives = ~negatives
    assert np.all((assignment.delay_days[positives] >= 0) | np.isnan(assignment.delay_days[positives]))


def test_observed_labels_respects_delay(spec: DelaySpec) -> None:
    frame = pd.DataFrame(
        {
            "event_time": pd.to_datetime(["2020-01-01", "2020-01-01", "2020-01-01", "2020-01-01"]),
            "label": np.array([1, 1, 1, 0], dtype="int8"),
        }
    )
    assignment = assign_delays(frame["event_time"], frame["label"], spec, seed=0)
    # force a known pattern: 0 days (observed), 5 days (not yet), never (never)
    assignment.delay_days[:] = [0.0, 5.0, np.nan, 0.0]
    assignment.confirm_time[:] = np.array(
        ["2020-01-01", "2020-01-06", "NaT", "2020-01-01"], dtype="datetime64[ns]"
    )
    at_3d = observed_labels(frame["label"], assignment, pd.Timestamp("2020-01-04"))
    assert at_3d.tolist() == [1, 0, 0, 0]
    at_10d = observed_labels(frame["label"], assignment, pd.Timestamp("2020-01-11"))
    assert at_10d.tolist() == [1, 1, 0, 0]  # the never-confirmed positive stays hidden


def test_observed_labels_include_confirmation_exactly_at_cutoff(spec: DelaySpec) -> None:
    frame = pd.DataFrame({"event_time": pd.to_datetime(["2020-01-01"]), "label": np.array([1], dtype="int8")})
    assignment = assign_delays(frame["event_time"], frame["label"], spec, seed=None)
    assignment.delay_days[:] = [2.0]
    assignment.confirm_time[:] = np.array(["2020-01-03"], dtype="datetime64[ns]")
    assert observed_labels(frame["label"], assignment, pd.Timestamp("2020-01-03")).tolist() == [1]


def test_observation_stats_counts_fake_negatives(spec: DelaySpec, tiny_frame: pd.DataFrame) -> None:
    assignment = assign_delays(tiny_frame["event_time"], tiny_frame["label"], spec, seed=2)
    cutoff = pd.Timestamp("2020-01-02")
    ages = (cutoff - tiny_frame["event_time"]).dt.total_seconds().to_numpy() / 86400.0
    train_mask = tiny_frame["event_time"].to_numpy() < np.datetime64(cutoff)
    observed = observed_labels(tiny_frame["label"], assignment, cutoff)
    stats = observation_stats(
        tiny_frame["label"].to_numpy()[train_mask],
        observed[train_mask],
        ages[train_mask],
        cutoff,
        maturity_days=5.0,
    )
    assert stats.n_train == 2
    assert stats.n_true_pos == 2
    assert stats.n_observed_pos + stats.n_fake_negative == stats.n_true_pos
    assert 0.0 <= stats.fake_negative_rate <= 1.0
    assert stats.to_dict()["cutoff"].startswith("2020-01-02")


def test_confirmed_delays_uses_only_confirmed_training_positives(spec: DelaySpec, tiny_frame: pd.DataFrame) -> None:
    assignment = assign_delays(tiny_frame["event_time"], tiny_frame["label"], spec, seed=3)
    cutoff = pd.Timestamp("2020-01-10")
    train_mask = tiny_frame["event_time"].to_numpy() < np.datetime64(cutoff)
    delays = confirmed_delays(tiny_frame["label"].to_numpy(), assignment, train_mask, cutoff)
    confirmed_mask = train_mask & (tiny_frame["label"].to_numpy() == 1) & (assignment.confirm_time <= np.datetime64(cutoff))
    assert delays.size == int(confirmed_mask.sum())
    assert np.all(np.isfinite(delays))
