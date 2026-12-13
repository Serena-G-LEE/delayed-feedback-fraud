from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.config import SplitSpec
from delayed_feedback_fraud.data.split import (
    SplitError,
    age_days,
    make_cutoffs,
    subsample_train_indices,
    train_mask,
    window_mask,
)


def test_cutoffs_are_increasing_and_end_at_the_evaluation_horizon(paysim_frame: pd.DataFrame) -> None:
    split = SplitSpec(start_frac=0.4, end_frac=0.8, eval_end_frac=0.95, n_cutoffs=4, min_train_rows=10, min_test_rows=10)
    cutoffs = make_cutoffs(paysim_frame["event_time"], split)
    assert len(cutoffs) == 4
    times = [c.at for c in cutoffs]
    assert times == sorted(times)
    t_min, t_max = paysim_frame["event_time"].min(), paysim_frame["event_time"].max()
    assert cutoffs[-1].test_end == t_min + (t_max - t_min) * 0.95
    assert cutoffs[-1].test_end < t_max


def test_eval_end_frac_cannot_be_below_end_frac() -> None:
    from delayed_feedback_fraud.config import ConfigError

    with pytest.raises(ConfigError, match="eval_end_frac"):
        SplitSpec.from_dict({"start_frac": 0.5, "end_frac": 0.9, "eval_end_frac": 0.9, "n_cutoffs": 2})


def test_train_expands_and_test_windows_do_not_overlap(paysim_frame: pd.DataFrame) -> None:
    split = SplitSpec(start_frac=0.4, end_frac=0.8, n_cutoffs=4, min_train_rows=10, min_test_rows=10)
    cutoffs = make_cutoffs(paysim_frame["event_time"], split)
    train_sizes = [int(train_mask(paysim_frame["event_time"], c).sum()) for c in cutoffs]
    assert train_sizes == sorted(train_sizes)
    assert len(set(train_sizes)) == len(train_sizes)

    seen = np.zeros(len(paysim_frame), dtype=int)
    for cutoff in cutoffs:
        mask = window_mask(paysim_frame["event_time"], cutoff)
        seen += mask.astype(int)
        assert not (train_mask(paysim_frame["event_time"], cutoff) & mask).any()
    assert seen.max() == 1, "a row would be evaluated more than once"


def test_every_row_before_first_cutoff_is_training_but_not_tested(paysim_frame: pd.DataFrame) -> None:
    split = SplitSpec(start_frac=0.5, end_frac=0.9, n_cutoffs=2, min_train_rows=10, min_test_rows=10)
    first = make_cutoffs(paysim_frame["event_time"], split)[0]
    before = paysim_frame["event_time"] < first.at
    assert train_mask(paysim_frame["event_time"], first).sum() == before.sum()
    assert not window_mask(paysim_frame["event_time"], first)[before].any()


def test_split_requires_enough_rows(paysim_frame: pd.DataFrame) -> None:
    with pytest.raises(SplitError, match="min_train_rows"):
        make_cutoffs(paysim_frame["event_time"], SplitSpec(start_frac=0.01, end_frac=0.9, n_cutoffs=2,
                                                           min_train_rows=10_000, min_test_rows=1))


def test_zero_span_is_rejected() -> None:
    times = pd.Series(pd.to_datetime(["2020-01-01"] * 10))
    with pytest.raises(SplitError, match="zero span"):
        make_cutoffs(times, SplitSpec(start_frac=0.5, end_frac=0.8, n_cutoffs=2))


def test_subsample_keeps_all_positives_and_caps_negatives() -> None:
    n = 10_000
    rng = np.random.default_rng(0)
    labels = (rng.random(n) < 0.05).astype("int8")
    idx = np.arange(n)
    sampled = subsample_train_indices(idx, labels, max_negatives=1000, rng=np.random.default_rng(1))
    assert int((labels[sampled] == 1).sum()) == int(labels.sum())
    assert int((labels[sampled] == 0).sum()) <= 1000
    assert np.all(np.diff(sampled) > 0), "sampled indices must stay sorted"


def test_subsample_noop_when_under_cap() -> None:
    labels = np.array([1, 0, 0, 0], dtype="int8")
    idx = np.arange(4)
    np.testing.assert_array_equal(subsample_train_indices(idx, labels, 10, np.random.default_rng(0)), idx)
    np.testing.assert_array_equal(subsample_train_indices(idx, labels, None, np.random.default_rng(0)), idx)


def test_age_days_is_positive_for_past_rows(paysim_frame: pd.DataFrame) -> None:
    cutoff = paysim_frame["event_time"].iloc[-1]
    ages = age_days(paysim_frame["event_time"], cutoff)
    assert ages[-1] == pytest.approx(0.0)
    assert ages[0] > 0
    assert np.all(np.diff(ages) <= 1e-9)
