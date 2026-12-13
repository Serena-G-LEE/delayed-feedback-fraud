"""Turning ground-truth labels into the labels a system would actually see.

At a cutoff ``tau`` a positive transaction whose confirmation time is still in the
future is recorded as ``0``. That is the whole simulation: no missing values, no
special sentinel — a fake negative looks exactly like a legitimate transaction,
which is why the problem is hard and why the oracle comparison matters.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import DelaySpec
from .delay import DelaySummary, sample_delays, summarize

_SECONDS_PER_DAY = 86_400.0
_NS_PER_DAY = 86_400 * 1_000_000_000
_NAT_INT64 = np.datetime64("NaT", "ns").astype("int64")


@dataclass(frozen=True)
class DelayAssignment:
    """Per-row simulated confirmation delay, aligned with the frame's index."""

    delay_days: np.ndarray  # float64, NaN = never confirmed
    confirm_time: np.ndarray  # datetime64[ns], NaT = never confirmed

    def summary(self) -> DelaySummary:
        return summarize(self.delay_days)


def assign_delays(
    event_time: np.ndarray | pd.Series,
    label: np.ndarray | pd.Series,
    spec: DelaySpec,
    *,
    seed: int,
) -> DelayAssignment:
    """Sample a delay for every positive row; negatives confirm at event time.

    Works on numpy arrays and keeps the temporaries small: only positives get a
    sampled delay, and the confirmation times are built with one int64 buffer. A
    vectorised ``np.where`` over 6.4 M rows needs four 48 MB temporaries, which is
    enough to fail on a small machine right after the feature matrix is loaded.
    """
    label_arr = np.asarray(label)
    if label_arr.size == 0:
        raise ValueError("cannot assign delays to an empty frame")
    n = label_arr.size

    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(label_arr == 1)
    pos_delays = sample_delays(spec, pos_idx.size, rng=rng)

    # negatives are observed immediately (0 days); NaN among positives = never confirmed
    delays = np.zeros(n, dtype="float32")
    delays[pos_idx] = pos_delays.astype("float32")

    event_ns = np.asarray(event_time, dtype="datetime64[ns]")
    confirm_ns = event_ns.astype("int64").copy()
    finite = np.isfinite(pos_delays)
    confirmed_idx = pos_idx[finite]
    offset_ns = (pos_delays[finite] * _NS_PER_DAY).astype("int64")
    confirm_ns[confirmed_idx] = confirm_ns[confirmed_idx] + offset_ns
    confirm_ns[pos_idx[~finite]] = _NAT_INT64
    return DelayAssignment(delay_days=delays, confirm_time=confirm_ns.view("datetime64[ns]"))
def observed_labels(
    label: np.ndarray | pd.Series,
    assignment: DelayAssignment,
    cutoff: pd.Timestamp,
) -> np.ndarray:
    """Labels visible at ``cutoff``: 1 only for positives already confirmed."""
    label_arr = np.asarray(label, dtype="int64")
    at = np.datetime64(pd.Timestamp(cutoff), "ns")
    confirmed = assignment.confirm_time <= at  # NaT compares False
    observed = ((label_arr == 1) & confirmed).astype("int8")
    return observed


@dataclass(frozen=True)
class ObservationStats:
    cutoff: str
    n_train: int
    n_true_pos: int
    n_observed_pos: int
    n_fake_negative: int
    true_pos_rate: float
    observed_pos_rate: float
    fake_negative_rate: float
    mean_age_days: float
    median_age_days: float
    maturity_age_days: float

    def to_dict(self) -> dict[str, object]:
        return self.__dict__.copy()


def observation_stats(
    label: np.ndarray,
    observed: np.ndarray,
    ages: np.ndarray | None,
    cutoff: pd.Timestamp,
    maturity_days: float,
) -> ObservationStats:
    """Counts over the given rows; mean/median age only when ``ages`` is supplied.

    The counts are computed on the whole training window (no large temporary), while
    the age statistics come from the training sample actually fitted — a 6.4 M-row
    age vector is a 48 MB allocation that a constrained host cannot always make.
    """
    label = np.asarray(label, dtype="int64")
    observed = np.asarray(observed, dtype="int64")
    n = label.size
    n_true_pos = int(label.sum())
    n_observed_pos = int(observed.sum())
    fake = int(((label == 1) & (observed == 0)).sum())
    return ObservationStats(
        cutoff=str(cutoff),
        n_train=n,
        n_true_pos=n_true_pos,
        n_observed_pos=n_observed_pos,
        n_fake_negative=fake,
        true_pos_rate=(n_true_pos / n) if n else 0.0,
        observed_pos_rate=(n_observed_pos / n) if n else 0.0,
        fake_negative_rate=(fake / n_true_pos) if n_true_pos else 0.0,
        mean_age_days=float(np.mean(ages)) if n and ages is not None and ages.size else 0.0,
        median_age_days=float(np.median(ages)) if n and ages is not None and ages.size else 0.0,
        maturity_age_days=float(maturity_days),
    )


def confirmed_delays(
    label: np.ndarray,
    assignment: DelayAssignment,
    train_mask: np.ndarray,
    cutoff: pd.Timestamp,
) -> np.ndarray:
    """Observed delays (days) of positives in the training window already confirmed.

    This is all the information a deployed system has about the delay distribution:
    it never sees the delay of a positive that has not confirmed yet.
    """
    label = np.asarray(label, dtype="int64")
    at = np.datetime64(pd.Timestamp(cutoff), "ns")
    mask = train_mask & (label == 1) & (assignment.confirm_time <= at)
    return assignment.delay_days[mask]
