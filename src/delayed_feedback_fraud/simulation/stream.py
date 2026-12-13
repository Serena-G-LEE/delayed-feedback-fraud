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


@dataclass(frozen=True)
class DelayAssignment:
    """Per-row simulated confirmation delay, aligned with the frame's index."""

    delay_days: np.ndarray  # float64, NaN = never confirmed
    confirm_time: np.ndarray  # datetime64[ns], NaT = never confirmed

    def summary(self) -> DelaySummary:
        return summarize(self.delay_days)


def assign_delays(
    event_time: pd.Series,
    label: pd.Series,
    spec: DelaySpec,
    *,
    seed: int,
) -> DelayAssignment:
    """Sample a delay for every positive row; negatives confirm at event time."""
    label_arr = np.asarray(label, dtype="int64")
    n = label_arr.size
    if n == 0:
        raise ValueError("cannot assign delays to an empty frame")
    rng = np.random.default_rng(seed)
    pos_idx = np.flatnonzero(label_arr == 1)
    delays = np.zeros(n, dtype="float64")
    pos_delays = sample_delays(spec, pos_idx.size, rng=rng)
    delays[pos_idx] = pos_delays

    event_ns = pd.to_datetime(pd.Series(event_time)).to_numpy(dtype="datetime64[ns]")
    offset_ns = np.where(np.isnan(delays), 0.0, delays * _SECONDS_PER_DAY)
    confirm_ns = event_ns + (offset_ns * 1e9).astype("int64").astype("timedelta64[ns]")
    confirm = confirm_ns.astype("datetime64[ns]")
    confirm[np.isnan(delays)] = np.datetime64("NaT")
    return DelayAssignment(delay_days=delays, confirm_time=confirm)


def observed_labels(
    label: pd.Series,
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
    ages: np.ndarray,
    cutoff: pd.Timestamp,
    maturity_days: float,
) -> ObservationStats:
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
        mean_age_days=float(np.mean(ages)) if n else 0.0,
        median_age_days=float(np.median(ages)) if n else 0.0,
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
