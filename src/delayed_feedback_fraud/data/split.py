"""Temporal split: a grid of cutoffs, an expanding training set, and the next
window as the test set.

There is no random split and no group split in this repository. Every model is
trained on ``event_time < cutoff`` and scored on ``cutoff <= event_time < next``,
which is the only split that matches how a fraud model is deployed.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from ..config import SplitSpec


class SplitError(ValueError):
    """Raised when the time span cannot support the requested cutoff grid."""


@dataclass(frozen=True)
class Cutoff:
    """One training cutoff and the window it is evaluated on."""

    index: int
    at: pd.Timestamp
    test_end: pd.Timestamp
    train_rows: int
    test_rows: int

    def to_dict(self) -> dict[str, object]:
        return {
            "index": self.index,
            "cutoff": str(self.at),
            "test_end": str(self.test_end),
            "train_rows": self.train_rows,
            "test_rows": self.test_rows,
        }


def make_cutoffs(event_time: pd.Series | np.ndarray, split: SplitSpec) -> list[Cutoff]:
    """Place ``n_cutoffs`` cutoffs evenly (in time) inside ``[start_frac, end_frac]``.

    The last evaluation window ends at ``eval_end_frac`` of the span, not at the end
    of the file: a dataset can have a tail that must not be scored (PaySim's final
    hours are a simulator artefact where every row is fraudulent).
    """
    times = np.asarray(event_time, dtype="datetime64[ns]")
    if times.size == 0:
        raise SplitError("event_time is empty")
    t_min = pd.Timestamp(times.min())
    t_max = pd.Timestamp(times.max())
    span = t_max - t_min
    if span <= pd.Timedelta(0):
        raise SplitError("event_time has zero span; cannot build a temporal split")

    horizon = t_min + span * float(split.eval_end_frac)
    fractions = np.linspace(split.start_frac, split.end_frac, split.n_cutoffs)
    cut_times: list[pd.Timestamp] = []
    for frac in fractions:
        candidate = t_min + span * float(frac)
        if cut_times and candidate <= cut_times[-1]:
            raise SplitError(
                f"cutoff fractions collapse to the same timestamp ({candidate}); "
                "increase the time span or reduce split.n_cutoffs"
            )
        cut_times.append(candidate)

    cutoffs: list[Cutoff] = []
    for i, at in enumerate(cut_times):
        end = cut_times[i + 1] if i + 1 < len(cut_times) else horizon
        at_ns = np.datetime64(at, "ns")
        end_ns = np.datetime64(end, "ns")
        train_rows = int((times < at_ns).sum())
        test_rows = int(((times >= at_ns) & (times < end_ns)).sum())
        if train_rows < split.min_train_rows:
            raise SplitError(
                f"cutoff {i} ({at}) has only {train_rows} training rows (< split.min_train_rows="
                f"{split.min_train_rows}); move split.start_frac later in time"
            )
        if test_rows < split.min_test_rows:
            raise SplitError(
                f"cutoff {i} ({at}) has only {test_rows} test rows (< split.min_test_rows="
                f"{split.min_test_rows}); reduce split.n_cutoffs or widen the span"
            )
        cutoffs.append(Cutoff(index=i, at=at, test_end=end, train_rows=train_rows, test_rows=test_rows))
    return cutoffs


def window_mask(event_time: pd.Series | np.ndarray, cutoff: Cutoff) -> np.ndarray:
    """Boolean mask of the evaluation window that follows ``cutoff``."""
    times = np.asarray(event_time, dtype="datetime64[ns]")
    at = np.datetime64(cutoff.at, "ns")
    end = np.datetime64(cutoff.test_end, "ns")
    return (times >= at) & (times < end)


def train_mask(event_time: pd.Series | np.ndarray, cutoff: Cutoff) -> np.ndarray:
    """Boolean mask of the expanding training set at ``cutoff``."""
    times = np.asarray(event_time, dtype="datetime64[ns]")
    return times < np.datetime64(cutoff.at, "ns")


def subsample_train_indices(
    train_idx: np.ndarray,
    labels: np.ndarray,
    max_negatives: int | None,
    rng: np.random.Generator,
    *,
    block_size: int = 1_000_000,
) -> np.ndarray:
    """Keep every positive and at most ``max_negatives`` negatives.

    Negatives are drawn with a streaming reservoir so the peak memory is
    ``max_negatives + block_size`` indices instead of every negative index of the
    training window (5.2 M indices = 42 MB for PaySim, which is enough to fail on a
    constrained host right after the matrix is loaded). The draw is uniform over the
    negatives, and the result is sorted so the training set keeps its time order.
    """
    idx = np.asarray(train_idx)
    if max_negatives is None or idx.size == 0:
        return idx

    reservoir = np.empty(0, dtype=idx.dtype)
    for start in range(0, idx.size, block_size):
        segment = idx[start : start + block_size]
        negatives = segment[labels[segment] == 0]
        if negatives.size == 0:
            continue
        pool = negatives if reservoir.size == 0 else np.concatenate([reservoir, negatives])
        if pool.size > max_negatives:
            pool = pool[np.sort(rng.choice(pool.size, size=max_negatives, replace=False))]
        reservoir = pool

    positives = idx[labels[idx] == 1]
    if reservoir.size == 0:
        return positives
    return np.sort(np.concatenate([positives, reservoir]))


def age_days(event_time: pd.Series | np.ndarray, at: pd.Timestamp) -> np.ndarray:
    """Label age (cutoff - event time) in days, as float64."""
    times = np.asarray(event_time, dtype="datetime64[ns]")
    at_ns = np.datetime64(pd.Timestamp(at), "ns")
    return (at_ns - times).astype("int64").astype("float64") / 86_400_000_000_000
