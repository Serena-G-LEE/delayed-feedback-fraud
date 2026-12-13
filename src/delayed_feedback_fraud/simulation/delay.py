"""The confirmation-delay process and its survival function.

A delay is the time between a transaction and the moment its label becomes usable
(a chargeback confirmed, a case closed). It is modelled as a mixture of fixed and
uniform components plus an optional "never confirmed" atom, and everything the
corrections need is expressed through

    survival(a) = P(d > a)      # a positive of age `a` is still unconfirmed
    maturity(a) = P(d <= a) = 1 - survival(a)

The distribution is sampled once per dataset with a fixed seed and shared by every
method, and it can also be *estimated from observed confirmations* (``empirical``),
which is what a real system would have to do.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..config import DelaySpec

_TOL = 1e-12


@dataclass(frozen=True)
class DelaySummary:
    n: int
    never: int
    mean_days: float
    median_days: float
    max_days: float
    share_observed_within_7d: float

    def to_dict(self) -> dict[str, float]:
        return {
            "n": self.n,
            "never": self.never,
            "mean_days": self.mean_days,
            "median_days": self.median_days,
            "max_days": self.max_days,
            "share_observed_within_7d": self.share_observed_within_7d,
        }


def sample_delays(spec: DelaySpec, n: int, *, rng: np.random.Generator) -> np.ndarray:
    """Draw ``n`` delays in days; ``np.nan`` marks a label that never confirms."""
    if n < 0:
        raise ValueError("n must be >= 0")
    components = spec.components
    probs = np.array([c.prob for c in components], dtype="float64")
    probs = probs / probs.sum()
    choice = rng.choice(len(components), size=n, p=probs)
    delays = np.full(n, np.nan, dtype="float64")
    for i, component in enumerate(components):
        mask = choice == i
        count = int(mask.sum())
        if count == 0 or component.is_never:
            continue
        if component.is_uniform:
            delays[mask] = rng.uniform(float(component.low), float(component.high), size=count)
        else:
            delays[mask] = float(component.days)
    return delays


def survival(spec: DelaySpec, ages: np.ndarray | float) -> np.ndarray:
    """``P(d > a)`` for the configured mixture, vectorised over ``ages`` (days)."""
    a = np.atleast_1d(np.asarray(ages, dtype="float64"))
    total = np.zeros_like(a)
    for component in spec.components:
        if component.is_never:
            total += component.prob
        elif component.is_uniform:
            low, high = float(component.low), float(component.high)
            width = max(high - low, _TOL)
            frac = np.clip((high - a) / width, 0.0, 1.0)
            total += component.prob * frac
        else:
            total += component.prob * (a < float(component.days)).astype("float64")
    return np.clip(total, 0.0, 1.0)


def maturity(spec: DelaySpec, ages: np.ndarray | float) -> np.ndarray:
    return 1.0 - survival(spec, ages)


def never_prob(spec: DelaySpec) -> float:
    return float(sum(c.prob for c in spec.components if c.is_never))


def maturity_age(spec: DelaySpec, level: float = 0.99) -> float:
    """Smallest age at which ``P(d <= age) >= level`` (capped at the finite max)."""
    if not 0.5 < level < 1.0:
        raise ValueError("level must be in (0.5, 1)")
    finite_max = spec.max_days
    grid = np.linspace(0.0, max(finite_max, 1.0), 20_001)
    reached = maturity(spec, grid) >= level
    if not reached.any():
        return float(finite_max)
    return float(grid[np.argmax(reached)])


def summarize(delays: np.ndarray) -> DelaySummary:
    finite = delays[~np.isnan(delays)]
    if finite.size == 0:
        return DelaySummary(n=delays.size, never=int(np.isnan(delays).sum()), mean_days=0.0,
                            median_days=0.0, max_days=0.0, share_observed_within_7d=0.0)
    return DelaySummary(
        n=int(delays.size),
        never=int(np.isnan(delays).sum()),
        mean_days=float(np.mean(finite)),
        median_days=float(np.median(finite)),
        max_days=float(np.max(finite)),
        share_observed_within_7d=float(np.mean(finite <= 7.0)),
    )


# --------------------------------------------------------------------------- #
# estimation from observed data
# --------------------------------------------------------------------------- #
def empirical_survival(confirmed_delays_days: np.ndarray, ages: np.ndarray | float) -> np.ndarray:
    """Step survival curve built from delays of *confirmed* positives.

    ``confirmed_delays_days`` must contain only observed delays (finite). With no
    observations the curve is all zero — callers must treat ``survival <= 0`` as
    "no information" and fall back (they do: weights are capped and skipped).
    """
    ages_arr = np.atleast_1d(np.asarray(ages, dtype="float64"))
    delays = np.asarray(confirmed_delays_days, dtype="float64")
    delays = delays[np.isfinite(delays)]
    if delays.size == 0:
        return np.zeros_like(ages_arr)
    # survival(a) = share of observed delays strictly greater than a
    return np.array([float(np.mean(delays > a)) for a in ages_arr], dtype="float64")


def empirical_maturity(confirmed_delays_days: np.ndarray, ages: np.ndarray | float) -> np.ndarray:
    return 1.0 - empirical_survival(confirmed_delays_days, ages)


class SurvivalCurve:
    """A survival curve that can be configured (``oracle``) or estimated (``empirical``).

    ``__call__(ages)`` returns ``P(d > age)`` clamped to ``[0, 1]``.
    """

    def __init__(self, kind: str, spec: DelaySpec, confirmed_delays_days: np.ndarray | None = None):
        if kind not in ("oracle", "empirical"):
            raise ValueError(f"delay_cdf must be 'oracle' or 'empirical', got {kind!r}")
        self.kind = kind
        self.spec = spec
        self.confirmed = (
            np.asarray(confirmed_delays_days, dtype="float64") if confirmed_delays_days is not None else np.array([])
        )
        self.confirmed = self.confirmed[np.isfinite(self.confirmed)]

    @property
    def n_confirmed(self) -> int:
        return int(self.confirmed.size)

    def __call__(self, ages: np.ndarray | float) -> np.ndarray:
        if self.kind == "oracle":
            return survival(self.spec, ages)
        return empirical_survival(self.confirmed, ages)

    def describe(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "n_confirmed_delays": self.n_confirmed,
            "mean_confirmed_delay": float(np.mean(self.confirmed)) if self.confirmed.size else None,
        }
