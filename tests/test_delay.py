from __future__ import annotations

import numpy as np
import pytest

from delayed_feedback_fraud.config import DelaySpec
from delayed_feedback_fraud.simulation.delay import (
    SurvivalCurve,
    empirical_maturity,
    empirical_survival,
    maturity,
    maturity_age,
    sample_delays,
    summarize,
    survival,
)


@pytest.fixture
def spec() -> DelaySpec:
    return DelaySpec.from_dict(
        {
            "components": [
                {"name": "instant", "prob": 0.45, "days": 0.0},
                {"name": "short", "prob": 0.35, "days": {"uniform": [1, 4]}},
                {"name": "long", "prob": 0.15, "days": 7.0},
                {"name": "never", "prob": 0.05, "days": None},
            ],
            "seed": 3,
        }
    )


def test_sample_delays_respects_mixture(spec: DelaySpec) -> None:
    delays = sample_delays(spec, 200_000, rng=np.random.default_rng(0))
    assert delays.shape == (200_000,)
    never_share = float(np.isnan(delays).mean())
    assert never_share == pytest.approx(0.05, abs=0.005)
    finite = delays[~np.isnan(delays)]
    instant_share = float(np.mean(finite == 0.0))
    assert instant_share == pytest.approx(0.45 / 0.95, abs=0.01)
    short = finite[(finite > 0) & (finite < 7)]
    assert short.min() >= 1.0 - 1e-9 and short.max() <= 4.0 + 1e-9
    assert float(np.mean(finite == 7.0)) == pytest.approx(0.15 / 0.95, abs=0.01)


def test_sample_delays_is_seeded(spec: DelaySpec) -> None:
    a = sample_delays(spec, 1000, rng=np.random.default_rng(5))
    b = sample_delays(spec, 1000, rng=np.random.default_rng(5))
    np.testing.assert_array_equal(a, b)


def test_sample_delays_zero_rows(spec: DelaySpec) -> None:
    assert sample_delays(spec, 0, rng=np.random.default_rng(0)).size == 0


def test_survival_is_non_increasing_and_bounded(spec: DelaySpec) -> None:
    ages = np.linspace(0, 10, 101)
    surv = survival(spec, ages)
    assert np.all(np.diff(surv) <= 1e-12)
    assert np.all(surv >= 0.0) and np.all(surv <= 1.0)


def test_survival_at_zero_equals_never_plus_positive_delay_mass(spec: DelaySpec) -> None:
    # P(d > 0) = 0.35 + 0.15 + 0.05 (the instant component is exactly zero)
    assert float(survival(spec, 0.0)[0]) == pytest.approx(0.55, abs=1e-9)


def test_survival_far_out_is_only_the_never_mass(spec: DelaySpec) -> None:
    assert float(survival(spec, 100.0)[0]) == pytest.approx(0.05, abs=1e-9)


def test_maturity_complements_survival(spec: DelaySpec) -> None:
    ages = np.array([0.0, 0.5, 2.0, 6.9, 7.0])
    np.testing.assert_allclose(maturity(spec, ages), 1.0 - survival(spec, ages))


def test_maturity_age_reaches_finite_max(spec: DelaySpec) -> None:
    # the never atom (5%) makes 0.99 unreachable, so the answer is the finite maximum
    assert maturity_age(spec, 0.99) == pytest.approx(7.0, abs=0.01)
    assert maturity_age(spec, 0.7) < 7.0  # reaches 0.7 while the slow component is still running


def test_summarize_counts_never() -> None:
    delays = np.array([0.0, 1.0, 2.0, np.nan, np.nan, 10.0])
    summary = summarize(delays)
    assert summary.n == 6
    assert summary.never == 2
    assert summary.max_days == 10.0
    assert summary.share_observed_within_7d == pytest.approx(3 / 4)


def test_empirical_survival_from_observed_delays() -> None:
    delays = np.array([0.0, 0.0, 1.0, 3.0, 9.0])
    surv = empirical_survival(delays, np.array([0.0, 1.0, 2.0, 9.0]))
    np.testing.assert_allclose(surv, [3 / 5, 2 / 5, 2 / 5, 0.0])
    np.testing.assert_allclose(empirical_maturity(delays, np.array([0.0, 9.0])), [2 / 5, 1.0])


def test_empirical_survival_without_observations_is_zero() -> None:
    np.testing.assert_allclose(empirical_survival(np.array([]), np.array([0.0, 1.0])), [0.0, 0.0])


def test_survival_curve_kinds(spec: DelaySpec) -> None:
    oracle = SurvivalCurve("oracle", spec)
    empirical = SurvivalCurve("empirical", spec, confirmed_delays_days=np.array([0.0, 0.0, 1.0, 2.0]))
    assert oracle(0.0)[0] == pytest.approx(0.55)
    assert empirical(0.0)[0] == pytest.approx(0.5)
    assert empirical.n_confirmed == 4
    assert empirical.describe()["kind"] == "empirical"
    with pytest.raises(ValueError):
        SurvivalCurve("bogus", spec)
