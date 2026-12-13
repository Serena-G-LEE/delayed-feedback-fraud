"""Shared fixtures: synthetic data in the *real* schema of each dataset.

Every fixture is deliberately small (a few thousand rows) so the whole suite runs
in seconds, but the column names, dtypes and quirks mirror what the loaders see in
the downloaded files — that is what makes the tests able to catch a schema drift.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

PAYSIM_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")
ULB_EPOCH = pd.Timestamp("2013-09-01")
PAYSIM_EPOCH = pd.Timestamp("2019-01-01")


def make_paysim_raw(n: int = 6000, span_hours: int = 720, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """A frame with exactly the columns of ``paysim.csv`` (including leaky ones)."""
    rng = np.random.default_rng(seed)
    steps = np.sort(rng.integers(1, span_hours + 1, size=n))
    types = rng.choice(PAYSIM_TYPES, size=n, p=[0.2, 0.4, 0.02, 0.3, 0.08])
    amount = np.round(rng.lognormal(mean=7.5, sigma=1.2, size=n), 2)
    old_org = np.round(rng.lognormal(mean=10.0, sigma=1.5, size=n), 2)
    new_org = np.maximum(old_org - amount, 0.0)
    old_dest = np.round(rng.lognormal(mean=8.0, sigma=1.5, size=n), 2)
    new_dest = old_dest + amount
    fraud = (rng.random(n) < fraud_rate).astype("int8")
    fraud[~np.isin(types, ("CASH_OUT", "TRANSFER"))] = 0
    names = np.array([f"C{1000000 + i}" for i in range(n)])
    dests = np.array([f"M{2000000 + i}" if i % 3 == 0 else f"C{3000000 + i}" for i in range(n)])
    return pd.DataFrame(
        {
            "step": steps,
            "type": types,
            "amount": amount,
            "nameOrig": names,
            "oldbalanceOrg": old_org,
            "newbalanceOrig": new_org,
            "nameDest": dests,
            "oldbalanceDest": old_dest,
            "newbalanceDest": new_dest,
            "isFraud": fraud,
            "isFlaggedFraud": (fraud & (amount > 1e6)).astype("int8"),
        }
    )


def make_ulb_raw(n: int = 4000, span_seconds: int = 172_000, fraud_rate: float = 0.017, seed: int = 1) -> pd.DataFrame:
    """A frame with exactly the attributes of ``creditcard.arff`` (nominal Class)."""
    rng = np.random.default_rng(seed)
    times = np.sort(rng.uniform(0, span_seconds, size=n))
    data = {f"V{i}": rng.normal(size=n).round(6) for i in range(1, 29)}
    data["Time"] = times.round(3)
    data["Amount"] = np.round(rng.lognormal(3.5, 1.3, size=n), 2)
    labels = (rng.random(n) < fraud_rate).astype(int)
    frame = pd.DataFrame(data)
    frame["Class"] = np.where(labels == 1, "'1'", "'0'")
    return frame


def standard_paysim_frame(n: int = 6000, span_days: float = 30.0, fraud_rate: float = 0.02, seed: int = 0) -> pd.DataFrame:
    """The standard frame a paysim loader produces (event_time, label, raw features)."""
    raw = make_paysim_raw(n=n, span_hours=int(span_days * 24), fraud_rate=fraud_rate, seed=seed)
    frame = raw.drop(columns=["nameOrig", "isFlaggedFraud"])
    frame["event_time"] = PAYSIM_EPOCH + pd.to_timedelta(frame.pop("step").astype("int64"), unit="h")
    frame["label"] = frame.pop("isFraud").astype("int8")
    frame["is_merchant"] = frame.pop("nameDest").str.startswith("M").astype("int8")
    frame["type"] = frame["type"].astype("category")
    return frame.sort_values("event_time", kind="stable").reset_index(drop=True)


def standard_ulb_frame(n: int = 4000, span_hours: float = 48.0, fraud_rate: float = 0.017, seed: int = 1) -> pd.DataFrame:
    raw = make_ulb_raw(n=n, span_seconds=int(span_hours * 3600), fraud_rate=fraud_rate, seed=seed)
    frame = raw.copy()
    frame["label"] = frame.pop("Class").str.strip("'").astype("int8")
    frame["event_time"] = ULB_EPOCH + pd.to_timedelta(frame["Time"].astype("float64"), unit="s")
    return frame.sort_values("event_time", kind="stable").reset_index(drop=True)


@pytest.fixture
def paysim_frame() -> pd.DataFrame:
    return standard_paysim_frame()


@pytest.fixture
def ulb_frame() -> pd.DataFrame:
    return standard_ulb_frame()


@pytest.fixture
def base_config_dict() -> dict:
    return {
        "dataset": {"name": "paysim"},
        "seed": 7,
        "data_dir": "data/raw",
        "output_dir": "results",
        "delay": {
            "components": [
                {"name": "instant", "prob": 0.45, "days": 0.0},
                {"name": "short", "prob": 0.35, "days": {"uniform": [1, 4]}},
                {"name": "long", "prob": 0.15, "days": 7.0},
                {"name": "never", "prob": 0.05, "days": None},
            ],
            "seed": 11,
        },
        "split": {"start_frac": 0.5, "end_frac": 0.85, "n_cutoffs": 3, "min_train_rows": 100, "min_test_rows": 10},
        "evaluation": {"fpr_targets": [0.01, 0.05], "ece_bins": 10},
        "models": {"lightgbm": {"n_estimators": 20}, "xgboost": {"n_estimators": 20}, "logreg": {}},
        "methods": ["oracle", "naive", "waiting_window", {"name": "importance_weighted", "max_weight": 10.0}],
        "run": {"models": ["lightgbm"], "negatives_per_cutoff": 2000},
    }
