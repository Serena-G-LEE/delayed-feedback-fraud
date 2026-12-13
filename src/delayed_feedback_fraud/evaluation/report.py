"""Writing results: CSV tables, the aggregate table, the console summary, metadata.

Every table is written with an explicit column order so a diff between two runs is
readable, and floats are rounded only at write time (the in-memory values stay full
precision for the aggregate).
"""

from __future__ import annotations

import json
import platform
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import pandas as pd

SUMMARY_COLUMNS = (
    "dataset",
    "model",
    "method",
    "cutoff_index",
    "cutoff",
    "test_end",
    "n_train",
    "n_train_true_pos",
    "n_train_observed_pos",
    "fake_negative_rate",
    "n_test",
    "n_pos_test",
    "pr_auc",
    "roc_auc",
    "recall_at_fpr_1",
    "recall_at_fpr_5",
    "brier",
    "ece",
    "mean_score",
    "fallback",
    "max_weight",
)

LABEL_COLUMNS = (
    "dataset",
    "cutoff_index",
    "cutoff",
    "n_train",
    "n_true_pos",
    "n_observed_pos",
    "n_fake_negative",
    "true_pos_rate",
    "observed_pos_rate",
    "fake_negative_rate",
    "mean_age_days",
    "median_age_days",
    "maturity_age_days",
)

DRIFT_COLUMNS = (
    "dataset",
    "cutoff_index",
    "cutoff",
    "train_pos_rate",
    "test_pos_rate",
    "pos_rate_change",
    "psi_mean",
    "psi_max",
    "psi_top_feature",
    "psi_n_above_0_2",
)

METRIC_COLUMNS = ("pr_auc", "roc_auc", "recall_at_fpr_1", "recall_at_fpr_5", "brier", "ece", "mean_score")


def ensure_dir(path: str | Path) -> Path:
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_table(rows: Iterable[dict[str, Any]], path: str | Path, columns: Sequence[str] | None = None) -> pd.DataFrame:
    path = Path(path)
    ensure_dir(path.parent)
    frame = pd.DataFrame(list(rows))
    if frame.empty:
        frame = pd.DataFrame(columns=list(columns or []))
    if columns:
        for column in columns:
            if column not in frame.columns:
                frame[column] = np.nan
        frame = frame.loc[:, list(columns)]
    frame.to_csv(path, index=False, encoding="utf-8", float_format="%.6g")
    return frame


def aggregate(summary: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation of every metric over cutoffs."""
    if summary.empty:
        return pd.DataFrame(columns=["dataset", "model", "method", "n_cutoffs", *METRIC_COLUMNS])
    metrics = [c for c in METRIC_COLUMNS if c in summary.columns]
    grouped = summary.groupby(["dataset", "model", "method"], dropna=False)
    mean = grouped[metrics].mean()
    std = grouped[metrics].std(ddof=0)
    counts = grouped.size().rename("n_cutoffs")
    mean.columns = [f"{c}_mean" for c in metrics]
    std.columns = [f"{c}_std" for c in metrics]
    out = pd.concat([counts, mean, std], axis=1).reset_index()
    return out


def format_summary(agg: pd.DataFrame) -> str:
    """A compact console table: one row per (model, method)."""
    if agg.empty:
        return "(no results)"
    columns = ["dataset", "model", "method", "n_cutoffs", "pr_auc_mean", "recall_at_fpr_1_mean", "brier_mean"]
    columns = [c for c in columns if c in agg.columns]
    view = agg.loc[:, columns].copy()
    for column in view.columns:
        if view[column].dtype.kind == "f":
            view[column] = view[column].round(4)
    return view.to_string(index=False)


def write_json(payload: dict[str, Any], path: str | Path) -> Path:
    path = Path(path)
    ensure_dir(path.parent)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=_json_default)
        handle.write("\n")
    return path


def _json_default(value: Any) -> Any:
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.ndarray,)):
        return value.tolist()
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if hasattr(value, "__dict__"):
        try:
            return asdict(value)
        except TypeError:
            return str(value)
    return str(value)


def package_versions() -> dict[str, str]:
    import sklearn

    versions = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
    }
    for name in ("lightgbm", "xgboost"):
        try:
            module = __import__(name)
            versions[name] = getattr(module, "__version__", "unknown")
        except Exception:  # pragma: no cover - optional backends
            versions[name] = "not installed"
    return versions


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")
