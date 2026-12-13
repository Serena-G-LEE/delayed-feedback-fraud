"""Schema validation for raw files and for the standard in-memory frame.

The contract between the loaders and everything downstream is a *standard frame*:

=============  ==========================================================
``event_time`` ``datetime64`` — when the transaction happened, non-decreasing
``label``      ``int8`` in {0, 1} — ground truth fraud flag
other columns  dataset-specific raw feature columns (see ``loaders.py``)
=============  ==========================================================

Every failure is raised as ``SchemaError`` naming the column and the actual value,
because the most expensive bugs in this kind of project are a renamed column or a
silently re-ordered time axis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pandas as pd

from .registry import DatasetSpec

STANDARD_TIME = "event_time"
STANDARD_LABEL = "label"
# Above this row count the O(n) duplicate check is skipped (see validate_standard_frame).
DUPLICATE_CHECK_MAX_ROWS = 2_000_000


class SchemaError(ValueError):
    """Raised when a dataset does not match its declared schema."""


@dataclass(frozen=True)
class ValidationReport:
    dataset: str
    rows: int
    positives: int
    fraud_rate: float
    time_min: pd.Timestamp
    time_max: pd.Timestamp
    span_days: float
    n_duplicate_rows: int
    warnings: tuple[str, ...] = field(default_factory=tuple)

    def summary(self) -> str:
        return (
            f"{self.dataset}: {self.rows:,} rows | {self.positives:,} positives "
            f"({100 * self.fraud_rate:.4f}%) | {self.time_min} .. {self.time_max} "
            f"({self.span_days:.2f} days) | {self.n_duplicate_rows:,} duplicate rows"
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "rows": self.rows,
            "positives": self.positives,
            "fraud_rate": self.fraud_rate,
            "time_min": str(self.time_min),
            "time_max": str(self.time_max),
            "span_days": self.span_days,
            "n_duplicate_rows": self.n_duplicate_rows,
            "warnings": list(self.warnings),
        }


def validate_raw_columns(df: pd.DataFrame, spec: DatasetSpec) -> None:
    """Check the raw file has every column the loader will read."""
    missing = [c for c in spec.required_columns if c not in df.columns]
    if missing:
        raise SchemaError(
            f"{spec.name}: raw file is missing column(s) {missing}. "
            f"Present columns: {list(df.columns)[:40]}"
        )
    if spec.label_column not in df.columns:  # pragma: no cover - covered by required_columns
        raise SchemaError(f"{spec.name}: label column '{spec.label_column}' is missing")


def validate_arrays(
    event_ns: np.ndarray,
    labels: np.ndarray,
    spec: DatasetSpec,
    *,
    n_duplicate_rows: int = -1,
    warnings: Sequence[str] = (),
) -> ValidationReport:
    """Core time/label checks on arrays — shared by the frame and the streaming loader.

    The streaming path never materialises a 6.4 M-row DataFrame, so the same checks
    must be expressible on the arrays a chunked loader accumulates.
    """
    event_ns = np.asarray(event_ns, dtype="datetime64[ns]")
    labels = np.asarray(labels)
    if event_ns.size == 0:
        raise SchemaError(f"{spec.name}: no rows")
    if np.isnat(event_ns).any():
        raise SchemaError(f"{spec.name}: {int(np.isnat(event_ns).sum())} NaT timestamps")
    if event_ns.size > 1 and not bool((np.diff(event_ns).astype("int64") >= 0).all()):
        backwards = int((np.diff(event_ns).astype("int64") < 0).sum())
        raise SchemaError(f"{spec.name}: event time is not sorted ascending ({backwards} backwards steps)")
    unique_labels = set(np.unique(labels).tolist())
    if not unique_labels.issubset({0, 1}):
        raise SchemaError(f"{spec.name}: labels must be binary, found {sorted(unique_labels)[:10]}")
    positives = int(np.asarray(labels, dtype="int64").sum())
    if positives == 0:
        raise SchemaError(f"{spec.name}: no positive (fraud) examples after loading")
    if positives == labels.size:
        raise SchemaError(f"{spec.name}: every row is a positive; the label column is wrong")
    span = event_ns.max() - event_ns.min()
    span_days = span.astype("int64") / 86_400_000_000_000
    if span_days <= 0:
        raise SchemaError(f"{spec.name}: time span is zero; a temporal split is impossible")
    return ValidationReport(
        dataset=spec.name,
        rows=int(labels.size),
        positives=positives,
        fraud_rate=positives / labels.size,
        time_min=pd.Timestamp(event_ns.min()),
        time_max=pd.Timestamp(event_ns.max()),
        span_days=float(span_days),
        n_duplicate_rows=int(n_duplicate_rows),
        warnings=tuple(warnings),
    )


def validate_standard_frame(df: pd.DataFrame, spec: DatasetSpec, *, check_features: Sequence[str] = ()) -> ValidationReport:
    """Validate the standard frame produced by a loader.

    Raises ``SchemaError`` for anything that would silently corrupt an experiment;
    collects non-fatal oddities (duplicates, constant columns) as warnings.
    """
    if not isinstance(df, pd.DataFrame):
        raise SchemaError(f"{spec.name}: expected a pandas DataFrame, got {type(df).__name__}")
    if len(df) == 0:
        raise SchemaError(f"{spec.name}: frame is empty")
    for column in (STANDARD_TIME, STANDARD_LABEL):
        if column not in df.columns:
            raise SchemaError(f"{spec.name}: standard column '{column}' is missing")

    leaked = [c for c in spec.leaky_columns if c in df.columns]
    if leaked:
        raise SchemaError(
            f"{spec.name}: label-leaking column(s) {leaked} present in the standard frame; "
            "the loader must drop them (see registry.leaky_columns)"
        )

    event_time = df[STANDARD_TIME]
    if not pd.api.types.is_datetime64_any_dtype(event_time):
        raise SchemaError(f"{spec.name}: '{STANDARD_TIME}' must be datetime64, got {event_time.dtype}")
    if event_time.isna().any():
        raise SchemaError(f"{spec.name}: '{STANDARD_TIME}' has {int(event_time.isna().sum())} NaT values")
    if not event_time.is_monotonic_increasing:
        bad = int((event_time.diff().dt.total_seconds() < 0).sum())
        raise SchemaError(f"{spec.name}: '{STANDARD_TIME}' is not sorted ascending ({bad} backwards steps)")

    label = df[STANDARD_LABEL]
    if label.isna().any():
        raise SchemaError(f"{spec.name}: '{STANDARD_LABEL}' has {int(label.isna().sum())} missing values")
    values = set(pd.unique(label).tolist())
    if not values.issubset({0, 1}):
        raise SchemaError(f"{spec.name}: '{STANDARD_LABEL}' must be binary, found values {sorted(values)[:10]}")
    if not pd.api.types.is_integer_dtype(label):
        raise SchemaError(f"{spec.name}: '{STANDARD_LABEL}' must be an integer dtype, got {label.dtype}")

    positives = int(label.sum())
    if positives == 0:
        raise SchemaError(f"{spec.name}: no positive (fraud) examples after loading")
    if positives == len(df):
        raise SchemaError(f"{spec.name}: every row is a positive; the label column is wrong")

    warnings: list[str] = []
    # Hashing every column of a 6.4 M-row frame needs ~1 GB of temporaries; above this
    # size the duplicate check is skipped and reported instead of crashing a small host.
    if len(df) <= DUPLICATE_CHECK_MAX_ROWS:
        n_dup = int(df.duplicated().sum())
    else:
        n_dup = -1
        warnings.append(
            f"duplicate check skipped for {len(df):,} rows (limit DUPLICATE_CHECK_MAX_ROWS="
            f"{DUPLICATE_CHECK_MAX_ROWS:,})"
        )
    if n_dup > 0:
        warnings.append(
            f"{n_dup:,} exactly duplicated rows remain"
            + (" (drop_duplicate_rows=True should have removed them)" if spec.drop_duplicate_rows else "")
        )

    for column in check_features:
        if column not in df.columns:
            raise SchemaError(f"{spec.name}: feature column '{column}' is missing")
        series = df[column]
        if not pd.api.types.is_numeric_dtype(series):
            raise SchemaError(f"{spec.name}: feature '{column}' is not numeric (dtype {series.dtype})")
        n_nan = int(series.isna().sum())
        if n_nan:
            raise SchemaError(f"{spec.name}: feature '{column}' has {n_nan} NaN values; features must be finite")
        arr = series.to_numpy(dtype="float64", copy=False)
        if not np.isfinite(arr).all():
            raise SchemaError(f"{spec.name}: feature '{column}' contains inf values")
        if float(np.nanmax(arr)) == float(np.nanmin(arr)):
            warnings.append(f"feature '{column}' is constant")

    span = event_time.max() - event_time.min()
    span_days = span.total_seconds() / 86400.0
    if span_days <= 0:
        raise SchemaError(f"{spec.name}: time span is zero; a temporal split is impossible")

    return ValidationReport(
        dataset=spec.name,
        rows=len(df),
        positives=positives,
        fraud_rate=positives / len(df),
        time_min=event_time.min(),
        time_max=event_time.max(),
        span_days=span_days,
        n_duplicate_rows=n_dup,
        warnings=tuple(warnings),
    )


def validate_feature_matrix(features: pd.DataFrame, *, dataset: str) -> None:
    """The model-ready matrix must be numeric, finite and non-empty."""
    if features.shape[1] == 0:
        raise SchemaError(f"{dataset}: feature matrix has no columns")
    if features.shape[0] == 0:
        raise SchemaError(f"{dataset}: feature matrix has no rows")
    bad_dtypes = [c for c in features.columns if not pd.api.types.is_numeric_dtype(features[c])]
    if bad_dtypes:
        raise SchemaError(f"{dataset}: non-numeric feature columns {bad_dtypes[:10]}")
    # Column-wise: converting the whole matrix to float32 would double the peak memory
    # of a 6.4 M-row frame (which is how this benchmark failed once already).
    offenders = []
    for column in features.columns:
        values = features[column].to_numpy(dtype="float32", copy=False)
        if not np.isfinite(values).all():
            offenders.append(column)
    if offenders:
        raise SchemaError(f"{dataset}: non-finite values in feature column(s) {offenders[:10]}")
