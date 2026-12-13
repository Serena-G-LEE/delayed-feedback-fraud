"""Dataset loaders: raw file -> standard frame -> model-ready feature matrix.

Each loader is small and does exactly four things: read the columns it needs with
explicit dtypes, drop the columns that would leak the label, build the standard
columns (``event_time``, ``label``), and hand the frame to the schema validator.
Feature construction is a separate, pure step (``build_features``) with a fixed
column order per dataset, so a training matrix and a scoring matrix can never have
their columns in a different order.
"""

from __future__ import annotations

import io
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .._memory import release_memory
from .download import ensure_dataset
from .registry import DatasetSpec, get_spec
from .schema import (
    STANDARD_LABEL,
    STANDARD_TIME,
    SchemaError,
    ValidationReport,
    validate_arrays,
    validate_feature_matrix,
    validate_raw_columns,
    validate_standard_frame,
)

# --------------------------------------------------------------------------- #
# feature definitions (order is part of the contract)
# --------------------------------------------------------------------------- #
PAYSIM_TYPES = ("CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER")

PAYSIM_FEATURES = (
    "amount_log",
    "old_balance_org",
    "new_balance_orig",
    "old_balance_dest",
    "new_balance_dest",
    "orig_balance_delta",
    "dest_balance_delta",
    "is_merchant",
    "amount_over_balance",
    *(f"type_{t}" for t in PAYSIM_TYPES),
)

ULB_FEATURES = (
    *(f"V{i}" for i in range(1, 29)),
    "amount_log",
    "hour_sin",
    "hour_cos",
)

FEATURES_BY_DATASET: dict[str, tuple[str, ...]] = {
    "paysim": PAYSIM_FEATURES,
    "ulb_creditcard": ULB_FEATURES,
}

_SECONDS_PER_DAY = 86_400.0


# --------------------------------------------------------------------------- #
# ARFF reader (OpenML ships the ULB dataset as ARFF)
# --------------------------------------------------------------------------- #
_ATTR_RE = re.compile(r"^@attribute\s+(?:'([^']*)'|\"([^\"]*)\"|(\S+))\s+(.+)$", re.IGNORECASE)


def _count_csv_rows(path: Path) -> int:
    """Number of data rows in a CSV (header excluded), read as bytes."""
    with path.open("rb") as handle:
        total = sum(1 for _ in handle)
    rows = total - 1
    if rows <= 0:
        raise SchemaError(f"{path.name}: no data rows")
    return rows


def read_openml_arff(path: str | Path) -> pd.DataFrame:
    """Read a dense OpenML ARFF file into a DataFrame.

    Only what the ULB file needs is supported (numeric and nominal attributes, a
    ``@data`` marker, no sparse rows), and unsupported input fails with a message
    rather than silently producing wrong columns. The file is streamed: the data
    section is handed to ``pandas.read_csv`` as an open handle instead of being
    copied into memory (the file is 150 MB and this benchmark runs in small
    containers).
    """
    path = Path(path)
    names: list[str] = []
    nominal: dict[str, set[str]] = {}
    found_data = False
    with path.open("r", encoding="utf-8", errors="strict", newline="") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped.lower().startswith("@data"):
                found_data = True
                break
            if not stripped or stripped.startswith("%"):
                continue
            attr = _ATTR_RE.match(stripped)
            if not attr:
                continue
            name = next(g for g in attr.groups()[:3] if g is not None)
            kind = attr.group(4).strip()
            names.append(name)
            if kind.startswith("{"):
                nominal[name] = {v.strip().strip("'\"") for v in kind.strip("{}").split(",")}
        if not found_data:
            raise ValueError(f"{path.name}: no '@data' marker found; not a dense ARFF file")
        if not names:
            raise ValueError(f"{path.name}: no @attribute lines found")
        frame = pd.read_csv(handle, header=None, names=names, na_values=["?"])

    if frame.shape[1] != len(names):
        raise ValueError(f"{path.name}: {frame.shape[1]} data columns but {len(names)} attributes")
    for column, allowed in nominal.items():
        values = frame[column].astype("string").str.strip().str.strip("'\"")
        unknown = set(values.dropna().unique()) - allowed
        if unknown:
            raise ValueError(f"{path.name}: column '{column}' has values outside its nominal set: {sorted(unknown)[:5]}")
        frame[column] = values
    return frame


# --------------------------------------------------------------------------- #
# loaders
# --------------------------------------------------------------------------- #
PAYSIM_DTYPES: dict[str, Any] = {
    "step": "int32",
    "type": "category",
    "amount": "float32",
    "oldbalanceOrg": "float32",
    "newbalanceOrig": "float32",
    "nameDest": "string",
    "oldbalanceDest": "float32",
    "newbalanceDest": "float32",
    "isFraud": "int8",
}


def _paysim_standardize(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw PaySim columns -> standard frame (drops the leaky column and the ids)."""
    spec = get_spec("paysim")
    if frame.isna().any().any():
        nulls = frame.isna().sum()
        raise ValueError(f"paysim: unexpected missing values: {nulls[nulls > 0].to_dict()}")

    event_time = pd.Timestamp(spec.epoch) + pd.to_timedelta(frame.pop("step").astype("int64"), unit="h")
    label = frame.pop("isFraud").astype("int8")
    is_merchant = frame.pop("nameDest").str.startswith("M").fillna(False).astype("int8")
    frame[STANDARD_TIME] = event_time
    frame[STANDARD_LABEL] = label
    frame["is_merchant"] = is_merchant
    frame["type"] = frame["type"].astype("category")
    extra = set(frame.columns) - set(spec.required_columns) - {STANDARD_TIME, STANDARD_LABEL, "is_merchant"}
    if extra:
        raise ValueError(f"paysim: unexpected columns after transformation: {sorted(extra)}")
    return frame


def _paysim_standard_frame(raw_path: Path) -> pd.DataFrame:
    spec = get_spec("paysim")
    header = pd.read_csv(raw_path, nrows=0)
    validate_raw_columns(header, spec)
    # nameOrig is never read: ~6.3 M distinct ids, no usable signal, and it makes
    # group-by operations blow up on small machines.
    frame = pd.read_csv(raw_path, usecols=list(PAYSIM_DTYPES), dtype=PAYSIM_DTYPES)
    return _paysim_standardize(frame)


def _ulb_standard_frame(raw_path: Path) -> pd.DataFrame:
    spec = get_spec("ulb_creditcard")
    frame = read_openml_arff(raw_path)
    validate_raw_columns(frame, spec)

    frame[STANDARD_LABEL] = frame.pop(spec.label_column).astype("string").str.strip("'").astype("int8")
    event_time = pd.Timestamp(spec.epoch) + pd.to_timedelta(frame[spec.time_column].astype("float64"), unit="s")
    frame[STANDARD_TIME] = event_time
    if spec.drop_duplicate_rows:
        frame = frame.drop_duplicates()
    return frame.reset_index(drop=True)


def load_dataset(
    name: str,
    data_dir: str | Path,
    *,
    max_rows: int | None = None,
    download: bool = False,
) -> tuple[pd.DataFrame, Any]:
    """Load a registered dataset as a validated standard frame.

    ``max_rows`` keeps the time span but takes an evenly spaced stride sample; it
    exists for smoke tests and is reported in the run metadata. Returns the frame
    and the schema validation report.
    """
    spec = get_spec(name)
    path = ensure_dataset(spec, data_dir, download=download)
    if spec.format == "csv":
        frame = _paysim_standard_frame(path)
    elif spec.format == "arff":
        frame = _ulb_standard_frame(path)
    else:  # pragma: no cover - registry only ships csv/arff
        raise ValueError(f"{name}: unsupported file format '{spec.format}'")

    frame = frame.sort_values(STANDARD_TIME, kind="stable").reset_index(drop=True)
    if max_rows is not None and len(frame) > max_rows:
        stride = int(np.ceil(len(frame) / max_rows))
        frame = frame.iloc[::stride].reset_index(drop=True)

    report = validate_standard_frame(frame, spec, check_features=())
    return frame, report


def build_features(frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Build the numeric, finite feature matrix in the fixed order for ``dataset``."""
    required = {
        "paysim": ("amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest", "is_merchant", "type"),
        "ulb_creditcard": ("Amount", "Time"),
    }
    if dataset not in required:
        raise ValueError(f"no feature builder for dataset '{dataset}'")
    missing = [c for c in required[dataset] if c not in frame.columns]
    if missing:
        raise SchemaError(f"{dataset}: standard frame is missing feature source column(s) {missing}")

    n = len(frame)
    if dataset == "paysim":
        names = PAYSIM_FEATURES
        # Filled column by column into one float32 buffer: building the same matrix as a
        # pandas DataFrame of 14 columns temporarily needs a second copy of the frame.
        arr = np.empty((n, len(names)), dtype="float32")
        amount = frame["amount"].to_numpy(dtype="float32", copy=False)
        old_org = frame["oldbalanceOrg"].to_numpy(dtype="float32", copy=False)
        new_org = frame["newbalanceOrig"].to_numpy(dtype="float32", copy=False)
        old_dest = frame["oldbalanceDest"].to_numpy(dtype="float32", copy=False)
        new_dest = frame["newbalanceDest"].to_numpy(dtype="float32", copy=False)
        column = {name: i for i, name in enumerate(names)}
        arr[:, column["amount_log"]] = np.log1p(amount, dtype="float32")
        arr[:, column["old_balance_org"]] = old_org
        arr[:, column["new_balance_orig"]] = new_org
        arr[:, column["old_balance_dest"]] = old_dest
        arr[:, column["new_balance_dest"]] = new_dest
        arr[:, column["orig_balance_delta"]] = (old_org - amount - new_org).astype("float32")
        arr[:, column["dest_balance_delta"]] = (old_dest + amount - new_dest).astype("float32")
        arr[:, column["is_merchant"]] = frame["is_merchant"].to_numpy(dtype="float32", copy=False)
        arr[:, column["amount_over_balance"]] = (amount / (old_org + np.float32(1.0))).astype("float32")
        for t in PAYSIM_TYPES:
            arr[:, column[f"type_{t}"]] = (frame["type"] == t).to_numpy(dtype="float32")
    elif dataset == "ulb_creditcard":
        names = ULB_FEATURES
        arr = np.empty((n, len(names)), dtype="float32")
        for i in range(1, 29):
            arr[:, i - 1] = frame[f"V{i}"].to_numpy(dtype="float32", copy=False)
        amount = frame["Amount"].to_numpy(dtype="float32", copy=False)
        arr[:, 28] = np.log1p(amount, dtype="float32")
        seconds = frame["Time"].to_numpy(dtype="float64", copy=False)
        angle = 2.0 * np.pi * ((seconds % _SECONDS_PER_DAY) / 3600.0) / 24.0
        arr[:, 29] = np.sin(angle).astype("float32")
        arr[:, 30] = np.cos(angle).astype("float32")
    else:  # pragma: no cover - guarded above
        raise ValueError(f"no feature builder for dataset '{dataset}'")

    out = pd.DataFrame(arr, columns=list(names), copy=False)
    out = out.loc[:, list(names)]
    validate_feature_matrix(out, dataset=dataset)
    return out


@dataclass
class DesignMatrix:
    """Model-ready arrays plus the metadata a run needs (no raw frame retained)."""

    X: np.ndarray
    event_ns: np.ndarray
    y_true: np.ndarray
    feature_names: list[str]
    report: ValidationReport


def load_design_matrix(
    name: str,
    data_dir: str | Path,
    *,
    max_rows: int | None = None,
    download: bool = False,
    chunksize: int = 500_000,
) -> DesignMatrix:
    """Load a dataset straight into feature arrays, streaming the raw file.

    PaySim is 6.36 M rows: holding the standard frame (~730 MB) and the feature
    matrix (~340 MB) at the same time fails on a 2 GB machine, and the failure is an
    opaque MemoryError in the middle of a run. This path reads the CSV in chunks,
    builds features per chunk and keeps only the float32 matrix plus the two columns
    a run needs, so peak memory is ~450 MB.
    """
    spec = get_spec(name)
    path = ensure_dataset(spec, data_dir, download=download)
    names = list(dataset_feature_names(name))

    if name == "paysim":
        header = pd.read_csv(path, nrows=0)
        validate_raw_columns(header, spec)

        # Preallocate from the line count instead of concatenating chunk arrays:
        # concatenation needs the parts (356 MB) and the result (356 MB) alive at
        # once, which is exactly the allocation that failed on a constrained host.
        n_rows = _count_csv_rows(path)
        # dataset.max_rows is a stride *at read time*: on a small machine a 6.4 M-row
        # frame plus its feature matrix does not fit, and skipping rows while parsing
        # keeps the peak proportional to the rows actually used.
        stride = int(np.ceil(n_rows / max_rows)) if max_rows and n_rows > max_rows else 1
        n_use = len(range(0, n_rows, stride))
        X = np.empty((n_use, len(names)), dtype="float32")
        event_ns = np.empty(n_use, dtype="datetime64[ns]")
        y_true = np.empty(n_use, dtype="int8")
        position = 0
        last_seen: pd.Timestamp | None = None
        skip = (lambda i: i > 0 and (i - 1) % stride != 0) if stride > 1 else None
        for chunk in pd.read_csv(
            path, usecols=list(PAYSIM_DTYPES), dtype=PAYSIM_DTYPES, chunksize=chunksize, skiprows=skip
        ):
            standard = _paysim_standardize(chunk)
            if last_seen is not None and standard[STANDARD_TIME].iloc[0] < last_seen:
                raise SchemaError(
                    "paysim: rows are not time-ordered across chunks; the streaming loader requires "
                    "the released file's step-ascending order"
                )
            last_seen = standard[STANDARD_TIME].iloc[-1]
            block = build_features(standard, name).to_numpy(dtype="float32")
            stop = position + block.shape[0]
            if stop > n_use:  # pragma: no cover - guards a malformed file
                raise SchemaError(f"paysim: file has more rows than the {n_use:,} expected")
            X[position:stop] = block
            event_ns[position:stop] = standard[STANDARD_TIME].to_numpy(dtype="datetime64[ns]")
            y_true[position:stop] = standard[STANDARD_LABEL].to_numpy(dtype="int8")
            position = stop
            del standard, chunk, block
            release_memory()
        if position != n_use:  # pragma: no cover - guards a malformed file
            raise SchemaError(f"paysim: read {position:,} rows but expected {n_use:,}")
        warnings = [
            f"duplicate check skipped (streaming loader); {n_use:,} rows kept"
            + (f", stride {stride} over {n_rows:,} lines (dataset.max_rows={max_rows:,})" if stride > 1 else "")
        ]
        report = validate_arrays(event_ns, y_true, spec, n_duplicate_rows=-1, warnings=warnings)
    else:
        frame, report = load_dataset(name, data_dir, download=download)
        features = build_features(frame, name)
        X = features.to_numpy(dtype="float32", copy=True)
        event_ns = frame[STANDARD_TIME].to_numpy(dtype="datetime64[ns]")
        y_true = frame[STANDARD_LABEL].to_numpy(dtype="int8")
        del frame, features

    if max_rows is not None and X.shape[0] > max_rows:  # non-streamed datasets only
        stride = int(np.ceil(X.shape[0] / max_rows))
        X = X[::stride]
        event_ns = event_ns[::stride]
        y_true = y_true[::stride]
        report = validate_arrays(event_ns, y_true, spec, n_duplicate_rows=report.n_duplicate_rows,
                                 warnings=report.warnings)

    if X.shape[1] != len(names):
        raise SchemaError(f"{name}: feature matrix has {X.shape[1]} columns, expected {len(names)}")
    return DesignMatrix(X=X, event_ns=event_ns, y_true=y_true.astype("int64"), feature_names=names, report=report)


def dataset_feature_names(dataset: str) -> tuple[str, ...]:
    try:
        return FEATURES_BY_DATASET[dataset]
    except KeyError as exc:
        raise ValueError(f"no feature definition for dataset '{dataset}'") from exc
