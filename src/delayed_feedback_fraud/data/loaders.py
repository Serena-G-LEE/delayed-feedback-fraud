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
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .download import ensure_dataset
from .registry import DatasetSpec, get_spec
from .schema import (
    STANDARD_LABEL,
    STANDARD_TIME,
    SchemaError,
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
def _paysim_standard_frame(raw_path: Path) -> pd.DataFrame:
    spec = get_spec("paysim")
    header = pd.read_csv(raw_path, nrows=0)
    validate_raw_columns(header, spec)

    dtypes: dict[str, Any] = {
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
    # nameOrig is never read: ~6.3 M distinct ids, no usable signal, and it makes
    # group-by operations blow up on small machines. Float32 keeps the 6.36 M-row
    # frame under ~250 MB, which matters because every cutoff slices it again.
    frame = pd.read_csv(raw_path, usecols=list(dtypes), dtype=dtypes)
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


def dataset_feature_names(dataset: str) -> tuple[str, ...]:
    try:
        return FEATURES_BY_DATASET[dataset]
    except KeyError as exc:
        raise ValueError(f"no feature definition for dataset '{dataset}'") from exc
