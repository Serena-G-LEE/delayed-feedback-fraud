from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.data.loaders import (
    FEATURES_BY_DATASET,
    _paysim_standard_frame,
    _ulb_standard_frame,
    build_features,
    dataset_feature_names,
    read_openml_arff,
)
from delayed_feedback_fraud.data.registry import get_spec
from delayed_feedback_fraud.data.schema import SchemaError, validate_standard_frame
from tests.conftest import make_paysim_raw, make_ulb_raw


def test_paysim_loader_drops_leaky_column_and_builds_standard_columns(tmp_path) -> None:
    raw = make_paysim_raw(n=500)
    path = tmp_path / "paysim.csv"
    raw.to_csv(path, index=False)

    frame = _paysim_standard_frame(path)
    assert "isFlaggedFraud" not in frame.columns
    assert "nameOrig" not in frame.columns
    assert "nameDest" not in frame.columns
    assert "step" not in frame.columns
    assert frame["label"].dtype == np.int8
    assert str(frame["event_time"].dtype).startswith("datetime64")
    assert frame["event_time"].is_monotonic_increasing
    report = validate_standard_frame(frame, get_spec("paysim"))
    assert report.rows == 500


def test_paysim_loader_rejects_missing_column(tmp_path) -> None:
    raw = make_paysim_raw(n=50).drop(columns=["newbalanceDest"])
    path = tmp_path / "paysim.csv"
    raw.to_csv(path, index=False)
    with pytest.raises(SchemaError, match="missing column"):
        _paysim_standard_frame(path)


def test_ulb_loader_parses_arff(tmp_path) -> None:
    raw = make_ulb_raw(n=300)
    header = ["@relation creditcard"]
    header += [f"@attribute {c} numeric" for c in raw.columns if c != "Class"]
    header += ["@attribute Class {'0','1'}", "@data"]
    lines = header + [",".join(str(v) for v in row) for row in raw.itertuples(index=False)]
    path = tmp_path / "creditcard.arff"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    frame = _ulb_standard_frame(path)
    assert frame["label"].dtype == np.int8
    assert set(np.unique(frame["label"])) <= {0, 1}
    assert frame["event_time"].is_monotonic_increasing
    assert "Class" not in frame.columns
    validate_standard_frame(frame, get_spec("ulb_creditcard"))


def test_ulb_loader_drops_exact_duplicates(tmp_path) -> None:
    raw = make_ulb_raw(n=200, seed=9)
    doubled = pd.concat([raw, raw.iloc[:20]], ignore_index=True)
    header = ["@relation creditcard"]
    header += [f"@attribute {c} numeric" for c in doubled.columns if c != "Class"]
    header += ["@attribute Class {'0','1'}", "@data"]
    lines = header + [",".join(str(v) for v in row) for row in doubled.itertuples(index=False)]
    path = tmp_path / "creditcard.arff"
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    frame = _ulb_standard_frame(path)
    assert len(frame) == len(raw)
    assert not frame.duplicated().any()


def test_arff_reader_rejects_unknown_nominal_value(tmp_path) -> None:
    text = "@relation x\n@attribute a numeric\n@attribute Class {'0','1'}\n@data\n1,2\n"
    path = tmp_path / "bad.arff"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="nominal set"):
        read_openml_arff(path)


def test_arff_reader_requires_data_marker(tmp_path) -> None:
    path = tmp_path / "no_data.arff"
    path.write_text("@relation x\n@attribute a numeric\n", encoding="utf-8")
    with pytest.raises(ValueError, match="@data"):
        read_openml_arff(path)


def test_paysim_features_have_fixed_names_and_are_finite(paysim_frame: pd.DataFrame) -> None:
    features = build_features(paysim_frame, "paysim")
    assert list(features.columns) == list(FEATURES_BY_DATASET["paysim"])
    assert features.shape[0] == len(paysim_frame)
    assert np.isfinite(features.to_numpy()).all()
    assert features.dtypes.apply(lambda d: d == np.float32).all()


def test_ulb_features_have_fixed_names_and_are_finite(ulb_frame: pd.DataFrame) -> None:
    features = build_features(ulb_frame, "ulb_creditcard")
    assert list(features.columns) == list(FEATURES_BY_DATASET["ulb_creditcard"])
    assert np.isfinite(features.to_numpy()).all()
    assert features["hour_sin"].between(-1, 1).all()


def test_build_features_rejects_unknown_dataset(paysim_frame: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="no feature builder"):
        build_features(paysim_frame, "mystery")


def test_feature_names_lookup() -> None:
    assert dataset_feature_names("paysim") == FEATURES_BY_DATASET["paysim"]
    with pytest.raises(ValueError):
        dataset_feature_names("mystery")
