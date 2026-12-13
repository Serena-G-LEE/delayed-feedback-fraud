from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from delayed_feedback_fraud.config import (
    ConfigError,
    DelayComponent,
    DelaySpec,
    ExperimentConfig,
    SplitSpec,
    load_config,
    overrides_from_pairs,
)
from delayed_feedback_fraud.data.registry import OPTIONAL_DATASETS, REGISTRY, get_spec
from delayed_feedback_fraud.data.schema import SchemaError, validate_raw_columns, validate_standard_frame


def test_registry_entries_are_complete() -> None:
    for name, spec in REGISTRY.items():
        assert spec.name == name
        assert spec.sha256 and len(spec.sha256) == 64
        assert spec.size_bytes > 0
        assert spec.download_url.startswith("https://")
        assert spec.label_column in spec.required_columns
        assert spec.time_column in spec.required_columns
        assert spec.license
        assert spec.citation


def test_unknown_dataset_message() -> None:
    with pytest.raises(ValueError, match="unknown dataset"):
        get_spec("nope")


def test_optional_datasets_are_documented_as_excluded() -> None:
    assert set(OPTIONAL_DATASETS) == {"baf", "sparkov"}
    for entry in OPTIONAL_DATASETS.values():
        assert entry["status"] == "not automated"
        assert entry["reason"]


def test_validate_standard_frame_accepts_fixture(paysim_frame) -> None:
    report = validate_standard_frame(paysim_frame, get_spec("paysim"))
    assert report.rows == len(paysim_frame)
    assert report.positives == int(paysim_frame["label"].sum())
    assert report.span_days > 0


def test_validate_rejects_unsorted_time(paysim_frame) -> None:
    broken = pd.concat([paysim_frame.iloc[10:], paysim_frame.iloc[:10]], ignore_index=True)
    with pytest.raises(SchemaError, match="not sorted"):
        validate_standard_frame(broken, get_spec("paysim"))


def test_validate_rejects_leaky_column(paysim_frame) -> None:
    leaky = paysim_frame.copy()
    leaky["isFlaggedFraud"] = leaky["label"]
    with pytest.raises(SchemaError, match="leaking"):
        validate_standard_frame(leaky, get_spec("paysim"))


def test_validate_rejects_missing_label_column(paysim_frame) -> None:
    with pytest.raises(SchemaError, match="'label' is missing"):
        validate_standard_frame(paysim_frame.drop(columns=["label"]), get_spec("paysim"))


def test_validate_rejects_non_binary_label(paysim_frame) -> None:
    broken = paysim_frame.copy()
    broken["label"] = broken["label"].astype("int32") + 0
    broken.loc[broken.index[0], "label"] = 2
    with pytest.raises(SchemaError, match="binary"):
        validate_standard_frame(broken, get_spec("paysim"))


def test_validate_rejects_nat(paysim_frame) -> None:
    broken = paysim_frame.copy()
    broken.loc[broken.index[3], "event_time"] = pd.NaT
    with pytest.raises(SchemaError, match="NaT"):
        validate_standard_frame(broken, get_spec("paysim"))


def test_validate_rejects_feature_nan(paysim_frame) -> None:
    broken = paysim_frame.copy()
    broken.loc[broken.index[5], "amount"] = np.nan
    with pytest.raises(SchemaError, match="NaN"):
        validate_standard_frame(broken, get_spec("paysim"), check_features=["amount"])


def test_validate_raw_columns_reports_missing() -> None:
    frame = pd.DataFrame({"step": [1], "amount": [1.0]})
    with pytest.raises(SchemaError, match="missing column"):
        validate_raw_columns(frame, get_spec("paysim"))


def test_delay_spec_probabilities_must_sum_to_one() -> None:
    with pytest.raises(ConfigError, match="sum to 1"):
        DelaySpec.from_dict({"components": [{"name": "a", "prob": 0.5, "days": 0}]})


def test_delay_spec_rejects_negative_days() -> None:
    with pytest.raises(ConfigError, match=">= 0"):
        DelayComponent.from_dict({"name": "a", "prob": 1.0, "days": -1})


def test_delay_spec_rejects_all_never() -> None:
    with pytest.raises(ConfigError, match="never"):
        DelaySpec.from_dict({"components": [{"name": "never", "prob": 1.0, "days": None}]})


def test_delay_spec_roundtrip() -> None:
    spec = DelaySpec.from_dict(
        {
            "components": [
                {"name": "instant", "prob": 0.5, "days": 0},
                {"name": "uniform", "prob": 0.4, "days": {"uniform": [1, 3]}},
                {"name": "never", "prob": 0.1, "days": None},
            ]
        }
    )
    again = DelaySpec.from_dict(spec.to_dict())
    assert again == spec
    assert again.max_days == 3
    assert again.never_prob == pytest.approx(0.1)


def test_split_spec_rejects_bad_fractions() -> None:
    with pytest.raises(ConfigError):
        SplitSpec.from_dict({"start_frac": 0.9, "end_frac": 0.5})


def test_experiment_config_requires_dataset_and_methods(base_config_dict) -> None:
    with pytest.raises(ConfigError, match="dataset.name"):
        ExperimentConfig.from_dict({**base_config_dict, "dataset": {}})
    with pytest.raises(ConfigError, match="methods"):
        ExperimentConfig.from_dict({**base_config_dict, "methods": []})


def test_experiment_config_rejects_unknown_method_and_model(base_config_dict) -> None:
    with pytest.raises(ConfigError, match="unknown method"):
        ExperimentConfig.from_dict({**base_config_dict, "methods": ["magic"]})
    with pytest.raises(ConfigError, match="unknown model"):
        ExperimentConfig.from_dict({**base_config_dict, "models": {"catboost": {}}})


def test_experiment_config_overrides(base_config_dict) -> None:
    cfg = ExperimentConfig.from_dict(base_config_dict)
    changed = cfg.with_overrides(overrides_from_pairs(["split.n_cutoffs=2", "run.models=[logreg]", "seed=3"]))
    assert changed.split.n_cutoffs == 2
    assert changed.run.models == ("logreg",)
    assert changed.seed == 3
    assert cfg.split.n_cutoffs == 3  # original untouched


def test_load_config_with_base_inheritance(tmp_path, base_config_dict) -> None:
    import yaml

    base = tmp_path / "base.yaml"
    base.write_text(yaml.safe_dump(base_config_dict), encoding="utf-8")
    child = tmp_path / "child.yaml"
    child.write_text(
        yaml.safe_dump(
            {"_base_": "base.yaml", "dataset": {"name": "ulb_creditcard"}, "split": {"n_cutoffs": 2}}
        ),
        encoding="utf-8",
    )
    cfg = load_config(child)
    assert cfg.dataset == "ulb_creditcard"
    assert cfg.split.n_cutoffs == 2
    assert cfg.delay.seed == 11  # inherited
    assert cfg.evaluation.ece_bins == 10


def test_load_config_missing_file() -> None:
    with pytest.raises(ConfigError, match="not found"):
        load_config("does/not/exist.yaml")
