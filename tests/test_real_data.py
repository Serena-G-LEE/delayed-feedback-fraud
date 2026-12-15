"""Real-data tests: run only when a verified copy of a dataset is present.

These are the checks that would catch a renamed column, a changed mirror or a
silently different row count. They are skipped (not failed) when the data has not
been downloaded, so ``pytest`` stays green on a fresh clone; the full verification
runs them after ``python scripts/download_data.py``.

Each check runs in its **own subprocess** with UTF-8 pipes (the Windows console default
is a locale code page). Loading PaySim allocates ~700 MB and the allocator does not hand
it back, so several such loads in one pytest process fail on a small machine — an
artefact of the test runner, not of the code under test.

Data directory: ``DFF_DATA_DIR`` environment variable, else ``data/raw``.
"""

from __future__ import annotations

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

from delayed_feedback_fraud.data.download import verify_dataset
from delayed_feedback_fraud.data.registry import get_spec

DATA_DIR = Path(os.environ.get("DFF_DATA_DIR", "data/raw"))
REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"


def _require(name: str) -> None:
    spec = get_spec(name)
    path = spec.path_in(DATA_DIR)
    if not path.exists():
        pytest.skip(f"{name} not downloaded ({path}); run scripts/download_data.py")
    ok, message = verify_dataset(path, spec)
    if not ok:  # a corrupted or replaced file is a failure, not a skip
        pytest.fail(f"{name}: {message}")


def _run(body: str) -> str:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env["DFF_DATA_DIR"] = str(DATA_DIR)
    # UTF-8 in both directions: on a Korean Windows console the default is cp949, so a
    # path or message the child prints could otherwise fail to encode or decode here.
    env["PYTHONIOENCODING"] = "utf-8"
    proc = subprocess.run(
        [sys.executable, "-X", "faulthandler", "-c", textwrap.dedent(body)],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        env=env,
        cwd=str(REPO_ROOT),
        timeout=300,
    )
    if proc.returncode != 0:
        pytest.fail(f"isolated check failed (rc={proc.returncode})\n--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}")
    return proc.stdout


@pytest.mark.real_data
def test_paysim_schema_and_counts() -> None:
    _require("paysim")
    out = _run(
        """
        import os, numpy as np
        from delayed_feedback_fraud.data.loaders import load_dataset

        frame, report = load_dataset("paysim", os.environ["DFF_DATA_DIR"])
        assert report.rows == 6_362_620, report.rows
        assert report.positives == 8_213, report.positives
        assert abs(report.span_days - 30.92) < 0.05, report.span_days
        assert "isFlaggedFraud" not in frame.columns
        assert "nameOrig" not in frame.columns
        assert frame["label"].dtype == np.int8
        assert frame["event_time"].is_monotonic_increasing
        assert set(frame["type"].astype(str).unique()) == {
            "CASH_IN", "CASH_OUT", "DEBIT", "PAYMENT", "TRANSFER"}
        fraud_types = set(frame.loc[frame["label"] == 1, "type"].astype(str).unique())
        assert fraud_types <= {"CASH_OUT", "TRANSFER"}, fraud_types
        assert frame["is_merchant"].isin([0, 1]).all()
        print("ok", report.rows)
        """
    )
    assert "ok" in out


@pytest.mark.real_data
def test_paysim_features_are_finite_and_the_artifact_stays_out() -> None:
    _require("paysim")
    _run(
        """
        import os, numpy as np, pandas as pd
        import pandas as pd
        from delayed_feedback_fraud.config import load_config
        from delayed_feedback_fraud.data.loaders import load_design_matrix
        from delayed_feedback_fraud.data.split import make_cutoffs

        design = load_design_matrix("paysim", os.environ["DFF_DATA_DIR"])
        assert design.X.shape == (6_362_620, 14), design.X.shape
        assert design.event_ns.size == 6_362_620
        for i in range(design.X.shape[1]):  # column-wise: a full copy would double peak memory
            assert np.isfinite(design.X[:, i]).all(), design.feature_names[i]
        assert len(design.feature_names) == 14

        events = pd.Series(design.event_ns)
        last_day = design.y_true[design.event_ns >= design.event_ns.max() - np.timedelta64(23, "h")]
        artifact_share = float(last_day.mean())
        assert artifact_share > 0.9, artifact_share
        # the shipped config, not a copy of its numbers
        cfg = load_config("configs/paysim.yaml")
        cutoffs = make_cutoffs(events, cfg.split)
        artifact_start = pd.Timestamp(design.event_ns.max()) - pd.Timedelta(hours=23)
        assert cutoffs[-1].test_end <= artifact_start, (cutoffs[-1].test_end, artifact_start)
        print("ok", artifact_share)
        """
    )


@pytest.mark.real_data
def test_ulb_schema_and_counts() -> None:
    _require("ulb_creditcard")
    out = _run(
        """
        import os, numpy as np
        from delayed_feedback_fraud.data.loaders import build_features, load_dataset

        frame, report = load_dataset("ulb_creditcard", os.environ["DFF_DATA_DIR"])
        assert report.rows == 283_726, report.rows          # 284,807 raw - 1,081 duplicates
        assert report.positives == 473, report.positives
        assert abs(report.span_days - 2.0) < 0.01, report.span_days
        assert frame["event_time"].is_monotonic_increasing
        assert "Class" not in frame.columns
        features = build_features(frame, "ulb_creditcard")
        assert features.shape == (283_726, 31), features.shape
        for column in features.columns:
            values = features[column].to_numpy(copy=False)
            assert np.isfinite(values).all(), column
        assert features["hour_sin"].between(-1, 1).all()
        print("ok", report.rows)
        """
    )
    assert "ok" in out


@pytest.mark.real_data
def test_delay_assignment_is_deterministic_on_real_data() -> None:
    _require("ulb_creditcard")
    _run(
        """
        import os, numpy as np
        from delayed_feedback_fraud.config import DelaySpec
        from delayed_feedback_fraud.data.loaders import load_dataset
        from delayed_feedback_fraud.simulation.stream import assign_delays, observed_labels

        frame, _ = load_dataset("ulb_creditcard", os.environ["DFF_DATA_DIR"])
        spec = DelaySpec.from_dict({"components": [
            {"name": "instant", "prob": 0.5, "days": 0.0},
            {"name": "slow", "prob": 0.4, "days": 1.0},
            {"name": "never", "prob": 0.1, "days": None},
        ], "seed": 1})
        a = assign_delays(frame["event_time"], frame["label"], spec, seed=99)
        b = assign_delays(frame["event_time"], frame["label"], spec, seed=99)
        assert np.array_equal(np.isnan(a.delay_days), np.isnan(b.delay_days))
        cutoff = frame["event_time"].iloc[-1]
        obs_a = observed_labels(frame["label"], a, cutoff)
        obs_b = observed_labels(frame["label"], b, cutoff)
        assert np.array_equal(obs_a, obs_b)
        assert obs_a.sum() <= frame["label"].sum()
        assert np.isnan(a.delay_days[frame["label"].to_numpy() == 0]).sum() == 0
        print("ok", int(obs_a.sum()))
        """
    )
