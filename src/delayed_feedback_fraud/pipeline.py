"""The experiment loop: dataset -> cutoffs -> methods x models -> CSV files.

One pass per cutoff. For each cutoff the training matrix is built once, the delay
curve is estimated once, and every (model, method) cell is then fitted and scored on
the same rows — so a difference between cells is the label treatment, not the data.

Memory is a first-class constraint here: the feature matrix is kept as one float32
array, the raw frame is released before the first fit, and negatives are subsampled
per cutoff (all positives are always kept).
"""

from __future__ import annotations

import subprocess
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from ._memory import release_memory
from .config import ConfigError, ExperimentConfig
from .data.loaders import build_features, load_design_matrix, load_dataset
from .data.registry import DatasetSpec, get_spec
from .data.schema import validate_standard_frame
from .data.split import Cutoff, age_days, make_cutoffs, subsample_train_indices
from .evaluation.drift import feature_drift, summarize_drift
from .evaluation.metrics import evaluate_scores
from .evaluation.report import (
    DRIFT_COLUMNS,
    LABEL_COLUMNS,
    SUMMARY_COLUMNS,
    aggregate,
    ensure_dir,
    format_summary,
    package_versions,
    utc_now,
    write_json,
    write_table,
)
from .methods.base import FitContext, build_method
from .simulation.delay import maturity_age
from .simulation.stream import assign_delays, confirmed_delays, observation_stats, observed_labels

Progress = Callable[[str], None]
_NS_PER_DAY = 24 * 3600 * 1_000_000_000  # one day in nanoseconds


@dataclass
class RunOutput:
    dataset: str
    output_dir: Path
    files: dict[str, Path]
    summary: pd.DataFrame
    aggregate: pd.DataFrame
    label_observation: pd.DataFrame
    drift: pd.DataFrame


def _silent(_: str) -> None:
    return None


def run_experiment(
    cfg: ExperimentConfig,
    *,
    frame: pd.DataFrame | None = None,
    download: bool = False,
    progress: Progress | None = None,
) -> RunOutput:
    progress = progress or _silent
    spec = get_spec(cfg.dataset)
    _validate_combination(cfg)

    started = time.time()
    if frame is None:
        progress(f"loading {cfg.dataset} from {cfg.data_dir} ...")
        design = load_design_matrix(cfg.dataset, cfg.data_dir, max_rows=cfg.max_rows, download=download)
        report = design.report
        X = design.X
        event_ns = design.event_ns
        y_true = design.y_true
        feature_names = design.feature_names
        del design
    else:
        report = validate_standard_frame(frame, spec)
        progress("building feature matrix ...")
        features = build_features(frame, cfg.dataset)
        feature_names = list(features.columns)
        X = features.to_numpy(dtype="float32", copy=False)
        event_ns = frame["event_time"].to_numpy(dtype="datetime64[ns]")
        y_true = frame["label"].to_numpy(dtype="int64")
        del features
        del frame
    progress(report.summary())
    release_memory()

    progress("simulating confirmation delays ...")
    assignment = assign_delays(event_ns, y_true, cfg.delay, seed=cfg.delay.seed)
    delay_summary = assignment.summary()
    progress(
        f"delays: {delay_summary.n:,} positives | never {delay_summary.never:,} | "
        f"median {delay_summary.median_days:.2f} d | max {delay_summary.max_days:.2f} d"
    )

    maturity_days = maturity_age(cfg.delay, 0.99)
    cutoffs = make_cutoffs(event_ns, cfg.split)
    progress(
        f"cutoffs: {len(cutoffs)} at " + ", ".join(str(c.at) for c in cutoffs)
    )

    summary_rows: list[dict[str, Any]] = []
    label_rows: list[dict[str, Any]] = []
    drift_rows: list[dict[str, Any]] = []

    for cutoff in cutoffs:
        window_start = time.time()
        y_obs = observed_labels(y_true, assignment, cutoff.at)
        at_ns = np.datetime64(cutoff.at, "ns")
        train_mask = event_ns < at_ns
        test_idx = np.flatnonzero(
            (event_ns >= np.datetime64(cutoff.at, "ns")) & (event_ns < np.datetime64(cutoff.test_end, "ns"))
        )
        train_idx = np.flatnonzero(train_mask)
        rng = np.random.default_rng(cfg.seed + cutoff.index)
        train_sample = subsample_train_indices(train_idx, y_obs, cfg.run.negatives_per_cutoff, rng)

        # ages only for the rows actually fitted: a 6.4 M-row age vector is 48 MB, and on a
        # constrained host that single allocation is the difference between running and not
        ages_sample = (at_ns - event_ns[train_sample]).astype("int64").astype("float64") / _NS_PER_DAY
        stats = observation_stats(y_true[train_idx], y_obs[train_idx], None, cutoff.at, maturity_days)
        stats = replace(stats, mean_age_days=float(ages_sample.mean()), median_age_days=float(np.median(ages_sample)))
        label_rows.append({"dataset": cfg.dataset, "cutoff_index": cutoff.index, **stats.to_dict()})

        X_train = X[train_sample]
        X_test = X[test_idx]
        y_train_obs = y_obs[train_sample]
        y_train_true = y_true[train_sample]
        ages_train = ages_sample
        delays = confirmed_delays(y_true, assignment, train_mask, cutoff.at)

        psi = feature_drift(X_train, X_test, feature_names)
        drift_rows.append(
            {
                "dataset": cfg.dataset,
                "cutoff_index": cutoff.index,
                "cutoff": str(cutoff.at),
                "train_pos_rate": float(y_true[train_idx].mean()),
                "test_pos_rate": float(y_true[test_idx].mean()),
                "pos_rate_change": float(y_true[test_idx].mean() - y_true[train_idx].mean()),
                **summarize_drift(psi),
            }
        )
        progress(
            f"cutoff {cutoff.index} ({cutoff.at}): train {len(train_sample):,}/{len(train_idx):,} rows, "
            f"test {len(test_idx):,} rows ({int(y_true[test_idx].sum()):,} positives), "
            f"fake negatives {stats.fake_negative_rate:.1%}, PSI max {drift_rows[-1]['psi_max']:.2f}"
        )

        for model_name in cfg.run.models:
            model_params = dict(cfg.models.get(model_name, {}))
            for method_spec in cfg.methods:
                method = build_method(method_spec)
                t0 = time.time()
                ctx = FitContext(
                    X_train=X_train,
                    y_obs=y_train_obs,
                    age_days=ages_train,
                    X_test=X_test,
                    cutoff=str(cutoff.at),
                    model_name=model_name,
                    model_params=model_params,
                    n_jobs=cfg.run.n_jobs,
                    seed=cfg.seed,
                    delay_spec=cfg.delay,
                    delay_cdf=str(method_spec.params.get("delay_cdf", "empirical")),
                    confirmed_delays=delays,
                    method_params=dict(method_spec.params),
                    maturity_days=maturity_days,
                    true_labels=y_train_true if method.uses_true_labels else None,
                )
                output = method.run(ctx)
                scores = output.scores
                metrics = evaluate_scores(
                    y_true[test_idx],
                    scores,
                    fpr_targets=cfg.evaluation.fpr_targets,
                    ece_bins=cfg.evaluation.ece_bins,
                )
                row = {
                    "dataset": cfg.dataset,
                    "model": model_name,
                    "method": method.name,
                    "cutoff_index": cutoff.index,
                    "cutoff": str(cutoff.at),
                    "test_end": str(cutoff.test_end),
                    "n_train": int(len(train_sample)),
                    "n_train_true_pos": int(y_train_true.sum()),
                    "n_train_observed_pos": int(y_train_obs.sum()),
                    "fake_negative_rate": float(stats.fake_negative_rate),
                    "n_test": int(len(test_idx)),
                    "n_pos_test": int(y_true[test_idx].sum()),
                    "fallback": bool(output.meta.get("fallback", False)),
                    "max_weight": output.meta.get("max_weight", np.nan),
                    **metrics,
                }
                summary_rows.append(row)
                release_memory()
                progress(
                    f"    {model_name:<9} {method.name:<24} pr_auc {metrics['pr_auc']:.4f} "
                    f"recall@1%FPR {metrics['recall_at_fpr_1']:.3f} ({time.time() - t0:.1f}s)"
                )
        del X_train, X_test
        release_memory()
        progress(f"cutoff {cutoff.index} done in {time.time() - window_start:.1f}s")

    output_dir = ensure_dir(Path(cfg.output_dir) / cfg.dataset)
    files = {
        "summary_metrics": output_dir / "summary_metrics.csv",
        "aggregate": output_dir / "aggregate.csv",
        "label_observation": output_dir / "label_observation.csv",
        "drift": output_dir / "drift.csv",
        "metadata": output_dir / "run_metadata.json",
    }
    summary = write_table(summary_rows, files["summary_metrics"], SUMMARY_COLUMNS)
    agg = aggregate(summary)
    agg.to_csv(files["aggregate"], index=False, encoding="utf-8", float_format="%.6g")
    label_table = write_table(label_rows, files["label_observation"], LABEL_COLUMNS)
    drift_table = write_table(drift_rows, files["drift"], DRIFT_COLUMNS)
    write_json(
        _metadata(cfg, spec, report, delay_summary.to_dict(), cutoffs, summary, started),
        files["metadata"],
    )

    progress("\n" + format_summary(agg))
    progress(f"\nresults written to {output_dir}")
    return RunOutput(
        dataset=cfg.dataset,
        output_dir=output_dir,
        files=files,
        summary=summary,
        aggregate=agg,
        label_observation=label_table,
        drift=drift_table,
    )


def _validate_combination(cfg: ExperimentConfig) -> None:
    names = cfg.method_names()
    if "soft_label_em" in names and "logreg" in cfg.run.models:
        raise ConfigError(
            "soft_label_em fits fractional targets and logreg cannot; remove logreg from run.models "
            "or from this run (e.g. --models lightgbm,xgboost)"
        )
    if cfg.dataset not in ("paysim", "ulb_creditcard"):
        raise ConfigError(f"no loader for dataset '{cfg.dataset}'")


def _metadata(
    cfg: ExperimentConfig,
    spec: DatasetSpec,
    report: Any,
    delay: dict[str, Any],
    cutoffs: list[Cutoff],
    summary: pd.DataFrame,
    started: float,
) -> dict[str, Any]:
    return {
        "created_utc": utc_now(),
        "runtime_seconds": round(time.time() - started, 1),
        "dataset": {
            "name": spec.name,
            "display_name": spec.display_name,
            "license": spec.license,
            "citation": spec.citation,
            "download_url": spec.download_url,
            "sha256": spec.sha256,
            "validation": report.to_dict(),
        },
        "delay": delay,
        "cutoffs": [c.to_dict() for c in cutoffs],
        "config": cfg.to_dict(),
        "packages": package_versions(),
        "git_commit": _git_commit(),
        "cells": int(len(summary)),
    }


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=5,
            check=False,
        )
        return out.stdout.strip() or None
    except Exception:  # pragma: no cover - git may be absent
        return None
