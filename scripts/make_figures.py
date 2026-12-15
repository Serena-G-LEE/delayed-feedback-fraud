#!/usr/bin/env python
"""Regenerate the README figures from the CSVs written by run_experiment.py.

Reads ``results/<dataset>/aggregate.csv``, ``label_observation.csv`` and
``drift.csv`` and writes three PNGs into ``figures/``. Every number in the plots
comes from those files, so re-running the experiment and this script is enough to
reproduce them; nothing is hand-entered.

    python scripts/make_figures.py
    python scripts/make_figures.py --results results --figures figures --dpi 200

matplotlib is not a runtime dependency of the package. Install it separately
(``pip install matplotlib`` or ``pip install -e ".[figures]"``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

METHODS = [
    "oracle",
    "naive",
    "waiting_window",
    "importance_weighted",
    "fake_negative_reweighted",
    "soft_label_em",
]
METHOD_COLOR = {
    "oracle": "#6b7280",
    "naive": "#111827",
    "waiting_window": "#b45309",
    "importance_weighted": "#1d4ed8",
    "fake_negative_reweighted": "#0f766e",
    "soft_label_em": "#7c3aed",
}
MODELS = [("lightgbm", "LightGBM", "#2563eb"), ("xgboost", "XGBoost", "#ea580c")]
DATASET_LABEL = {
    "paysim": "PaySim (31 d, mobile money)",
    "ulb_creditcard": "ULB credit card (48 h)",
}


def _plt():
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:  # pragma: no cover - depends on the environment
        sys.exit("matplotlib is required: pip install matplotlib (or pip install -e '.[figures]')")
    plt.rcParams.update(
        {
            "figure.dpi": 120,
            "savefig.dpi": 200,
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "grid.linewidth": 0.6,
            "legend.frameon": False,
            "figure.constrained_layout.use": True,
        }
    )
    return plt


def read_results(results_dir: Path, dataset: str) -> dict[str, pd.DataFrame]:
    base = results_dir / dataset
    out = {}
    for name in ("aggregate", "label_observation", "drift", "summary_metrics"):
        path = base / f"{name}.csv"
        if not path.is_file():
            sys.exit(f"missing {path} — run the experiment for '{dataset}' first")
        out[name] = pd.read_csv(path)
    return out


def _method_rows(aggregate: pd.DataFrame, model: str) -> pd.DataFrame:
    part = aggregate[aggregate["model"] == model].set_index("method")
    missing = [m for m in METHODS if m not in part.index]
    if missing:
        sys.exit(f"aggregate.csv has no rows for {model}: {missing}")
    return part.loc[METHODS]


def gap_recovered(part: pd.DataFrame) -> pd.Series:
    """(PR-AUC_method - PR-AUC_naive) / (PR-AUC_oracle - PR-AUC_naive), in %."""
    base = part.loc["naive", "pr_auc_mean"]
    span = part.loc["oracle", "pr_auc_mean"] - base
    return (part["pr_auc_mean"] - base) / span * 100.0


def fig_ulb_pr_auc(plt, ulb: dict[str, pd.DataFrame], path: Path) -> None:
    agg = ulb["aggregate"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.9), width_ratios=[1.4, 1])
    x = list(range(len(METHODS)))
    width = 0.34

    for k, (model, pretty, color) in enumerate(MODELS):
        part = _method_rows(agg, model)
        offset = (k - 0.5) * width
        ax1.errorbar(
            [i + offset for i in x],
            part["pr_auc_mean"],
            yerr=part["pr_auc_std"],
            fmt="o",
            ms=6,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=3,
            label=f"{pretty} (mean ± sd)",
            zorder=3,
        )
        oracle = part.loc["oracle", "pr_auc_mean"]
        ax1.axhline(oracle, color=color, lw=0.9, ls=(0, (4, 3)), alpha=0.65)

    lo = agg["pr_auc_mean"].sub(agg["pr_auc_std"]).min()
    hi = agg["pr_auc_mean"].add(agg["pr_auc_std"]).max()
    ax1.set_ylim(lo - 0.004, hi + 0.004)
    ax1.set_xlim(-0.6, len(METHODS) - 0.4)
    ax1.set_xticks(x)
    ax1.set_xticklabels(METHODS, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("PR-AUC (mean ± sd over 4 cutoffs)")
    ax1.set_title("ULB: the delay costs ranking quality; two corrections recover part of it")
    ax1.legend(title="dotted line = that backend's oracle", title_fontsize=7.5, fontsize=8, loc="lower left")

    all_rec: list[float] = []
    for k, (model, pretty, color) in enumerate(MODELS):
        part = _method_rows(agg, model)
        rec = gap_recovered(part).drop(["oracle", "naive"])
        offset = (k - 0.5) * width
        positions = [list(METHODS).index(m) + offset for m in rec.index]
        ax2.bar(positions, rec.values, width=width, color=color, alpha=0.85, label=pretty)
        all_rec.extend(rec.values.tolist())
        for px, val in zip(positions, rec.values):
            ax2.annotate(
                f"{val:+.0f}",
                (px, val),
                textcoords="offset points",
                xytext=(0, 3 if val >= 0 else -10),
                ha="center",
                fontsize=7,
            )

    ax2.axhline(0, color="#111827", lw=0.9)
    ax2.set_ylim(min(all_rec) - 9, max(all_rec) + 10)
    ax2.set_xticks(range(4))
    ax2.set_xticklabels(["waiting\nwindow", "importance\nweighted", "fake-neg.\nreweighted", "soft-label\nEM"], fontsize=7.5)
    ax2.set_ylabel("share of the oracle gap recovered (%)")
    ax2.set_title("Oracle gap recovered vs naive")
    ax2.legend(fontsize=8, loc="upper left")

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_paysim_calibration(plt, paysim: dict[str, pd.DataFrame], path: Path) -> None:
    agg = paysim["aggregate"]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.9))
    x = range(len(METHODS))
    width = 0.38

    for k, (model, pretty, color) in enumerate(MODELS):
        part = _method_rows(agg, model)
        offset = (k - 0.5) * width
        bars = ax1.bar([i + offset for i in x], part["ece_mean"], width=width, color=color, alpha=0.85, label=pretty)
        ax1.axhline(part.loc["oracle", "ece_mean"], color=color, lw=0.9, ls=(0, (4, 3)), alpha=0.65)
        for bar, val in zip(bars, part["ece_mean"]):
            ax1.annotate(
                f"{val * 1e4:.1f}",
                (bar.get_x() + bar.get_width() / 2, val),
                textcoords="offset points",
                xytext=(0, 3),
                ha="center",
                fontsize=6.5,
            )

    ax1.set_yscale("log")
    ax1.set_ylim(1.0e-5, 2.6e-3)
    ax1.set_xticks(x)
    ax1.set_xticklabels(METHODS, rotation=25, ha="right", fontsize=8)
    ax1.set_ylabel("ECE over 4 cutoffs, log scale (labels ×1e-4)")
    ax1.set_title("PaySim: calibration still feels the delay")
    ax1.legend(title="dotted line = that backend's oracle", title_fontsize=7.5, fontsize=8, loc="upper left", ncol=2)

    for k, (model, pretty, color) in enumerate(MODELS):
        part = _method_rows(agg, model)
        offset = (k - 0.5) * width
        ax2.errorbar(
            [i + offset for i in x],
            part["pr_auc_mean"],
            yerr=part["pr_auc_std"],
            fmt="o",
            ms=6,
            color=color,
            ecolor=color,
            elinewidth=1.1,
            capsize=3,
            label=f"{pretty} (mean ± sd)",
            zorder=3,
        )

    lo = agg["pr_auc_mean"].sub(agg["pr_auc_std"]).min()
    ax2.set_ylim(lo - 0.0012, 1.0008)
    ax2.axhline(1.0, color="#9ca3af", lw=0.8, ls=":")
    ax2.set_xlim(-0.6, len(METHODS) - 0.4)
    ax2.set_xticks(x)
    ax2.set_xticklabels(METHODS, rotation=25, ha="right", fontsize=8)
    ax2.set_ylabel("PR-AUC (mean ± sd over 4 cutoffs)")
    ax2.set_title("…but ranking stays at the ceiling")
    ax2.legend(fontsize=8, loc="lower left")

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def fig_delay_and_drift(plt, data: dict[str, dict[str, pd.DataFrame]], path: Path) -> None:
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(11.4, 3.7))

    styles = {
        "paysim": {"color": "#0f766e", "marker": "o"},
        "ulb_creditcard": {"color": "#7c3aed", "marker": "s"},
    }
    for dataset, frames in data.items():
        obs = frames["label_observation"]
        ax1.plot(
            obs["cutoff_index"],
            obs["fake_negative_rate"] * 100,
            marker=styles[dataset]["marker"],
            color=styles[dataset]["color"],
            lw=1.6,
            ms=5,
            label=f"{DATASET_LABEL[dataset]} — {int(obs['n_true_pos'].iloc[0])}–{int(obs['n_true_pos'].iloc[-1])} train positives",
        )
    ax1.set_xticks(range(4))
    ax1.set_xlabel("cutoff index (expanding training window)")
    ax1.set_ylabel("positives frozen as 0 in training (%)")
    ax1.set_title("Fake negatives by cutoff")
    ax1.set_ylim(0, 29)
    ax1.legend(fontsize=7, loc="lower left")

    drift = data["paysim"]["drift"]
    x = range(len(drift))
    width = 0.38
    ax2.bar([i - width / 2 for i in x], drift["train_pos_rate"] * 100, width=width, color="#94a3b8", label="training window")
    ax2.bar([i + width / 2 for i in x], drift["test_pos_rate"] * 100, width=width, color="#b91c1c", label="evaluation window")
    ax2.set_xticks(list(x))
    ax2.set_xlabel("cutoff index")
    ax2.set_ylabel("fraud rate of the window (%)")
    ax2.set_title(
        "PaySim: the fraud rate drifts, the features do not\n"
        "max PSI per cutoff " + ", ".join(f"{v:.3f}" for v in drift["psi_max"]) + " (0.2 = shift)",
        fontsize=9.5,
    )
    ax2.set_ylim(0, 1.25)
    ax2.legend(fontsize=7.5, loc="upper left")

    drift = data["ulb_creditcard"]["drift"]
    x = range(len(drift))
    ax3.bar(list(x), drift["psi_max"], color="#7c3aed", alpha=0.85, width=0.55)
    for i, row in drift.iterrows():
        ax3.annotate(
            f"{int(row['psi_n_above_0_2'])} of 31\nfeatures > 0.2",
            (i, row["psi_max"]),
            textcoords="offset points",
            xytext=(0, 3),
            ha="center",
            fontsize=6.5,
        )
    ax3.axhline(0.2, color="#111827", lw=0.9, ls=(0, (4, 3)))
    ax3.annotate("PSI 0.2", (2.44, 0.75), fontsize=7, color="#111827")
    ax3.set_xticks(list(x))
    ax3.set_xlabel("cutoff index")
    ax3.set_ylabel("max PSI over features")
    ax3.set_title("ULB: each test window shifts the features", fontsize=9.5)
    ax3.set_ylim(0, 14.2)

    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", default="results", help="directory with <dataset>/ CSVs (default: results)")
    parser.add_argument("--figures", default="figures", help="output directory for the PNGs (default: figures)")
    parser.add_argument("--dpi", type=int, default=200, help="output resolution (default: 200)")
    args = parser.parse_args(argv)

    plt = _plt()
    plt.rcParams["savefig.dpi"] = args.dpi
    results_dir = Path(args.results)
    fig_dir = Path(args.figures)
    fig_dir.mkdir(parents=True, exist_ok=True)

    data = {ds: read_results(results_dir, ds) for ds in ("paysim", "ulb_creditcard")}

    fig_ulb_pr_auc(plt, data["ulb_creditcard"], fig_dir / "fig1_ulb_pr_auc.png")
    fig_paysim_calibration(plt, data["paysim"], fig_dir / "fig2_paysim_calibration.png")
    fig_delay_and_drift(plt, data, fig_dir / "fig3_delay_and_drift.png")

    for ds, frames in data.items():
        agg = frames["aggregate"]
        meta = frames["summary_metrics"]
        print(
            f"{ds:15s} cells={len(meta):3d} rows={agg['n_cutoffs'].iloc[0]} cutoffs "
            f"methods={agg['method'].nunique()} models={agg['model'].nunique()}"
        )
    for name in sorted(p.name for p in fig_dir.glob("fig*.png")):
        print(f"wrote {fig_dir / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
