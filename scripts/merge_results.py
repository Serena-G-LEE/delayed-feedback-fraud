"""Merge result directories produced by separate runs of the same configuration.

A full matrix can be split across invocations (``--models lightgbm`` in one process,
``--models xgboost`` in another, or one method group at a time) when a machine cannot
hold or finish the whole run. This script concatenates the per-cell tables, drops
duplicate cells, and rewrites ``summary_metrics.csv`` and ``aggregate.csv`` in one
output directory.

    python scripts/merge_results.py --dataset paysim \
        --inputs results/chunks/paysim_lgbm_a results/chunks/paysim_xgb_b \
        --out results/paysim
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from delayed_feedback_fraud.evaluation.report import SUMMARY_COLUMNS, aggregate  # noqa: E402

KEY = ["dataset", "model", "method", "cutoff_index"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge per-cell results from several run directories.")
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--inputs", nargs="+", required=True, help="run directories (each holds <dataset>/summary_metrics.csv)")
    parser.add_argument("--out", required=True, help="output directory for the merged tables")
    args = parser.parse_args(argv)

    frames = []
    for run_dir in args.inputs:
        path = Path(run_dir) / args.dataset / "summary_metrics.csv"
        if not path.exists():
            print(f"missing: {path}", file=sys.stderr)
            return 2
        frames.append(pd.read_csv(path))
    merged = pd.concat(frames, ignore_index=True)
    duplicated = merged.duplicated(subset=KEY).sum()
    merged = merged.drop_duplicates(subset=KEY).sort_values(["model", "method", "cutoff_index"]).reset_index(drop=True)
    for column in SUMMARY_COLUMNS:
        if column not in merged.columns:
            merged[column] = pd.NA
    merged = merged.loc[:, list(SUMMARY_COLUMNS)]

    out = Path(args.out) / args.dataset
    out.mkdir(parents=True, exist_ok=True)
    merged.to_csv(out / "summary_metrics.csv", index=False, encoding="utf-8", float_format="%.6g")
    aggregate(merged).to_csv(out / "aggregate.csv", index=False, encoding="utf-8", float_format="%.6g")
    print(f"merged {len(frames)} run(s) -> {len(merged)} cells ({duplicated} duplicate cells dropped)")
    print(f"wrote {out / 'summary_metrics.csv'}")
    print(f"wrote {out / 'aggregate.csv'}")

    # These tables describe the cutoff grid, not a model cell: identical in every run
    # of the same configuration, so the first input's copy is checked and reused.
    for name in ("label_observation.csv", "drift.csv"):
        sources = [Path(run_dir) / args.dataset / name for run_dir in args.inputs]
        first = sources[0]
        if not first.exists():
            print(f"note: {first} not found, skipped")
            continue
        reference = first.read_text(encoding="utf-8")
        for other in sources[1:]:
            if other.exists() and other.read_text(encoding="utf-8") != reference:
                print(f"warning: {other} differs from {first}; keeping {first.name} from the first input", file=sys.stderr)
        (out / name).write_text(reference, encoding="utf-8")
        print(f"wrote {out / name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
