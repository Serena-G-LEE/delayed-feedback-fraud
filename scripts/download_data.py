"""Download the datasets this benchmark uses, with digest verification.

Usage (from the repository root, no installation required):

    python scripts/download_data.py --data-dir data/raw
    python scripts/download_data.py --dataset paysim
    python scripts/download_data.py --check          # verify what is already there
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC = REPO_ROOT / "src"
if str(SRC) not in sys.path:  # allow running without `pip install -e .`
    sys.path.insert(0, str(SRC))

from delayed_feedback_fraud.data.download import (  # noqa: E402
    DownloadError,
    download_dataset,
    verify_dataset,
)
from delayed_feedback_fraud.data.registry import REGISTRY, dataset_names, get_spec  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and verify the benchmark datasets.")
    parser.add_argument(
        "--dataset",
        action="append",
        choices=[*dataset_names(), "all"],
        help="dataset to fetch (repeatable); default: all",
    )
    parser.add_argument("--data-dir", default=str(REPO_ROOT / "data" / "raw"), help="destination directory")
    parser.add_argument("--force", action="store_true", help="re-download even if a verified copy exists")
    parser.add_argument("--check", action="store_true", help="only verify existing files, never download")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    names = args.dataset or ["all"]
    targets = dataset_names() if "all" in names else names
    data_dir = Path(args.data_dir)

    failures = 0
    for name in targets:
        spec = get_spec(name)
        path = spec.path_in(data_dir)
        print(f"\n[{name}] {spec.display_name}")
        print(f"  licence: {spec.license}")
        print(f"  source : {spec.download_url}")
        print(f"  target : {path}")
        if args.check:
            ok, message = verify_dataset(path, spec) if path.exists() else (False, f"{path} not found")
            print(f"  {'OK  ' if ok else 'FAIL'} {message}")
            failures += 0 if ok else 1
            continue
        try:
            download_dataset(spec, data_dir, force=args.force)
            ok, message = verify_dataset(path, spec)
            print(f"  {'OK  ' if ok else 'FAIL'} {message}")
            failures += 0 if ok else 1
        except DownloadError as exc:
            print(f"  FAIL {exc}", file=sys.stderr)
            failures += 1

    print()
    if failures:
        print(f"{failures} dataset(s) failed.", file=sys.stderr)
        return 1
    print(f"all requested datasets ready under {data_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
