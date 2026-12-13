"""Command line front end.

    python run_experiment.py --config configs/paysim.yaml
    python run_experiment.py --config configs/smoke.yaml --quiet
    python run_experiment.py --config configs/ulb.yaml --models lightgbm --methods oracle,naive
    python run_experiment.py --check-data

Exit codes: 0 success, 2 configuration/data problem (message printed, no traceback),
1 unexpected error.
"""

from __future__ import annotations

import argparse
import sys
import traceback
from pathlib import Path
from typing import Sequence

from .config import ConfigError, ExperimentConfig, load_config, overrides_from_pairs
from .data.download import DownloadError, verify_dataset
from .data.registry import REGISTRY, dataset_names, get_spec
from .data.schema import SchemaError
from .models.wrappers import ModelError
from .methods.base import MethodError
from .pipeline import run_experiment

_REPO_ROOT = Path(__file__).resolve().parents[2]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_experiment.py",
        description="Delayed-label (label delay) fraud benchmark: temporal cutoffs x label treatments x models.",
    )
    parser.add_argument("--config", help="experiment YAML (see configs/)")
    parser.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                        help="override a config value, e.g. --set split.n_cutoffs=2 (repeatable)")
    parser.add_argument("--models", help="comma-separated backends to run, e.g. lightgbm,xgboost")
    parser.add_argument("--methods", help="comma-separated methods to run (must be enabled in the config)")
    parser.add_argument("--cutoffs", type=int, help="override split.n_cutoffs")
    parser.add_argument("--data-dir", help="directory holding the downloaded datasets")
    parser.add_argument("--output-dir", help="directory for result files")
    parser.add_argument("--seed", type=int, help="override the global seed")
    parser.add_argument("--download", action="store_true", help="download missing datasets first")
    parser.add_argument("--check-data", action="store_true", help="verify downloaded datasets and exit")
    parser.add_argument("--quiet", action="store_true", help="only print the final summary")
    return parser


def _restrict(cfg: ExperimentConfig, wanted: str) -> ExperimentConfig:
    names = [m.strip() for m in wanted.split(",") if m.strip()]
    available = {m.name: m for m in cfg.methods}
    missing = [n for n in names if n not in available]
    if missing:
        raise ConfigError(
            f"method(s) {missing} are not enabled in the config; enabled: {sorted(available)}"
        )
    return cfg.with_overrides({"methods": [available[n].to_dict() for n in names]})


def _apply_cli_options(cfg: ExperimentConfig, args: argparse.Namespace) -> ExperimentConfig:
    overrides: dict[str, object] = dict(overrides_from_pairs(args.overrides))
    if args.models:
        overrides["run.models"] = [m.strip() for m in args.models.split(",") if m.strip()]
    if args.cutoffs is not None:
        overrides["split.n_cutoffs"] = args.cutoffs
    if args.data_dir:
        overrides["data_dir"] = args.data_dir
    if args.output_dir:
        overrides["output_dir"] = args.output_dir
    if args.seed is not None:
        overrides["seed"] = args.seed
    if overrides:
        cfg = cfg.with_overrides(overrides)
    if args.methods:
        cfg = _restrict(cfg, args.methods)
    return cfg


def check_data(data_dir: str | Path) -> int:
    failures = 0
    for name in dataset_names():
        spec = get_spec(name)
        path = spec.path_in(data_dir)
        if not path.exists():
            print(f"{name:16} MISSING   {path}")
            failures += 1
            continue
        ok, message = verify_dataset(path, spec)
        print(f"{name:16} {'OK' if ok else 'FAIL':8}  {message}")
        failures += 0 if ok else 1
    return 0 if failures == 0 else 2


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.check_data:
        data_dir = args.data_dir or str(_REPO_ROOT / "data" / "raw")
        return check_data(data_dir)
    if not args.config:
        parser.error("--config is required (or use --check-data)")

    progress = (lambda message: None) if args.quiet else (lambda message: print(message, flush=True))
    try:
        cfg = _apply_cli_options(load_config(args.config), args)
        progress(
            f"experiment: {cfg.dataset} | models {', '.join(cfg.run.models)} | "
            f"methods {', '.join(cfg.method_names())} | cutoffs {cfg.split.n_cutoffs}"
        )
        output = run_experiment(cfg, download=args.download, progress=progress)
    except (ConfigError, DownloadError, SchemaError, MethodError, ModelError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        print(
            "\nhint: check `--check-data`, then `python scripts/download_data.py --dataset <name>`",
            file=sys.stderr,
        )
        return 2
    except KeyboardInterrupt:  # pragma: no cover
        print("interrupted", file=sys.stderr)
        return 130
    except Exception:  # pragma: no cover - unexpected: show the traceback
        traceback.print_exc()
        return 1

    if args.quiet:
        print(output.aggregate.to_string(index=False))
    print(f"\nfiles:")
    for label, path in output.files.items():
        print(f"  {label:18} {path}")
    return 0
