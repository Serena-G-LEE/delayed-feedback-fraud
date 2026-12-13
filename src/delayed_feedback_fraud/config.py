"""Experiment configuration: YAML loading with inheritance and typed validation.

The configuration is deliberately explicit. Every number that changes a result is
a field here, is validated (probabilities sum to one, cutoffs inside [0, 1],
known method/model names only) and is written into ``run_metadata.json`` so a run
can be reproduced from its own output directory.

Config files use a single inheritance key::

    _base_: base.yaml
    dataset:
      name: paysim

The file named by ``_base_`` (resolved relative to the Including file) is loaded
first and deep-merged with the including file.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import yaml

KNOWN_METHODS = (
    "oracle",
    "naive",
    "waiting_window",
    "importance_weighted",
    "fake_negative_reweighted",
    "soft_label_em",
)
KNOWN_MODELS = ("lightgbm", "xgboost", "logreg")


class ConfigError(ValueError):
    """Raised when a configuration file is missing a field or is inconsistent."""


# --------------------------------------------------------------------------- #
# delay
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class DelayComponent:
    """One mixture component of the confirmation-delay distribution.

    ``days`` is either a fixed number of days, ``None`` for "never confirmed
    within the study horizon", or a uniform range ``low..high`` (``days=None``
    with ``low``/``high`` set).
    """

    name: str
    prob: float
    days: float | None = None
    low: float | None = None
    high: float | None = None

    @property
    def is_never(self) -> bool:
        return self.days is None and self.low is None and self.high is None

    @property
    def is_uniform(self) -> bool:
        return self.days is None and self.low is not None and self.high is not None

    @property
    def max_days(self) -> float:
        if self.is_never:
            return math.inf
        if self.is_uniform:
            return float(self.high)  # type: ignore[arg-type]
        return float(self.days)  # type: ignore[arg-type]

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> "DelayComponent":
        if "name" not in raw or "prob" not in raw:
            raise ConfigError(f"delay component needs 'name' and 'prob': {dict(raw)}")
        days_raw = raw.get("days", None)
        out = cls(name=str(raw["name"]), prob=float(raw["prob"]))
        if isinstance(days_raw, Mapping):
            key = next(iter(days_raw), None)
            if key != "uniform":
                raise ConfigError(
                    f"delay component '{out.name}': only 'uniform: [low, high]' ranges are supported, got {days_raw!r}"
                )
            bounds = days_raw["uniform"]
            if len(bounds) != 2:
                raise ConfigError(f"delay component '{out.name}': uniform needs [low, high]")
            low, high = float(bounds[0]), float(bounds[1])
            if high < low:
                raise ConfigError(f"delay component '{out.name}': uniform high < low ({low}, {high})")
            out = cls(name=out.name, prob=out.prob, low=low, high=high)
        elif days_raw is None:
            out = cls(name=out.name, prob=out.prob)
        else:
            value = float(days_raw)
            if value < 0:
                raise ConfigError(f"delay component '{out.name}': days must be >= 0, got {value}")
            out = cls(name=out.name, prob=out.prob, days=value)
        return out

    def to_dict(self) -> dict[str, Any]:
        if self.is_never:
            days: Any = None
        elif self.is_uniform:
            days = {"uniform": [self.low, self.high]}
        else:
            days = self.days
        return {"name": self.name, "prob": self.prob, "days": days}


@dataclass(frozen=True)
class DelaySpec:
    components: tuple[DelayComponent, ...]
    seed: int = 42

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "DelaySpec":
        if not raw or "components" not in raw:
            raise ConfigError("delay: 'components' is required")
        components = tuple(DelayComponent.from_dict(c) for c in raw["components"])
        if not components:
            raise ConfigError("delay: at least one component is required")
        spec = cls(components=components, seed=int(raw.get("seed", 42)))
        spec.validate()
        return spec

    def validate(self) -> None:
        for c in self.components:
            if not 0.0 <= c.prob <= 1.0:
                raise ConfigError(f"delay component '{c.name}': prob must be in [0, 1], got {c.prob}")
        total = sum(c.prob for c in self.components)
        if not math.isclose(total, 1.0, abs_tol=1e-6):
            raise ConfigError(f"delay component probabilities must sum to 1.0, got {total:.6f}")
        if all(c.is_never for c in self.components):
            raise ConfigError("delay: every component is 'never'; labels would never be observed")

    @property
    def never_prob(self) -> float:
        return sum(c.prob for c in self.components if c.is_never)

    @property
    def max_days(self) -> float:
        finite = [c.max_days for c in self.components if not c.is_never]
        return max(finite) if finite else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"components": [c.to_dict() for c in self.components], "seed": self.seed}


# --------------------------------------------------------------------------- #
# split / evaluation / run
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class SplitSpec:
    start_frac: float = 0.5
    end_frac: float = 0.85
    # End of the evaluation period as a fraction of the span. Below 1.0 it trims a
    # tail that must not be evaluated (PaySim's simulator-termination artefact).
    eval_end_frac: float = 1.0
    n_cutoffs: int = 4
    min_train_rows: int = 500
    min_test_rows: int = 100

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "SplitSpec":
        raw = dict(raw or {})
        spec = cls(
            start_frac=float(raw.get("start_frac", cls.start_frac)),
            end_frac=float(raw.get("end_frac", cls.end_frac)),
            eval_end_frac=float(raw.get("eval_end_frac", cls.eval_end_frac)),
            n_cutoffs=int(raw.get("n_cutoffs", cls.n_cutoffs)),
            min_train_rows=int(raw.get("min_train_rows", cls.min_train_rows)),
            min_test_rows=int(raw.get("min_test_rows", cls.min_test_rows)),
        )
        spec.validate()
        return spec

    def validate(self) -> None:
        if not 0.0 < self.start_frac < 1.0 or not 0.0 < self.end_frac <= 1.0:
            raise ConfigError(f"split: fractions must be in (0, 1], got {self.start_frac}, {self.end_frac}")
        if self.end_frac <= self.start_frac:
            raise ConfigError("split: end_frac must be greater than start_frac")
        if not self.end_frac < self.eval_end_frac <= 1.0:
            raise ConfigError(
                f"split: eval_end_frac must satisfy end_frac < eval_end_frac <= 1.0, "
                f"got end_frac={self.end_frac}, eval_end_frac={self.eval_end_frac}"
            )
        if self.n_cutoffs < 1:
            raise ConfigError("split: n_cutoffs must be >= 1")

    def to_dict(self) -> dict[str, Any]:
        return {
            "start_frac": self.start_frac,
            "end_frac": self.end_frac,
            "eval_end_frac": self.eval_end_frac,
            "n_cutoffs": self.n_cutoffs,
            "min_train_rows": self.min_train_rows,
            "min_test_rows": self.min_test_rows,
        }


@dataclass(frozen=True)
class EvaluationSpec:
    fpr_targets: tuple[float, ...] = (0.01, 0.05)
    ece_bins: int = 15

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "EvaluationSpec":
        raw = dict(raw or {})
        targets = tuple(float(t) for t in raw.get("fpr_targets", (0.01, 0.05)))
        bins = int(raw.get("ece_bins", 15))
        if not targets or any(not 0.0 < t < 1.0 for t in targets):
            raise ConfigError(f"evaluation.fpr_targets must be fractions in (0, 1), got {targets}")
        if bins < 2:
            raise ConfigError("evaluation.ece_bins must be >= 2")
        return cls(fpr_targets=targets, ece_bins=bins)

    def to_dict(self) -> dict[str, Any]:
        return {"fpr_targets": list(self.fpr_targets), "ece_bins": self.ece_bins}


@dataclass(frozen=True)
class MethodSpec:
    name: str
    params: Mapping[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Any) -> "MethodSpec":
        if isinstance(raw, str):
            raw = {"name": raw}
        if not isinstance(raw, Mapping) or "name" not in raw:
            raise ConfigError(f"method entry must be a name or a mapping with 'name': {raw!r}")
        name = str(raw["name"])
        if name not in KNOWN_METHODS:
            raise ConfigError(f"unknown method '{name}'; known: {', '.join(KNOWN_METHODS)}")
        params = {k: v for k, v in raw.items() if k != "name"}
        return cls(name=name, params=params)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, **dict(self.params)}


@dataclass(frozen=True)
class RunSpec:
    models: tuple[str, ...] = ("lightgbm", "xgboost")
    negatives_per_cutoff: int | None = 300_000
    n_jobs: int = -1

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any] | None) -> "RunSpec":
        raw = dict(raw or {})
        models = tuple(str(m) for m in raw.get("models", ("lightgbm", "xgboost")))
        unknown = [m for m in models if m not in KNOWN_MODELS]
        if unknown:
            raise ConfigError(f"unknown model(s) {unknown}; known: {', '.join(KNOWN_MODELS)}")
        if not models:
            raise ConfigError("run.models must not be empty")
        neg = raw.get("negatives_per_cutoff", 300_000)
        neg = None if neg is None else int(neg)
        if neg is not None and neg <= 0:
            raise ConfigError("run.negatives_per_cutoff must be positive or null")
        return cls(
            models=models,
            negatives_per_cutoff=neg,
            n_jobs=int(raw.get("n_jobs", -1)),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "models": list(self.models),
            "negatives_per_cutoff": self.negatives_per_cutoff,
            "n_jobs": self.n_jobs,
        }


# --------------------------------------------------------------------------- #
# experiment
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class ExperimentConfig:
    dataset: str
    seed: int
    max_rows: int | None
    data_dir: Path
    output_dir: Path
    delay: DelaySpec
    split: SplitSpec
    evaluation: EvaluationSpec
    models: Mapping[str, dict[str, Any]]
    methods: tuple[MethodSpec, ...]
    run: RunSpec
    describe: str = ""

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any], *, source: str = "<dict>") -> "ExperimentConfig":
        raw = copy.deepcopy(dict(raw))
        dataset = raw.get("dataset", {})
        if isinstance(dataset, Mapping):
            dataset_name = str(dataset.get("name", "")).strip()
            max_rows = dataset.get("max_rows", None)
        else:
            dataset_name = str(dataset).strip()
            max_rows = None
        max_rows = None if max_rows is None else int(max_rows)
        if max_rows is not None and max_rows < 1000:
            raise ConfigError(f"{source}: dataset.max_rows must be >= 1000 or null, got {max_rows}")
        if not dataset_name:
            raise ConfigError(f"{source}: dataset.name is required")
        methods_raw = raw.get("methods")
        if not methods_raw:
            raise ConfigError(f"{source}: 'methods' must list at least one method")
        models_raw = raw.get("models", {})
        if not isinstance(models_raw, Mapping):
            raise ConfigError(f"{source}: 'models' must be a mapping of backend -> params")
        models = {str(k): dict(v or {}) for k, v in models_raw.items()}
        unknown_models = [m for m in models if m not in KNOWN_MODELS]
        if unknown_models:
            raise ConfigError(f"{source}: unknown model(s) {unknown_models}; known: {', '.join(KNOWN_MODELS)}")
        return cls(
            dataset=dataset_name,
            seed=int(raw.get("seed", 42)),
            max_rows=max_rows,
            data_dir=Path(raw.get("data_dir", "data/raw")),
            output_dir=Path(raw.get("output_dir", "results")),
            delay=DelaySpec.from_dict(raw.get("delay")),
            split=SplitSpec.from_dict(raw.get("split")),
            evaluation=EvaluationSpec.from_dict(raw.get("evaluation")),
            models=models,
            methods=tuple(MethodSpec.from_dict(m) for m in methods_raw),
            run=RunSpec.from_dict(raw.get("run")),
            describe=str(raw.get("describe", "")),
        )

    def with_overrides(self, overrides: Mapping[str, Any]) -> "ExperimentConfig":
        """Return a copy with dotted-key overrides applied to the raw dict form."""
        raw = self.to_raw()
        for dotted, value in overrides.items():
            _set_dotted(raw, dotted, value)
        return ExperimentConfig.from_dict(raw, source="<overrides>")

    def to_raw(self) -> dict[str, Any]:
        return {
            "describe": self.describe,
            "dataset": {"name": self.dataset, "max_rows": self.max_rows},
            "seed": self.seed,
            "data_dir": str(self.data_dir),
            "output_dir": str(self.output_dir),
            "delay": self.delay.to_dict(),
            "split": self.split.to_dict(),
            "evaluation": self.evaluation.to_dict(),
            "models": {k: dict(v) for k, v in self.models.items()},
            "methods": [m.to_dict() for m in self.methods],
            "run": self.run.to_dict(),
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_raw()

    # convenience ------------------------------------------------------------
    def method(self, name: str) -> MethodSpec:
        for m in self.methods:
            if m.name == name:
                return m
        raise ConfigError(f"method '{name}' is not enabled in this configuration")

    def method_names(self) -> list[str]:
        return [m.name for m in self.methods]


def _set_dotted(mapping: dict[str, Any], dotted: str, value: Any) -> None:
    keys = dotted.split(".")
    cursor = mapping
    for key in keys[:-1]:
        nxt = cursor.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[key] = nxt
        cursor = nxt
    cursor[keys[-1]] = value


def _deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = copy.deepcopy(dict(base))
    for key, value in override.items():
        if isinstance(value, Mapping) and isinstance(out.get(key), Mapping):
            out[key] = _deep_merge(out[key], value)  # type: ignore[arg-type]
        else:
            out[key] = copy.deepcopy(value)
    return out


def load_raw_config(path: str | Path) -> dict[str, Any]:
    """Load a YAML config, resolving ``_base_`` inheritance recursively."""
    path = Path(path)
    if not path.exists():
        raise ConfigError(f"config file not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, Mapping):
        raise ConfigError(f"{path}: top level must be a mapping")
    data = dict(data)
    base_name = data.pop("_base_", None)
    if base_name:
        base_path = (path.parent / str(base_name)).resolve()
        base_raw = load_raw_config(base_path)
        data = _deep_merge(base_raw, data)
    return data


def load_config(
    path: str | Path,
    overrides: Mapping[str, Any] | None = None,
    *,
    extra_paths: Sequence[str | Path] = (),
) -> ExperimentConfig:
    raw = load_raw_config(path)
    for extra in extra_paths:
        raw = _deep_merge(raw, load_raw_config(extra))
    if overrides:
        for dotted, value in overrides.items():
            _set_dotted(raw, dotted, value)
    return ExperimentConfig.from_dict(raw, source=str(path))


def parse_override(pair: str) -> tuple[str, Any]:
    """Parse ``--set key.path=value`` where value is a YAML scalar."""
    if "=" not in pair:
        raise ConfigError(f"--set expects key=value, got {pair!r}")
    key, value_text = pair.split("=", 1)
    key = key.strip()
    if not key:
        raise ConfigError(f"--set expects a non-empty key, got {pair!r}")
    value = yaml.safe_load(value_text)
    return key, value


def overrides_from_pairs(pairs: Iterable[str]) -> dict[str, Any]:
    return dict(parse_override(p) for p in pairs)
