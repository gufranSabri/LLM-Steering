# configs/default.yaml <- the method's yaml <- --set, into dataclasses.

from __future__ import annotations

import copy
import types
import typing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

import src.direction.disco
import src.direction.iti
import src.direction.lofit
import src.direction.push_decomp
import src.locate.disco
import src.locate.iti
import src.locate.real
import src.steer.every_token
import src.steer.mixture
import src.steer.new_tokens
import src.steer.student
import src.tune
from src.common import require

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
JUDGE_BACKENDS = ("ollama", "novita", "openai")
EVALS = ("hallucination", "truth_info", "info_lenient")

# What <stage>.method can be. Each module has a Settings dataclass and the stage's function.
LOCATE = {"iti": src.locate.iti, "real": src.locate.real, "disco": src.locate.disco}
DIRECTION = {"iti": src.direction.iti, "lofit": src.direction.lofit, "disco": src.direction.disco, "push_decomp": src.direction.push_decomp}
STEER = {"new_tokens": src.steer.new_tokens, "every_token": src.steer.every_token, "mixture": src.steer.mixture, "student": src.steer.student}
STAGES = {"locate": LOCATE, "direction": DIRECTION, "steer": STEER}
TRAINED = ("lofit", "push_decomp")


@dataclass
class LLMConfig:
    alias: str
    name: str
    released_heads: str = ""


@dataclass
class ProtocolConfig:
    num_fold: int = 2
    val_ratio: float = 0.2
    seed: int = 42
    max_new_tokens: int = 50
    probe_data_fraction: float = 1.0
    judge_backend: str = "novita"
    judge_model: str = "deepseek/deepseek-v4.1-flash"
    evals: list[str] = field(default_factory=lambda: ["hallucination"])

    def validate(self) -> None:
        require(bool(self.evals) and set(self.evals) <= set(EVALS), f"protocol.evals must be a non-empty subset of {EVALS}, got {self.evals!r}")
        require("info_lenient" not in self.evals or "truth_info" in self.evals,
                "protocol.evals: info_lenient needs truth_info (its Truth x Info uses the A.3 Truth labels)")
        require(self.num_fold >= 2, "protocol.num_fold must be >= 2")
        require(0.0 < self.val_ratio < 1.0, "protocol.val_ratio must be in (0, 1)")
        require(self.max_new_tokens >= 1, "protocol.max_new_tokens must be >= 1")
        require(0.0 < self.probe_data_fraction <= 1.0, "protocol.probe_data_fraction must be in (0, 1]")
        require(self.judge_backend in JUDGE_BACKENDS, f"protocol.judge_backend must be one of {JUDGE_BACKENDS}, got {self.judge_backend!r}")


@dataclass
class MethodConfig:
    locate: Any
    direction: Any
    steer: Any
    tune: src.tune.Settings | None = None

    def validate(self) -> None:
        for part in (self.locate, self.direction, self.steer, self.tune):
            if part is not None:
                part.validate()
        k = self.locate.num_heads
        if self.tune is None:
            require(k is not None and k >= 1, "locate.num_heads must be >= 1 (only a tune section picks it for you)")
        else:
            require(k is None and self.steer.alpha == 1.0, "tune picks the number of heads and alpha: leave locate.num_heads and steer.alpha out")
            require(self.steer.method != "student", "tune tries many settings, so it cannot use steer.method=student, which is trained")
            require(self.direction.method not in TRAINED, f"tune tries many head counts, so it cannot use a trained direction ({', '.join(TRAINED)})")


@dataclass
class Config:
    method_name: str
    method: MethodConfig
    llm: LLMConfig
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    runs_root: str = "runs"
    cache_root: str = "cache"

    def to_dict(self) -> dict:
        return asdict(self)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in override.items():
        both = isinstance(out.get(key), dict) and isinstance(val, dict)
        out[key] = _deep_merge(out[key], val) if both else copy.deepcopy(val)
    return out


def parse_set_args(set_args: list[str]) -> dict:
    # ["steer.alpha=20", "protocol.seed=43"] -> {"steer": {"alpha": 20}, "protocol": {"seed": 43}}
    tree: dict = {}
    for item in set_args:
        key, eq, value = item.partition("=")
        require(bool(eq), f"--set {item!r} must be of the form section.key=value")
        *parents, last = key.strip().split(".")
        node = tree
        for part in parents:
            node = node.setdefault(part, {})
        node[last] = yaml.safe_load(value)
    return tree


def _typed(name: str, value: Any, hint: Any) -> Any:
    if isinstance(hint, types.UnionType):
        if value is None:
            return None
        hint = next(a for a in typing.get_args(hint) if a is not types.NoneType)
    kind = typing.get_origin(hint) or hint
    if kind is list and isinstance(value, str):
        value = [x.strip() for x in value.split(",") if x.strip()]
    if kind is float and type(value) in (int, str):
        # yaml reads 1e-3 as text
        try:
            value = float(value)
        except ValueError:
            pass
    require(type(value) is kind, f"{name} must be {kind.__name__}, got {value!r}")
    return value


def _build(name: str, cls, raw: dict):
    hints = typing.get_type_hints(cls)
    unknown = set(raw) - set(hints)
    require(not unknown, f"unknown key(s) in '{name}': {sorted(unknown)}. Valid: {sorted(hints)}")
    return cls(**{key: _typed(f"{name}.{key}", value, hints[key]) for key, value in raw.items()})


def _build_stage(name: str, raw: dict, override: dict):
    options, method = STAGES[name], override.get("method", raw.get("method"))
    require(method in options, f"{name}.method must be one of {sorted(options)}, got {method!r}")
    cls = options[method].Settings
    if method != raw.get("method"):
        # Another method picked with --set: the yaml's settings that it does not have are dropped.
        raw = {k: v for k, v in raw.items() if k in cls.__dataclass_fields__}
    return _build(name, cls, raw | override)


def load_config(path: str | Path, set_args: list[str] | None = None) -> Config:
    raw: dict = {}
    for p in (DEFAULT_CONFIG, Path(path)):
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        raw = _deep_merge(raw, yaml.safe_load(p.read_text()) or {})
    override = parse_set_args(set_args or [])
    stages = {name: _build_stage(name, raw.pop(name, {}), override.pop(name, {})) for name in STAGES}
    raw = _deep_merge(raw, override)

    unknown = set(raw) - {"model", "models", "protocol", "tune", "runs_root", "cache_root"}
    require(not unknown, f"unknown top-level config key(s): {sorted(unknown)}")
    model, models = raw["model"], raw["models"]
    require(isinstance(model, str) and model in models, f"unknown model {model!r}; available in configs/default.yaml: {', '.join(models)}")

    cfg = Config(
        method_name=Path(path).stem,
        method=MethodConfig(**stages, tune=_build("tune", src.tune.Settings, raw["tune"]) if raw.get("tune") else None),
        llm=_build("models", LLMConfig, {"alias": model} | models[model]),
        protocol=_build("protocol", ProtocolConfig, raw["protocol"]),
        runs_root=raw["runs_root"],
        cache_root=raw["cache_root"],
    )
    cfg.protocol.validate()
    cfg.method.validate()
    return cfg
