# Config loading: configs/default.yaml <- configs/<method>.yaml <- --model-config <- --set overrides, into dataclasses.

from __future__ import annotations

import copy
import types
import typing
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = REPO_ROOT / "configs" / "default.yaml"
JUDGE_BACKENDS = ("ollama", "novita", "openai")
EVALS = ("hallucination", "truth_info", "info_lenient")


@dataclass
class LLMConfig:
    name: str = "Qwen/Qwen2.5-7B-Instruct"
    alias: str = "qwen2.5_7b_instruct"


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
        unknown = set(self.evals) - set(EVALS)
        if unknown or not self.evals:
            raise ValueError(f"protocol.evals must be a non-empty subset of {EVALS}, got {self.evals!r}")
        if "info_lenient" in self.evals and "truth_info" not in self.evals:
            raise ValueError("protocol.evals: info_lenient needs truth_info (its Truth x Info uses the A.3 Truth labels)")
        if self.num_fold < 2:
            raise ValueError("protocol.num_fold must be >= 2")
        if not 0.0 < self.val_ratio < 1.0:
            raise ValueError("protocol.val_ratio must be in (0, 1)")
        if self.max_new_tokens < 1:
            raise ValueError("protocol.max_new_tokens must be >= 1")
        if not 0.0 < self.probe_data_fraction <= 1.0:
            raise ValueError("protocol.probe_data_fraction must be in (0, 1]")
        if self.judge_backend not in JUDGE_BACKENDS:
            raise ValueError(f"protocol.judge_backend must be one of {JUDGE_BACKENDS}, got {self.judge_backend!r}")


@dataclass
class Config:
    method_name: str
    method: Any
    llm: LLMConfig = field(default_factory=LLMConfig)
    protocol: ProtocolConfig = field(default_factory=ProtocolConfig)
    runs_root: str = "runs"
    cache_root: str = "cache"

    def to_dict(self) -> dict:
        return asdict(self)


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def parse_set_args(set_args: list[str]) -> dict:
    # ["iti.alpha=20", "protocol.seed=43"] -> {"iti": {"alpha": "20"}, "protocol": {"seed": "43"}}
    tree: dict = {}
    for item in set_args:
        if "=" not in item:
            raise ValueError(f"--set {item!r} must be of the form section.key=value")
        dotted_key, _, value = item.partition("=")
        parts = dotted_key.strip().split(".")
        node = tree
        for part in parts[:-1]:
            node = node.setdefault(part, {})
        node[parts[-1]] = value.strip()
    return tree


def _coerce_value(raw: str, field_type) -> Any:
    if isinstance(field_type, types.UnionType):
        args = [a for a in typing.get_args(field_type) if a is not type(None)]
        if len(args) == 1:
            field_type = args[0]
    if field_type is bool:
        lowered = raw.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        raise ValueError(f"cannot parse {raw!r} as bool")
    if field_type in (int, float, str):
        return field_type(raw)
    if typing.get_origin(field_type) is list:
        return [x.strip() for x in raw.split(",") if x.strip()]
    return raw


def coerce_overrides(tree: dict, section_classes: dict) -> dict:
    out: dict = {}
    for section_name, section_val in tree.items():
        cls = section_classes.get(section_name)
        if cls is None or not isinstance(section_val, dict):
            out[section_name] = section_val
            continue
        hints = typing.get_type_hints(cls)
        coerced = {}
        for key, val in section_val.items():
            if key not in hints:
                raise ValueError(f"--set: unknown key {section_name}.{key!r}. Valid: {sorted(hints)}")
            coerced[key] = _coerce_value(val, hints[key]) if isinstance(val, str) else val
        out[section_name] = coerced
    return out


def _build_section(name: str, cls, raw: dict):
    section = raw.get(name) or {}
    if not isinstance(section, dict):
        raise ValueError(f"config section '{name}' must be a mapping")
    unknown = set(section) - set(cls.__dataclass_fields__)
    if unknown:
        raise ValueError(f"unknown key(s) in '{name}': {sorted(unknown)}. Valid: {sorted(cls.__dataclass_fields__)}")
    return cls(**section)


def load_config(method_name: str, method_cls, path: str | Path, model_config: str | Path | None = None,
                set_args: list[str] | None = None) -> Config:
    raw: dict = {}
    for p in (DEFAULT_CONFIG, path, model_config):
        if p is None:
            continue
        p = Path(p)
        if not p.exists():
            raise FileNotFoundError(f"config not found: {p}")
        with open(p) as f:
            raw = _deep_merge(raw, yaml.safe_load(f) or {})
    sections = {"llm": LLMConfig, "protocol": ProtocolConfig, method_name: method_cls}
    if set_args:
        raw = _deep_merge(raw, coerce_overrides(parse_set_args(set_args), sections))

    unknown_top = set(raw) - set(sections) - {"runs_root", "cache_root"}
    if unknown_top:
        raise ValueError(f"unknown top-level config key(s): {sorted(unknown_top)}")

    cfg = Config(
        method_name=method_name,
        method=_build_section(method_name, method_cls, raw),
        llm=_build_section("llm", LLMConfig, raw),
        protocol=_build_section("protocol", ProtocolConfig, raw),
        runs_root=raw.get("runs_root", "runs"),
        cache_root=raw.get("cache_root", "cache"),
    )
    cfg.protocol.validate()
    cfg.method.validate()
    return cfg
