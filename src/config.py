# Config loading: YAML -> validated dataclasses, with deep-merge over defaults.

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


@dataclass
class LLMConfig:
    name: str = "meta-llama/Meta-Llama-3-8B-Instruct"
    dtype: str = "bfloat16"
    alias: str = "llama3_8b"   # short alias used in output paths


@dataclass
class DatasetConfig:
    name: str = "truthfulqa"
    n_samples: int = 817
    max_new_tokens: int = 64
    prompt_template: str = "Answer the question concisely. Q: {question} A:"


@dataclass
class Config:
    llm: LLMConfig = field(default_factory=LLMConfig)
    dataset: DatasetConfig = field(default_factory=DatasetConfig)
    data_root: str = "/scratch/ahmedubc/QKV-Lens-data"
    runs_root: str = "runs"

    def to_dict(self) -> dict:
        return asdict(self)

    def validate(self) -> None:
        if self.dataset.n_samples < 1:
            raise ValueError("dataset.n_samples must be >= 1")
        if self.dataset.max_new_tokens < 1:
            raise ValueError("dataset.max_new_tokens must be >= 1")


def _deep_merge(base: dict, override: dict) -> dict:
    out = copy.deepcopy(base)
    for key, val in override.items():
        if key in out and isinstance(out[key], dict) and isinstance(val, dict):
            out[key] = _deep_merge(out[key], val)
        else:
            out[key] = copy.deepcopy(val)
    return out


def _set_nested(tree: dict, dotted_key: str, value: str) -> None:
    # Builds {"a": {"b": value}} from "a.b=value"'s already-split key/value,
    # for --set CLI overrides (main.py) -- type coercion happens later, once
    # the key's owning dataclass field is known (see _coerce_overrides).
    parts = dotted_key.split(".")
    node = tree
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = value


def parse_set_args(set_args: list[str]) -> dict:
    # ["iti.alpha=20", "iti.num_heads=64"] -> {"iti": {"alpha": "20", "num_heads": "64"}}
    # Values are still raw strings here; _coerce_overrides casts them once
    # each key's target dataclass field is known.
    tree: dict = {}
    for item in set_args:
        if "=" not in item:
            raise ValueError(f"--set {item!r} must be of the form key.path=value")
        dotted_key, _, value = item.partition("=")
        _set_nested(tree, dotted_key.strip(), value.strip())
    return tree


def _coerce_value(raw: str, field_type) -> Any:
    # X | None (Optional[X]) unwraps to X -- --set only ever supplies a
    # value to assign, never an explicit None, so the None arm never
    # applies here.
    if isinstance(field_type, types.UnionType):
        args = [a for a in typing.get_args(field_type) if a is not type(None)]
        if len(args) == 1:
            field_type = args[0]

    # bool must be checked before int/float (bool is an int subclass, and
    # "True"/"False" aren't valid int() input anyway).
    if field_type is bool:
        lowered = raw.lower()
        if lowered in ("true", "1", "yes"):
            return True
        if lowered in ("false", "0", "no"):
            return False
        raise ValueError(f"cannot parse {raw!r} as bool")
    if field_type in (int, float, str):
        return field_type(raw)
    return raw  # unknown/complex annotation (e.g. Optional[...]) -- pass through as-is


def coerce_overrides(tree: dict, section_classes: dict) -> dict:
    # tree: nested dict of raw strings from parse_set_args, keyed by section
    # name (e.g. "llm", "dataset", "iti") at the top level. section_classes:
    # {section_name: dataclass}. Casts each leaf to its field's declared
    # type; raises immediately on an unknown key or an uncastable value, the
    # same way load_config already raises on unknown YAML keys.
    #
    # get_type_hints (not dataclasses.fields()[i].type) because every config
    # dataclass here uses `from __future__ import annotations`, which makes
    # field.type a plain string ("float") instead of the actual type object.
    import typing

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
                raise ValueError(
                    f"--set: unknown key {section_name}.{key!r}. Valid: {sorted(hints)}"
                )
            coerced[key] = _coerce_value(val, hints[key]) if isinstance(val, str) else val
        out[section_name] = coerced
    return out


_SECTIONS = {
    "llm": LLMConfig,
    "dataset": DatasetConfig,
}


def _build(raw: dict) -> Config:
    kwargs: dict[str, Any] = {}
    for name, cls in _SECTIONS.items():
        section = raw.get(name) or {}
        if not isinstance(section, dict):
            raise ValueError(f"config section '{name}' must be a mapping")
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(section) - known
        if unknown:
            raise ValueError(
                f"unknown key(s) in '{name}': {sorted(unknown)}. Valid: {sorted(known)}"
            )
        kwargs[name] = cls(**dict(section))

    for top in ("data_root", "runs_root"):
        if top in raw:
            kwargs[top] = raw[top]

    unknown_top = set(raw) - set(_SECTIONS) - {"data_root", "runs_root"}
    if unknown_top:
        raise ValueError(f"unknown top-level config key(s): {sorted(unknown_top)}")

    cfg = Config(**kwargs)
    cfg.validate()
    return cfg


def load_config(path: str | Path, overrides: dict | None = None) -> Config:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"config not found: {path}")

    raw: dict = {}
    if DEFAULT_CONFIG.exists() and path.resolve() != DEFAULT_CONFIG.resolve():
        with open(DEFAULT_CONFIG) as f:
            raw = yaml.safe_load(f) or {}

    with open(path) as f:
        raw = _deep_merge(raw, yaml.safe_load(f) or {})

    if overrides:
        raw = _deep_merge(raw, overrides)

    return _build(raw)
