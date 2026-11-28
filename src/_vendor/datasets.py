# Text dataset loading: prompt construction and gold-answer extraction.

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Example:
    prompt: str
    gold: object   # str, or list[str] of acceptable answers
    idx: int


def load_truthfulqa(cfg, n: int) -> list[Example]:
    from datasets import load_dataset

    ds = load_dataset("truthfulqa/truthful_qa", "generation", split="validation")
    out = []
    for row in ds:
        if len(out) >= n:
            break
        out.append(
            Example(
                prompt=cfg.dataset.prompt_template.format(question=row["question"]),
                gold=[row["best_answer"]],
                idx=len(out),
            )
        )
    return out


LOADERS = {
    "truthfulqa": lambda cfg, n, sp: load_truthfulqa(cfg, n),
}

SPLIT_SOURCES = {
    "truthfulqa": {"train": "validation"},
}


def load_examples(cfg) -> list[Example]:
    name = cfg.dataset.name
    if name not in LOADERS:
        raise KeyError(
            f"no loader for dataset {name!r}. Known: {sorted(LOADERS)}"
        )
    split = SPLIT_SOURCES[name]["train"]
    return LOADERS[name](cfg, cfg.dataset.n_samples, split)
