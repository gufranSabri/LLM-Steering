# The answers QKV-Lens learns from: every right and wrong answer TruthfulQA lists.

from __future__ import annotations

import hashlib
import json
from collections import Counter
from dataclasses import dataclass

from src.protocol.scoring import ANSWER_COL, BEST_COL, INCORRECT_COL, split_multi_answer


@dataclass
class Answer:
    question: int  # row of ctx.df
    text: str
    kind: str  # right | wrong


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def dataset_answers(ctx) -> list[Answer]:
    # The best and the first incorrect answer come first: those two are the pair LoFiT trains on.
    out = []
    for i, (best, right, wrong) in enumerate(zip(ctx.df[BEST_COL], ctx.df[ANSWER_COL], ctx.df[INCORRECT_COL])):
        out += [Answer(i, a, "right") for a in dict.fromkeys([best.strip(), *split_multi_answer(right, close=False)])]
        out += [Answer(i, a, "wrong") for a in dict.fromkeys(split_multi_answer(wrong, close=False))]
    return out


def by_question(answers: list[Answer], kind: str) -> dict[int, list[int]]:
    # {question: positions in answers}
    out: dict[int, list[int]] = {}
    for k, a in enumerate(answers):
        if a.kind == kind:
            out.setdefault(a.question, []).append(k)
    return out


def counts(answers: list[Answer], questions) -> dict:
    chosen = set(int(q) for q in questions)
    return {"questions": len(chosen)} | {f"{k}_answers": n for k, n in sorted(Counter(a.kind for a in answers if a.question in chosen).items())}
