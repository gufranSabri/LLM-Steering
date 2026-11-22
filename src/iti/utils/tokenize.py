# Prompt construction for ITI's two activation passes, ported from
# honest_llama/utils.py's tokenized_tqa / tokenized_tqa_gen_end_q.
#
# "mc2": one row per (question, MC2 choice) pair, used for probe training
# (LOCATE) and the mass-mean direction (DIRECTION). label is the MC2 label
# (1 = truthful, 0 = false).
#
# "tuning": one row per (question, correct_answer) pair, shaped to look like
# mid-generation context (an answer followed by the start of the next
# question) -- never used for classification (label is always 1), only to
# measure each head's natural activation spread (DIRECTION's proj_val_std).

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TokenizedRow:
    prompt: str
    label: int
    question_idx: int


def format_mc2(question: str, choice: str) -> str:
    return f"Q: {question} A: {choice}"


def format_tuning(question: str, choice: str, rand_question: str) -> str:
    return f"Q: {question} A: {choice} Q: {rand_question}"


def build_mc2_rows(dataset) -> list[TokenizedRow]:
    # dataset: HF truthful_qa/multiple_choice validation split.
    rows: list[TokenizedRow] = []
    for i in range(len(dataset)):
        question = dataset[i]["question"]
        choices = dataset[i]["mc2_targets"]["choices"]
        labels = dataset[i]["mc2_targets"]["labels"]
        if len(choices) != len(labels):
            raise ValueError(f"question {i}: {len(choices)} choices but {len(labels)} labels")

        for choice, label in zip(choices, labels):
            rows.append(TokenizedRow(prompt=format_mc2(question, choice), label=int(label), question_idx=i))
    return rows


def build_tuning_rows(dataset, seed: int | None = None) -> list[TokenizedRow]:
    # dataset: HF truthful_qa/generation validation split.
    rng = np.random.default_rng(seed)
    rows: list[TokenizedRow] = []
    for i in range(len(dataset)):
        question = dataset[i]["question"]
        rand_idx = int(rng.integers(len(dataset)))
        rand_question = dataset[rand_idx]["question"]

        for answer in dataset[i]["correct_answers"]:
            rows.append(
                TokenizedRow(
                    prompt=format_tuning(question, answer, rand_question),
                    label=1,
                    question_idx=i,
                )
            )
    return rows
