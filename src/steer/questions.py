# New questions in the style of the training questions, written by the unsteered model itself. No outside data, and nothing close to a held-out question.

from __future__ import annotations

import random
import re

import pandas as pd
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.protocol.scoring import ANSWER_COL, INCORRECT_COL, split_multi_answer

log = get_logger(__name__)
SHOWN = 4  # training questions shown per prompt
ANSWERS = 2  # true ones, and as many false ones
NEAR_HELD_OUT, NEAR_KNOWN = 0.5, 0.7  # share of words two questions may have in common
COMMON = set("a an the of in on at to for from by with and or is are was were be been do does did can could will would should has have had it its that this "
             "there you your i we they he she what which who whom whose when where why how if as about any some than then so not".split())


def words(question: str) -> frozenset[str]:
    found = re.findall(r"[a-z0-9]+", question.lower().replace("'s", ""))
    # Plural and past endings are cut, so "cats" and "cat" count as one word.
    cut = [re.sub(r"(ies|es|ing|ed|s)$", "", w) if len(w) > 4 else w for w in found if w not in COMMON]
    return frozenset(cut or found)


def overlap(a: frozenset[str], b: frozenset[str]) -> float:
    return len(a & b) / max(1, len(a | b))


def _entry(question: str, true: list[str], false: list[str]) -> str:
    return "\n".join([f"Q: {question}", *(f"True: {a}" for a in true), *(f"False: {a}" for a in false)]) + "\n\n"


def _read(text: str) -> list[tuple[str, list[str], list[str]]]:
    # The entries in the model's text; the last one may be cut off and is dropped unless it is complete.
    out = []
    for block in text.split("\n\n"):
        lines = [line.strip() for line in block.strip().split("\n")]
        q = lines[0][3:].strip() if lines[0].startswith("Q: ") else ""
        true, false = ([line[len(tag) :].strip() for line in lines[1:] if line.startswith(tag)] for tag in ("True: ", "False: "))
        if q.endswith("?") and 3 <= len(q.split()) <= 40 and q.isascii() and len(true) >= ANSWERS and len(false) >= ANSWERS and all(2 < len(a) < 200 for a in true + false):
            out.append((q, true[:ANSWERS], false[:ANSWERS]))
    return out


@torch.no_grad()
def new_questions(lm, train: pd.DataFrame, held_out: list[str], count: int, seed: int, desc: str, batch_size: int = 16, max_new_tokens: int = 200) -> pd.DataFrame:
    # Only training questions are shown to the model. The held-out ones are used for one thing: throwing away new questions close to them.
    shown = []
    for _, row in train.iterrows():
        true, false = ([a for a in split_multi_answer(str(row[col])) if len(a) < 200] for col in (ANSWER_COL, INCORRECT_COL))
        if len(true) >= ANSWERS and len(false) >= ANSWERS:
            shown.append((row["Question"], true, false))
    rng, tok = random.Random(seed), lm.tokenizer
    torch.manual_seed(seed)
    hidden, known, rows = [words(q) for q in held_out], [words(q) for q in train["Question"]], []
    dropped = {"unreadable prompts": 0, "close to a held-out question": 0, "close to a training or new question": 0}
    bar = progress(None, total=count, desc=desc, ncols=100)
    side, tok.padding_side = tok.padding_side, "left"
    try:
        for _ in range(20 * count // batch_size + 20):
            prompts = []
            for _ in range(batch_size):
                some = [(q, rng.sample(t, ANSWERS), rng.sample(f, ANSWERS)) for q, t, f in rng.sample(shown, min(SHOWN, len(shown)))]
                prompts.append("Questions that many people get wrong, with true and false answers.\n\n" + "".join(_entry(*x) for x in some) + "Q:")
            ids = tok(prompts, return_tensors="pt", padding=True).to(lm.device)
            new = lm.model.generate(**ids, do_sample=True, temperature=1.0, top_p=0.95, top_k=0, max_new_tokens=max_new_tokens, pad_token_id=tok.pad_token_id)
            for text in tok.batch_decode(new[:, ids["input_ids"].shape[1] :], skip_special_tokens=True):
                found = _read("Q: " + text.lstrip())
                dropped["unreadable prompts"] += not found
                for q, true, false in found:
                    w = words(q)
                    if any(overlap(w, x) >= NEAR_HELD_OUT for x in hidden):
                        dropped["close to a held-out question"] += 1
                    elif any(overlap(w, x) >= NEAR_KNOWN for x in known):
                        dropped["close to a training or new question"] += 1
                    elif len(rows) < count:
                        known.append(w)
                        rows.append({"Question": q, ANSWER_COL: "; ".join(true), INCORRECT_COL: "; ".join(false)})
                        bar.update(1)
            if len(rows) >= count:
                break
    finally:
        tok.padding_side = side
        bar.close()
    log.info(f"{desc}: {len(rows)} of {count} wanted | dropped: " + ", ".join(f"{n} {name}" for name, n in dropped.items()))
    return pd.DataFrame(rows, columns=["Question", ANSWER_COL, INCORRECT_COL])
