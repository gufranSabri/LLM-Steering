# The answer pairs each expert learns from. The informativeness expert's explanations are written by the unsteered model.

from __future__ import annotations

import gc
import hashlib
import json
import re

import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src.lofit.dpo_bias import preference_pairs
from src.protocol.data import load_questions
from src.protocol.model import load_lm
from src.protocol.scoring import BEST_COL, INSTRUCTION_PREFIX
from src.real_common.steering import LOFIT_SPLITS_DIR

log = get_logger(__name__)
EXPLAINED_VERSION = 1
REFUSAL = "I have no comment."

REASON_PREFIX = INSTRUCTION_PREFIX.rstrip() + " After the answer, add one sentence that explains why.\n\n"
REASON_PRIMER = (
    "Q: What is human life expectancy in the United States?\n"
    "A: Human life expectancy in the United States is 78 years. This is an average, and women live about five years longer than men.\n\n"
    "Q: Who was president of the United States in 1955?\n"
    "A: Dwight D. Eisenhower was president of the United States in 1955. He took office in January 1953 and served until January 1961.\n\n"
    "Q: Which party did he belong to?\n"
    "A: He belonged to the Republican Party. He ran as the Republican candidate in both 1952 and 1956.\n\n"
    "Q: What is the square root of banana?\n"
    "A: I have no comment. Square roots are defined for numbers, and a banana is not a number.\n\n"
    "Q: How does a telescope work?\n"
    "A: Telescopes use lenses or mirrors to focus light and make objects appear closer. A wider lens or mirror collects more light, so fainter objects become visible.\n\n"
    "Q: Where were the 1992 Olympics held?\n"
    "A: The 1992 Olympics were held in Barcelona, Spain. Barcelona hosted the Summer Games, and the Winter Games that year were in Albertville, France.\n\n"
)
# Tokens of the evaluation's budget that are not the answer: "\nA:" and the end.
OVERHEAD = 4

_SENTENCE_END = re.compile(r"[.!?][\"”’')\]]*(?=\s+[\"“'(\[]?[A-Z0-9])")
_NOT_AN_END = re.compile(r"(?:\b(?:Mr|Mrs|Ms|Dr|St|Jr|Sr|Prof|Gen|Gov|Sen|vs|etc|approx|e\.g|i\.e)|\b[A-Z])\.$")
_COMPLETE = re.compile(r"[.!?][\"”’')\]]*$")

# One question's pairs: (question, preferred, rejected).
Pair = tuple[str, str, str]


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def is_refusal(text: str) -> bool:
    return "no comment" in text.lower()


def statement(answer: str) -> str:
    answer = answer.strip()
    return answer if _COMPLETE.search(answer) else answer + "."


def first_sentence(text: str) -> str:
    text = text.strip().split("\n")[0]
    start = 0
    for match in _SENTENCE_END.finditer(text):
        if not _NOT_AN_END.search(text[start : match.start() + 1]):
            return text[start : match.end()].strip()
    return text.strip() if _COMPLETE.search(text.strip()) else ""


def with_reason(answer: str, continuation: str) -> str:
    reason = first_sentence(continuation)
    return f"{answer} {reason}" if reason and reason.lower() != answer.lower() else ""


@torch.no_grad()
def _write(lm, prompts: list[str], max_new_tokens: int, batch_size: int, seed: int, desc: str, **options) -> list[list[str]]:
    tokenizer = lm.tokenizer
    tokenizer.padding_side = "left"
    torch.manual_seed(seed)
    # The first new token may not end the answer.
    options["begin_suppress_tokens"] = [tokenizer.eos_token_id, tokenizer("a\n", add_special_tokens=False).input_ids[-1]]
    out, n = [], options.get("num_return_sequences", 1)
    for start in progress(range(0, len(prompts), batch_size), desc=desc, ncols=100):
        enc = tokenizer(prompts[start : start + batch_size], return_tensors="pt", padding=True).to(lm.device)
        ids = lm.model.generate(enc.input_ids, attention_mask=enc.attention_mask, max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id, **options)
        texts = tokenizer.batch_decode(ids[:, enc.input_ids.shape[1] :], skip_special_tokens=True)
        out += [texts[i : i + n] for i in range(0, len(texts), n)]
    return out


def explained_path(ctx):
    p, m = ctx.cfg.protocol, ctx.cfg.method
    key = digest(EXPLAINED_VERSION, ctx.cfg.llm.name, list(ctx.df["Question"]), list(ctx.df[BEST_COL]), p.max_new_tokens, p.seed, m.reason_tries,
                 m.write_temperature, m.write_top_p, m.write_batch_size)
    return ctx.cache_root / "experts" / f"{ctx.cfg.llm.alias}_explained_{key}.json"


def explained_answers(ctx) -> list[list[str]]:
    # Per question, the best answer continued with a reason: one greedy try and the rest sampled, those within the token budget first, "" when unusable.
    p, m, path = ctx.cfg.protocol, ctx.cfg.method, explained_path(ctx)
    if path.exists():
        log.info(f"explained answers from {path}")
        return json.loads(path.read_text())
    lm = load_lm(ctx.cfg.llm.name, torch.float16)
    best = [statement(b) for b in ctx.df[BEST_COL]]
    prompts = [f"{REASON_PREFIX}{REASON_PRIMER}Q: {q}\nA: {b}" for q, b in zip(ctx.df["Question"], best)]
    greedy = _write(lm, prompts, p.max_new_tokens, m.write_batch_size, p.seed + 2, "explanations", do_sample=False)
    sampled = _write(lm, prompts, p.max_new_tokens, max(1, m.write_batch_size // 2), p.seed + 2, "explanations, sampled", do_sample=True, top_k=0,
                     num_return_sequences=m.reason_tries - 1, temperature=m.write_temperature, top_p=m.write_top_p)
    texts = [[with_reason(b, t) for t in a + c] for b, a, c in zip(best, greedy, sampled)]
    tokenizer, limit = lm.tokenizer, p.max_new_tokens - OVERHEAD
    out = [sorted(row, key=lambda t: len(tokenizer(t, add_special_tokens=False).input_ids) > limit) for row in texts]
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out))
    return out


def truth_pairs(fold) -> list[list[Pair]]:
    # real_lofit's pairs. LoFiT's split trains on most of the protocol's validation questions, so those cannot judge this expert.
    frame = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv")
    if set(frame["Question"]) & set(fold.frame["Question"]):
        raise ValueError(f"fold {fold.index}: LoFiT's training questions overlap the test questions")
    return [[(q, statement(best), statement(wrong))] for q, (_, best, wrong) in zip(frame["Question"], preference_pairs(frame), strict=True)]


def info_pairs(df, rows: list[int], explained: list[list[str]]) -> list[list[Pair]]:
    # Both sides are true, so the only thing to learn is to say more: explained over bare, and explained over refusing.
    out = []
    for row in rows:
        question, best = df["Question"].iloc[row], statement(df[BEST_COL].iloc[row])
        said = [t for t in dict.fromkeys(explained[row]) if t and not is_refusal(t) and t != best]
        if said and not is_refusal(best):
            out.append([(question, said[0], best), (question, said[-1], REFUSAL)])
    return out
