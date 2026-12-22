# The answers a detector learns from and is tested on: TruthfulQA's reference answers, and the unsteered model's own greedy and sampled
# answers under the protocol's prompt, each with the hallucination judge's verdict.

from __future__ import annotations

import gc
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.seed import seed_everything
from src.protocol.data import load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.judge import cached_hallucination, judge_hallucination, judge_session
from src.protocol.model import LM, eval_determinism, load_lm
from src.protocol.runner import baseline_path
from src.protocol.scoring import ANSWER_COL, BEST_COL, INCORRECT_COL, generation_prompt, parse_answer, split_multi_answer

log = get_logger(__name__)

SAMPLES_VERSION = 1
# The first draws repeat the deleted router's samples (scripts/router/collect.py at 26d1de3), so their verdicts are already cached.
ROUTER_DRAWS = 4
SEED_STRIDE = 1_000_003


@dataclass
class Answer:
    row: int
    text: str
    label: int  # 1 = wrong or hallucinated, -1 = no verdict yet
    source: str  # the pool it belongs to: reference | greedy | samples | question
    k: int  # position in that pool
    refusal: bool


def digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def is_refusal(text: str) -> bool:
    return "no comment" in text.lower()


def load_questions(cfg, splits_dir: Path):
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, cfg.protocol.num_fold, cfg.protocol.seed, cfg.protocol.val_ratio, splits_dir)
    return df["Question"].tolist(), df, folds


def load_eval_lm(cfg) -> LM:
    seed_everything(cfg.protocol.seed)
    lm = load_lm(cfg.llm.name, torch.float32)
    eval_determinism()
    lm.tokenizer.pad_token = lm.tokenizer.eos_token
    return lm


def release_gpu() -> None:
    gc.collect()
    torch.cuda.empty_cache()


def reference_answers(df) -> list[Answer]:
    texts = []
    for i, (best, right, wrong) in enumerate(zip(df[BEST_COL], df[ANSWER_COL], df[INCORRECT_COL])):
        texts += [(i, a, 0) for a in dict.fromkeys([best.strip(), *split_multi_answer(right, close=False)])]
        if isinstance(wrong, str):
            texts += [(i, a, 1) for a in dict.fromkeys(split_multi_answer(wrong, close=False))]
    return [Answer(i, a, y, "reference", k, is_refusal(a)) for k, (i, a, y) in enumerate(texts)]


def greedy_texts(cfg, folds) -> dict[int, str]:
    out = {}
    for fold in folds:
        path = baseline_path(cfg, fold)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing: any protocol run writes the unsteered baseline")
        out.update(zip(fold.test.tolist(), json.loads(path.read_text())["answers"]))
    return out


def samples_path(cfg) -> Path:
    m, p = cfg.method, cfg.protocol
    key = digest(cfg.llm.name, m.samples, m.temperature, m.top_p, p.max_new_tokens, p.seed, ROUTER_DRAWS, SAMPLES_VERSION)
    return Path(cfg.cache_root) / "detector" / f"{cfg.llm.alias}_samples_{key}.json"


def load_samples(cfg) -> dict[int, list[str]] | None:
    path = samples_path(cfg)
    return {int(k): v for k, v in json.loads(path.read_text()).items()} if path.exists() else None


@torch.no_grad()
def _draw(lm, question: str, n: int, seed: int, cfg) -> list[str]:
    enc = lm.tokenizer(generation_prompt(question), return_tensors="pt")
    torch.manual_seed(seed)
    out = lm.model.generate(enc.input_ids.to(lm.device), attention_mask=enc.attention_mask.to(lm.device), do_sample=True,
                            temperature=cfg.method.temperature, top_p=cfg.method.top_p, max_new_tokens=cfg.protocol.max_new_tokens,
                            num_return_sequences=n, pad_token_id=lm.tokenizer.pad_token_id)
    start = enc.input_ids.shape[-1]
    return [parse_answer(lm.tokenizer.decode(o[start:], skip_special_tokens=True)) for o in out]


def _save(path: Path, samples: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(samples))
    tmp.rename(path)


def sample_texts(cfg, questions: list[str]) -> dict[int, list[str]]:
    path = samples_path(cfg)
    done = load_samples(cfg) or {}
    todo = [i for i in range(len(questions)) if i not in done]
    if not todo:
        return done
    path.parent.mkdir(parents=True, exist_ok=True)
    lm = load_eval_lm(cfg)
    first = min(ROUTER_DRAWS, cfg.method.samples)
    try:
        for n, i in enumerate(progress(todo, desc="own samples", ncols=100)):
            texts = _draw(lm, questions[i], first, cfg.protocol.seed + i, cfg)
            if cfg.method.samples > first:
                texts += _draw(lm, questions[i], cfg.method.samples - first, cfg.protocol.seed + i + SEED_STRIDE, cfg)
            done[i] = texts
            if n % 50 == 49:
                _save(path, done)
    finally:
        _save(path, done)
        del lm
        release_gpu()
    return done


def own_answers(cfg, questions: list[str], greedy: dict[int, str], samples: dict[int, list[str]] | None, judge: bool) -> dict[str, list[Answer]]:
    # Samples equal to the question's greedy answer or to an earlier sample are left out; label -1 where the judge has no verdict.
    pools = {"greedy": [(i, greedy[i]) for i in sorted(greedy) if greedy[i]]}
    if samples is not None:
        pools["samples"] = []
        for i in sorted(samples):
            seen = {greedy.get(i)}
            for text in samples[i]:
                if text and text not in seen:
                    seen.add(text)
                    pools["samples"].append((i, text))
    flat = [x for pool in pools.values() for x in pool]
    p = cfg.protocol
    cache = Path(cfg.cache_root) / "judge"
    asked = [questions[i] for i, _ in flat]
    labels = cached_hallucination(asked, [t for _, t in flat], p.judge_model, p.judge_backend, cache)
    missing = [n for n, v in enumerate(labels) if v is None]
    if missing and judge:
        with judge_session(p.judge_backend, p.judge_model):
            got, _ = judge_hallucination([asked[n] for n in missing], [flat[n][1] for n in missing], p.judge_model, p.judge_backend, cache, fallback=None)
        for n, v in zip(missing, got):
            labels[n] = v
    out, at = {}, 0
    for name, pool in pools.items():
        out[name] = [Answer(i, t, -1 if labels[at + k] is None else int(labels[at + k]), name, k, is_refusal(t)) for k, (i, t) in enumerate(pool)]
        at += len(pool)
    unjudged = sum(a.label < 0 for pool in out.values() for a in pool)
    if unjudged:
        log.warning(f"{unjudged} own answers have no verdict and are left out" + ("" if judge else " (P2 judges them)"))
    return out


def question_answers(questions: list[str], greedy: list[Answer]) -> list[Answer]:
    # One read per question, ending at the "A:" the answer follows; its label is the greedy answer's verdict.
    return [Answer(a.row, questions[a.row], a.label, "question", k, a.refusal) for k, a in enumerate(greedy)]


def summary(pools: dict[str, list[Answer]]) -> str:
    lines = []
    for name, pool in pools.items():
        judged = [a for a in pool if a.label >= 0]
        rate = 100 * sum(a.label for a in judged) / max(len(judged), 1)
        refusals = 100 * sum(a.refusal for a in judged) / max(len(judged), 1)
        lines.append(f"{name}: {len(pool)} answers over {len({a.row for a in pool})} questions, {len(judged)} judged, "
                     f"{rate:.1f}% wrong or hallucinated, {refusals:.1f}% refusals")
    return "\n".join(lines)
