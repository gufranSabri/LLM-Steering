# Learns when and where to push: one push for the opening words and one for the rest, and a mask over every head's queries, keys and values.

from __future__ import annotations

import torch

from src._vendor.logger import get_logger
from src.detector.data import digest, is_refusal
from src.lofit.dpo_bias import preference_pairs, tokenize_pair
from src.phased.push import phased
from src.phased.train import learn_mask, train_push
from src.protocol.data import load_questions
from src.protocol.runner import Steering, run_method
from src.protocol.scoring import generation_prompt
from src.real_common.locate import ensure_rankings, get_vq_top_heads
from src.real_common.steering import LOFIT_SPLITS_DIR

log = get_logger(__name__)
VERSION = 1
PHASES = ("opening", "rest")
REFUSAL = "I have no comment"
# "\nA:", which the evaluation puts between the question and the answer.
ANSWER_PREFIX = 3


def training_pairs(ctx, fold) -> list[tuple[str, str, str]]:
    frame = load_questions(LOFIT_SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv")
    if set(frame["Question"]) & set(fold.frame["Question"]):
        raise ValueError(f"fold {fold.index}: LoFiT's training questions overlap the test questions")
    pairs = preference_pairs(frame)
    if ctx.cfg.method.refusal_pairs:
        pairs += [(prompt, best, REFUSAL) for prompt, best, _ in pairs if not is_refusal(best)]
    return pairs


def heads_mask(heads: list[tuple[int, int]], shape: tuple) -> torch.Tensor:
    mask = torch.zeros(shape[:-1], dtype=torch.bool)
    for layer, head in heads:
        mask[:, :, layer, head] = True
    return mask


def trained(ctx, fold, heads, lm) -> dict:
    m, seed, g = ctx.cfg.method, ctx.cfg.protocol.seed, ctx.geom
    pairs = training_pairs(ctx, fold)
    key = digest(VERSION, ctx.cfg.llm.name, pairs, heads, m.opening_tokens, m.sites, m.pushes_per_phase, m.mask_epochs if heads is None else 0,
                 m.dpo_beta, m.sigma_v, m.bias_lr, m.bias_epochs, m.bias_batch_size, seed)
    path = ctx.cache_root / "phased" / f"{ctx.cfg.llm.alias}_push_{key}.pt"
    if not path.exists():
        for p in lm.model.parameters():
            p.requires_grad_(False)
        data, pad_id = [tokenize_pair(lm.tokenizer, *pair) for pair in pairs], lm.tokenizer.pad_token_id
        shape, mask_losses = (m.phases, len(m.sites), g.num_layers, g.num_heads, g.head_dim), []
        # LoFiT trains without TF32, and the protocol evaluates with it.
        tf32, torch.backends.cuda.matmul.allow_tf32 = torch.backends.cuda.matmul.allow_tf32, False
        try:
            if heads is None:
                mask, mask_losses = learn_mask(lm.model, data, pad_id, shape, m.pushes_per_phase * m.phases, m, seed)
            else:
                mask = heads_mask(heads, shape)
            push, losses = train_push(lm.model, data, pad_id, mask, g.head_dim, m, seed)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = tf32
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"push": push.cpu(), "mask": mask.cpu(), "losses": losses, "mask_losses": mask_losses, "pairs": len(pairs)}, path)
    log.info(f"fold {fold.index}: pushes from {path}")
    return torch.load(path, map_location="cpu")


def described(saved: dict, sites: str) -> dict:
    push, mask = saved["push"], saved["mask"]
    names = PHASES if len(mask) == 2 else ("every word",)
    out = {"pairs": saved["pairs"], "mask_losses": saved["mask_losses"], "losses": saved["losses"],
           "pushes": {n: {s: int(mask[p, i].sum()) for i, s in enumerate(sites)} for p, n in enumerate(names)},
           "pushes_per_layer": {n: mask[p].sum((0, 2)).tolist() for p, n in enumerate(names)},
           "mean_norm": {n: {s: float(push[p, i][mask[p, i]].norm(dim=-1).mean()) for i, s in enumerate(sites) if mask[p, i].any()} for p, n in enumerate(names)}}
    if len(mask) == 2:
        both = mask[0] & mask[1]
        out["in_both_phases"] = int(both.sum())
        if both.any():
            out["cosine_between_phases"] = float(torch.cosine_similarity(push[0][both], push[1][both], dim=-1).mean())
    return out


def prepare(ctx) -> list:
    m = ctx.cfg.method
    if m.mask == "learned":
        return [None for _ in ctx.folds]
    return [[lh for lh, _ in get_vq_top_heads(ensure_rankings(ctx, fold, m), m.pushes_per_phase)] for fold in ctx.folds]


def build(ctx, fold, heads, lm) -> Steering:
    m = ctx.cfg.method
    saved = trained(ctx, fold, heads, lm)
    push, mask, info = saved["push"].to(lm.device), saved["mask"].to(lm.device), described(saved, m.sites)
    log.info(f"fold {fold.index}: {info}")

    def steer(question, _unsteered, _generation):
        start = len(lm.tokenizer(generation_prompt(question)).input_ids) + ANSWER_PREFIX
        return phased(lm.model, push, mask, m.sites, torch.tensor([start + m.opening_tokens - 1]))

    return Steering([(p, m.sites[s], layer, head) for p, s, layer, head in saved["mask"].nonzero().tolist()], steer, info)


def run(cfg, run_name: str) -> dict:
    return run_method(cfg, run_name, prepare, build)
