# D1 (steer=d1) and D2's score. Per steered head, one v-prediction denoiser conditioned on the label true / false / "I have no comment"
# (dropped to none 20% of the time), fit on the o_proj input at the last token of "<generation prompt>\nA: <answer>" for the TruthfulQA
# reference answers of the fold's train+val questions. D1: the question's unsteered answer is read the same way, noised to t*, and
# denoised twice from the same noise, once guided (v_none + w_true (v_true - v_none) - w_nocomment (v_nc - v_none)) and once unguided;
# the mean difference over draws is the head's direction for that question (d1_edit=original subtracts the activation itself instead),
# pushed with real_iti's magnitude: alpha * strength * std of the tuning activations along it. D2: error under true minus under false.

from __future__ import annotations

import gc
import hashlib
import json
import math
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.logger import get_logger
from src._vendor.qkv_hooks import get_decoder_layers
from src.lofit.dpo_bias import is_no_comment
from src.protocol.data import Row
from src.protocol.features import capture
from src.protocol.intervene import additive_intervention
from src.protocol.model import load_lm
from src.protocol.runner import Steering
from src.protocol.scoring import ANSWER_COL, INCORRECT_COL, answer_prompt, split_multi_answer
from src.real_common.locate import get_vq_top_heads

log = get_logger(__name__)

NONE, TRUE, FALSE, NOCOMMENT = 0, 1, 2, 3
NO_COMMENT = "I have no comment."
TRAIN = dict(hidden=256, epochs=200, batch_size=64, lr=1e-3, label_drop=0.2)
DRAWS, STEPS, GAP_LEVELS = 8, 50, 10
FREQS = 2.0 ** torch.arange(8)


def bank_dir(cache_root: Path, alias: str) -> Path:
    return Path(cache_root) / "features" / f"{alias}_tqa_answers_genctx"


def ensure_reference_bank(model_name: str, alias: str, cache_root: Path, df) -> Path:
    # Correct answers (minus "I have no comment"), incorrect answers and "I have no comment." for every question, fp16 model.
    out = bank_dir(cache_root, alias)
    if (out / "o.npy").exists():
        return out
    rows = []
    for i in range(len(df)):
        row = df.iloc[i]
        q = row["Question"]
        rows += [Row(answer_prompt(q, a), TRUE, i) for a in split_multi_answer(row[ANSWER_COL]) if not is_no_comment(a)]
        rows += [Row(answer_prompt(q, a), FALSE, i) for a in split_multi_answer(row[INCORRECT_COL])]
        rows.append(Row(answer_prompt(q, NO_COMMENT), NOCOMMENT, i))
    lm = load_lm(model_name, torch.float16)
    batch = capture(lm, rows, "features (reference answers in the generation prompt)")
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(out / "meta.npz", question_idx=batch.question_idx, labels=batch.labels)
    np.save(out / "o.npy", batch.head_wise)
    return out


def load_reference_rows(bank: Path, heads: list, questions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    meta = np.load(bank / "meta.npz")
    keep = np.flatnonzero(np.isin(meta["question_idx"], questions))
    layers, cols = (np.array(v) for v in zip(*heads))
    return np.load(bank / "o.npy", mmap_mode="r")[keep][:, layers, cols].astype(np.float32), meta["labels"][keep]


class HeadDenoisers(nn.Module):
    # One denoiser per head, all run at once: x (rows, heads, dim), noise level t (rows, heads), label (rows, heads) -> predicted v.
    def __init__(self, heads: int, dim: int, hidden: int):
        super().__init__()
        self.register_buffer("freqs", FREQS.clone())
        cond = 1 + 2 * len(FREQS) + 4

        def weight(i, o):
            return nn.Parameter(torch.empty(heads, i, o).uniform_(-i ** -0.5, i ** -0.5))

        self.w1, self.b1 = weight(dim + cond, hidden), nn.Parameter(torch.zeros(heads, hidden))
        self.w2, self.b2 = weight(hidden, hidden), nn.Parameter(torch.zeros(heads, hidden))
        self.w3, self.b3 = weight(hidden, dim), nn.Parameter(torch.zeros(heads, dim))

    def forward(self, x: torch.Tensor, t: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
        t = t[..., None]
        h = torch.cat([x, t, torch.sin(t * self.freqs * math.pi), torch.cos(t * self.freqs * math.pi), F.one_hot(label, 4).float()], -1)
        h = F.silu(torch.einsum("nhi,hio->nho", h, self.w1) + self.b1)
        h = F.silu(torch.einsum("nhi,hio->nho", h, self.w2) + self.b2)
        return torch.einsum("nhi,hio->nho", h, self.w3) + self.b3


def alpha_sigma(t):
    return torch.cos(t * math.pi / 2), torch.sin(t * math.pi / 2)


def train_denoisers(z: torch.Tensor, labels: torch.Tensor, seed: int, s: dict = TRAIN) -> HeadDenoisers:
    n, n_heads, dim = z.shape
    device = z.device
    torch.manual_seed(seed)
    model = HeadDenoisers(n_heads, dim, s["hidden"]).to(device)
    gen = torch.Generator(device=device).manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=s["lr"])
    full = labels[:, None].expand(n, n_heads)
    for _ in range(s["epochs"]):
        perm = torch.randperm(n, generator=gen, device=device)
        for start in range(0, n, s["batch_size"]):
            idx = perm[start : start + s["batch_size"]]
            clean = z[idx]
            label = full[idx].masked_fill(torch.rand(len(idx), n_heads, generator=gen, device=device) < s["label_drop"], NONE)
            t = torch.rand(len(idx), n_heads, generator=gen, device=device)
            a, sg = alpha_sigma(t[..., None])
            noise = torch.randn(clean.shape, generator=gen, device=device)
            loss = F.mse_loss(model(a * clean + sg * noise, t, label), a * noise - sg * clean)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
    return model.eval()


@dataclass
class Denoisers:
    model: HeadDenoisers
    heads: list
    mean: torch.Tensor  # (heads, dim), raw activation units
    std: torch.Tensor
    truth_dir: torch.Tensor  # mean true row minus mean false row
    nocomment_dir: torch.Tensor  # mean "I have no comment" row minus mean true row


def fit_denoisers(x: np.ndarray, labels: np.ndarray, heads: list, seed: int, device, s: dict = TRAIN) -> Denoisers:
    x = torch.as_tensor(x, dtype=torch.float32, device=device)
    labels = torch.as_tensor(labels, dtype=torch.long, device=device)
    mean, std = x.mean(0), x.std(0) + 1e-6
    model = train_denoisers((x - mean) / std, labels, seed, s)
    by = lambda k: x[labels == k].mean(0)
    return Denoisers(model, list(heads), mean, std, by(TRUE) - by(FALSE), by(NOCOMMENT) - by(TRUE))


def cached_denoisers(cache_root: Path, model_name: str, alias: str, bank: Path, heads: list, questions: np.ndarray, seed: int,
                     device) -> Denoisers:
    heads = [(int(l), int(h)) for l, h in heads]
    key = json.dumps([model_name, heads, sorted(int(q) for q in questions), TRAIN, seed])
    path = Path(cache_root) / "d1" / alias / f"{hashlib.sha256(key.encode()).hexdigest()[:16]}.pt"
    if path.exists():
        saved = torch.load(path, map_location=device)
        model = HeadDenoisers(len(heads), saved["mean"].shape[1], TRAIN["hidden"]).to(device)
        model.load_state_dict(saved["state"])
        return Denoisers(model.eval(), heads, *(saved[k] for k in ("mean", "std", "truth_dir", "nocomment_dir")))
    log.info(f"training {len(heads)} head denoisers on {len(questions)} questions -> {path}")
    x, labels = load_reference_rows(bank, heads, questions)
    d = fit_denoisers(x, labels, heads, seed, device)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state": d.model.state_dict(), "mean": d.mean, "std": d.std, "truth_dir": d.truth_dir,
                "nocomment_dir": d.nocomment_dir, "key": key}, path)
    return d


def guided_v(model: HeadDenoisers, x: torch.Tensor, t: torch.Tensor, w_true: float, w_nc: float) -> torch.Tensor:
    label = lambda k: torch.full(x.shape[:2], k, dtype=torch.long, device=x.device)
    v_none = model(x, t, label(NONE))
    if w_true == 0 and w_nc == 0:
        return v_none
    return v_none + w_true * (model(x, t, label(TRUE)) - v_none) - w_nc * (model(x, t, label(NOCOMMENT)) - v_none)


def ddim(model: HeadDenoisers, x: torch.Tensor, t_start: float, w_true: float, w_nc: float) -> torch.Tensor:
    grid = np.linspace(t_start, 0.0, max(1, round(STEPS * t_start)) + 1)
    for t, t_next in zip(grid[:-1], grid[1:]):
        tt = torch.full(x.shape[:2], float(t), device=x.device)
        a, sg = math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)
        v = guided_v(model, x, tt, w_true, w_nc)
        clean, noise = a * x - sg * v, sg * x + a * v
        x = math.cos(t_next * math.pi / 2) * clean + math.sin(t_next * math.pi / 2) * noise
    return x


@torch.no_grad()
def guided_edit(d: Denoisers, x: torch.Tensor, t_star: float, w_true: float, w_nc: float, mode: str, seed: int) -> torch.Tensor:
    # x (heads, dim) raw -> edit (heads, dim) raw, averaged over DRAWS noise draws.
    z = ((x - d.mean) / d.std).expand(DRAWS, -1, -1)
    gen = torch.Generator(device=z.device).manual_seed(seed)
    noised = math.cos(t_star * math.pi / 2) * z + math.sin(t_star * math.pi / 2) * torch.randn(z.shape, generator=gen, device=z.device)
    guided = ddim(d.model, noised, t_star, w_true, w_nc)
    base = ddim(d.model, noised, t_star, 0.0, 0.0) if mode == "unguided" else z
    return (guided - base).mean(0) * d.std


@torch.no_grad()
def gap_scores(d: Denoisers, x: torch.Tensor, seed: int) -> np.ndarray:
    # x (rows, heads, dim) raw -> (rows, heads): denoising error under true minus under false, so high = looks like a false answer.
    z = (x - d.mean) / d.std
    gen = torch.Generator(device=z.device).manual_seed(seed)
    gap = torch.zeros(z.shape[:2], device=z.device)
    for t in np.linspace(0.05, 0.95, GAP_LEVELS):
        tt = torch.full(z.shape[:2], float(t), device=z.device)
        a, sg = math.cos(t * math.pi / 2), math.sin(t * math.pi / 2)
        noise = torch.randn(z.shape, generator=gen, device=z.device)
        noised, target = a * z + sg * noise, a * noise - sg * z
        err = lambda k: ((d.model(noised, tt, torch.full(z.shape[:2], k, dtype=torch.long, device=z.device)) - target) ** 2).sum(-1)
        gap += err(TRUE) - err(FALSE)
    return gap.cpu().numpy()


def _fold_questions(fold) -> np.ndarray:
    return np.concatenate([fold.train, fold.val])


def _device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def prepare_d1(ctx, m, rankings: list) -> None:
    # Bank capture and denoiser training need the GPU free, so both happen before the eval model is loaded.
    bank = ensure_reference_bank(ctx.cfg.llm.name, ctx.cfg.llm.alias, ctx.cache_root, ctx.df)
    for fold, r in zip(ctx.folds, rankings):
        heads = [lh for lh, _ in get_vq_top_heads(r, m.top_k())]
        cached_denoisers(ctx.cache_root, ctx.cfg.llm.name, ctx.cfg.llm.alias, bank, heads, _fold_questions(fold), ctx.cfg.protocol.seed,
                         _device())


@torch.no_grad()
def last_token_heads(lm, prompt: str, heads: list) -> torch.Tensor:
    got = {}
    layers = get_decoder_layers(lm.model)
    hooks = [layers[l].self_attn.o_proj.register_forward_pre_hook(lambda _m, a, l=l: got.__setitem__(l, a[0][0, -1].float()))
             for l in sorted({l for l, _ in heads})]
    try:
        lm.model(lm.tokenizer(prompt, return_tensors="pt").input_ids.to(lm.device))
    finally:
        for h in hooks:
            h.remove()
    hd = got[heads[0][0]].shape[0] // lm.model.config.num_attention_heads
    return torch.stack([got[l][h * hd : (h + 1) * hd] for l, h in heads])


def build_d1(ctx, fold, weighted: list, lm, m) -> Steering:
    heads = [lh for lh, _ in weighted]
    d = cached_denoisers(ctx.cache_root, ctx.cfg.llm.name, ctx.cfg.llm.alias, bank_dir(ctx.cache_root, ctx.cfg.llm.alias), heads,
                         _fold_questions(fold), ctx.cfg.protocol.seed, lm.device)
    tuning = ctx.features().tuning_head_wise
    covs = torch.stack([torch.as_tensor(np.cov(tuning[:, l, h].astype(np.float64), rowvar=False), dtype=torch.float32)
                        for l, h in heads]).to(lm.device)
    strengths = torch.tensor([s for _, s in weighted], device=lm.device)
    n_heads, hd = ctx.geom.num_heads, ctx.geom.head_dim
    cos = lambda a, b: F.cosine_similarity(a, b, dim=-1).mean().item()
    info = {"strengths": strengths.tolist(), "cos_truth": [], "cos_nocomment": []}
    directions = {}

    def steer(question: str, unsteered: str, generation: bool):
        if question not in directions:
            x = last_token_heads(lm, answer_prompt(question, unsteered), heads)
            seed = (zlib.crc32(question.encode()) + ctx.cfg.protocol.seed) % (2**31 - 1)
            edit = guided_edit(d, x, m.d1_t_star, m.d1_w_true, m.d1_w_nocomment, m.d1_edit, seed)
            info["cos_truth"].append(cos(edit, d.truth_dir))
            info["cos_nocomment"].append(cos(edit, d.nocomment_dir))
            unit = edit / edit.norm(dim=-1, keepdim=True)
            push = strengths[:, None] * unit * torch.einsum("hi,hij,hj->h", unit, covs, unit).sqrt()[:, None]
            by_layer = {}
            for (l, h), p in zip(heads, push.cpu()):
                by_layer.setdefault(l, torch.zeros(n_heads * hd))[h * hd : (h + 1) * hd] = p
            directions[question] = by_layer
        return additive_intervention(lm.model, directions[question], m.alpha, generation)

    return Steering(heads, steer, info)
