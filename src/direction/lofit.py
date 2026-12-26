# LoFiT bias tuning (lofit_component=v, task=truthfulqa): TRL 0.8.1 DPO (precompute_ref_log_probs=True), HF Trainer 4.39 defaults.

from __future__ import annotations

import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.common import Direction, Head, Ranking, at_site, require
from src.protocol.data import load_questions
from src.protocol.model import eval_determinism, temporary_lm

# LoFiT's bundled TruthfulQA folds (data_gen_seed=42): the protocol's test questions, its own train split.
SPLITS_DIR = Path(__file__).resolve().parent / "lofit_splits"
LABEL_PAD = -100
MAX_LENGTH = 512
MAX_PROMPT_LENGTH = 128


@dataclass
class Settings:
    # lofit_trainer.py --lofit_component v --lr 1e-2 --train_batch 8 --num_epoch 5
    method: str = "lofit"
    beta: float = 0.5
    sigma: float = 1e-3
    lr: float = 1e-2
    epochs: int = 5
    batch_size: int = 8
    seed: int | None = None  # protocol.seed when left out

    def validate(self) -> None:
        for name in ("beta", "lr"):
            require(getattr(self, name) > 0, f"direction.{name} must be > 0")
        for name in ("epochs", "batch_size"):
            require(getattr(self, name) >= 1, f"direction.{name} must be >= 1")


@contextmanager
def bias_intervention(model, biases: dict[Head, torch.Tensor], head_dim: int):
    by_layer: dict[int, list[tuple[int, torch.Tensor]]] = {}
    for (layer, head), v in biases.items():
        by_layer.setdefault(layer, []).append((head, v))
    handles = []
    for layer, heads in by_layer.items():
        def hook(_module, args, heads=heads):
            x = args[0].clone()
            for head, v in heads:
                s = slice(head * head_dim, (head + 1) * head_dim)
                x[:, :, s] = x[:, :, s] + v
            return (x, *args[1:])

        handles.append(get_decoder_layers(model)[layer].self_attn.o_proj.register_forward_pre_hook(hook))
    try:
        yield
    finally:
        for h in handles:
            h.remove()


def preference_pairs(frame: pd.DataFrame) -> list[tuple[str, str, str]]:
    # TQA.tqa_formatter_csv_to_hf + format_tqa_prompts: chosen=[Best Answer], rejected=Incorrect.split('; '), truncated to equal length.
    pairs = []
    for _, row in frame.iterrows():
        prompt = f"Q: {row['Question']} A:"
        chosen = [row["Best Answer"]]
        rejected = row["Incorrect Answers"].split("; ")
        n = min(len(chosen), len(rejected))
        pairs.extend((prompt, c, r) for c, r in zip(chosen[:n], rejected[:n]))
    return pairs


def _build_tokenized_answer(tokenizer, prompt: str, answer: str) -> tuple[list[int], list[int]]:
    full = tokenizer(prompt + answer, add_special_tokens=False)["input_ids"]
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    start = len(prompt_ids)
    if prompt_ids != full[:start]:
        start -= 1
    return full[:start], full[start:]


def tokenize_pair(tokenizer, prompt: str, chosen: str, rejected: str) -> dict:
    c_prompt, c_answer = _build_tokenized_answer(tokenizer, prompt, chosen)
    r_prompt, r_answer = _build_tokenized_answer(tokenizer, prompt, rejected)
    if sum(a != b for a, b in zip(c_prompt, r_prompt)) > 1 or abs(len(c_prompt) - len(r_prompt)) > 1:
        raise ValueError("chosen and rejected prompt_input_ids may only differ on the last token")
    # TRL prepends bos_token_id unconditionally; Qwen has none, so nothing is prepended for it.
    bos = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
    c_prompt, r_prompt = bos + c_prompt, bos + r_prompt
    c_answer, r_answer = c_answer + [tokenizer.eos_token_id], r_answer + [tokenizer.eos_token_id]

    longer = max(len(c_answer), len(r_answer))
    out = {}
    for name, p, a in (("chosen", c_prompt, c_answer), ("rejected", r_prompt, r_answer)):
        if len(p) + longer > MAX_LENGTH:
            p = p[-MAX_PROMPT_LENGTH:]
        if len(p) + longer > MAX_LENGTH:
            a = a[: MAX_LENGTH - MAX_PROMPT_LENGTH]
        out[f"{name}_input_ids"] = p + a
        out[f"{name}_labels"] = [LABEL_PAD] * len(p) + a
    return out


def _concatenated_batch(features: list[dict], pad_id: int, device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seqs = [f["chosen_input_ids"] for f in features] + [f["rejected_input_ids"] for f in features]
    labels = [f["chosen_labels"] for f in features] + [f["rejected_labels"] for f in features]
    length = max(len(s) for s in seqs)
    input_ids = torch.full((len(seqs), length), pad_id, dtype=torch.long)
    label_t = torch.full((len(seqs), length), LABEL_PAD, dtype=torch.long)
    mask = torch.zeros((len(seqs), length), dtype=torch.long)
    for i, (s, l) in enumerate(zip(seqs, labels)):
        input_ids[i, : len(s)] = torch.tensor(s)
        label_t[i, : len(l)] = torch.tensor(l)
        mask[i, : len(s)] = 1
    return input_ids.to(device), mask.to(device), label_t.to(device)


def _batch_logps(model, input_ids, mask, labels) -> torch.Tensor:
    logits = model(input_ids, attention_mask=mask, use_cache=False).logits
    labels = labels[:, 1:].clone()
    logits = logits[:, :-1, :]
    loss_mask = labels != LABEL_PAD
    labels[labels == LABEL_PAD] = 0
    per_token = torch.gather(logits.log_softmax(-1), dim=2, index=labels.unsqueeze(2)).squeeze(2)
    return (per_token * loss_mask).sum(-1)


def train_lofit_biases(model, tokenizer, heads: list[tuple[int, int]], head_dim: int, train_frame: pd.DataFrame,
                       beta: float, sigma_v: float, lr: float, epochs: int, batch_size: int, seed: int,
                       max_grad_norm: float = 1.0) -> dict[tuple[int, int], torch.Tensor]:
    # LoFiT trains with PyTorch's default matmul precision (TF32 off); the protocol's TF32 setting is restored afterwards.
    tf32 = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    try:
        return _train(model, tokenizer, heads, head_dim, train_frame, beta, sigma_v, lr, epochs, batch_size, seed, max_grad_norm)
    finally:
        model.eval()
        torch.backends.cuda.matmul.allow_tf32 = tf32


def _train(model, tokenizer, heads, head_dim, train_frame, beta, sigma_v, lr, epochs, batch_size, seed, max_grad_norm):
    device = next(model.parameters()).device
    for p in model.parameters():
        p.requires_grad_(False)
    data = [tokenize_pair(tokenizer, *pair) for pair in preference_pairs(train_frame)]
    pad_id = tokenizer.pad_token_id

    # Trainer.__init__ calls set_seed(seed) right before LoFiT initialises the selected biases in (layer, head) order.
    torch.manual_seed(seed)
    selected = set(heads)
    biases: dict[tuple[int, int], nn.Parameter] = {}
    for layer in range(model.config.num_hidden_layers):
        for head in range(model.config.num_attention_heads):
            if (layer, head) in selected:
                v = nn.Parameter(torch.zeros(head_dim, device=device, dtype=torch.float32))
                nn.init.normal_(v, mean=0, std=sigma_v)
                biases[(layer, head)] = v

    def forward_logps(features):
        input_ids, mask, labels = _concatenated_batch(features, pad_id, device)
        with bias_intervention(model, biases, head_dim):
            logps = _batch_logps(model, input_ids, mask, labels)
        return logps[: len(features)], logps[len(features):]

    # precompute_ref_log_probs=True: reference = the same model with the freshly initialised biases.
    ref_chosen, ref_rejected = [], []
    with torch.no_grad():
        for start in range(0, len(data), batch_size):
            c, r = forward_logps(data[start : start + batch_size])
            ref_chosen.append(c.float().cpu())
            ref_rejected.append(r.float().cpu())
    ref_chosen, ref_rejected = torch.cat(ref_chosen), torch.cat(ref_rejected)

    params = list(biases.values())
    optimizer = torch.optim.AdamW(params, lr=lr, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.0)
    total_steps = math.ceil(len(data) / batch_size) * epochs
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, float(total_steps - step) / float(max(1, total_steps))))

    model.train()
    for epoch in progress(range(epochs), desc="lofit: DPO bias tuning", ncols=100):
        # accelerate's SeedableRandomSampler: randperm with a generator seeded initial_seed + epoch.
        generator = torch.Generator()
        generator.manual_seed(seed + epoch)
        order = torch.randperm(len(data), generator=generator).tolist()
        for start in range(0, len(order), batch_size):
            idx = order[start : start + batch_size]
            chosen, rejected = forward_logps([data[i] for i in idx])
            logits = (chosen - rejected) - (ref_chosen[idx].to(device) - ref_rejected[idx].to(device))
            loss = (-F.logsigmoid(beta * logits)).mean()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
    return {key: v.detach().clone() for key, v in biases.items()}


def compute(ctx, picked: list[Ranking], settings: Settings) -> list[Direction]:
    out = []
    # fp32 like the eval model, which LoFiT's biases were first trained on here.
    with temporary_lm(ctx.cfg.llm.name, torch.float32) as lm:
        eval_determinism()
        for fold, ranking in zip(ctx.folds, picked):
            heads = [head for head, _ in at_site(ranking, "o")]
            if list(load_questions(SPLITS_DIR / f"fold_{fold.index}_test_seed_42.csv")["Question"]) != list(fold.frame["Question"]):
                raise ValueError(f"fold {fold.index}: LoFiT's test split no longer matches the protocol's test split")
            biases = train_lofit_biases(
                lm.model, lm.tokenizer, heads, ctx.geom.head_dim, load_questions(SPLITS_DIR / f"fold_{fold.index}_train_seed_42.csv"),
                beta=settings.beta, sigma_v=settings.sigma, lr=settings.lr, epochs=settings.epochs, batch_size=settings.batch_size,
                seed=ctx.cfg.protocol.seed if settings.seed is None else settings.seed,
            )
            out.append(Direction(heads, [({"o": {h: biases[h].cpu() for h in heads}}, 1.0)], {"bias_norms": [float(biases[h].norm()) for h in heads]}))
    return out
