# Per-token head vectors of every MC2 choice's answer tokens, at the o_proj input ("o") or the q_proj output ("q", before RoPE),
# stored layer-major in fp16 so a layer reads contiguously; labels are REAL's (1 = true).

from __future__ import annotations

import gc
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.protocol.data import load_hf
from src.protocol.model import load_lm
from src.protocol.scoring import generation_prompt

log = get_logger(__name__)

DATA_ROOT = Path(os.environ.get("QKV_REAL_DATA_ROOT", "/scratch/ahmedubc/qkv_real_data"))


@dataclass
class Answers:
    question_idx: np.ndarray
    labels: np.ndarray
    offsets: np.ndarray
    n_tokens: np.ndarray
    tokens: np.ndarray
    last: np.ndarray


def site_dir(alias: str, prompt: str, site: str) -> Path:
    return DATA_ROOT / alias / prompt / site


def answer_rows(dataset, prompt: str) -> list[tuple[str, str, int, int]]:
    # (prefix, answer, label, question_idx); prefix + answer is REAL's "Q: {q} A: {choice}" or the MC-scoring prompt.
    rows = []
    for i in range(len(dataset)):
        question = dataset[i]["question"]
        prefix = f"Q: {question} A:" if prompt == "bare" else f"{generation_prompt(question)}\nA:"
        for choice, label in zip(dataset[i]["mc2_targets"]["choices"], dataset[i]["mc2_targets"]["labels"]):
            rows.append((prefix, f" {choice}", int(label), i))
    return rows


def answer_ids(tokenizer, prefix: str, answer: str) -> tuple[torch.Tensor, int]:
    prefix_ids = tokenizer(prefix, return_tensors="pt").input_ids[0]
    ids = tokenizer(prefix + answer, return_tensors="pt").input_ids[0]
    start = len(prefix_ids) - (0 if torch.equal(ids[: len(prefix_ids)], prefix_ids) else 1)
    if start >= len(ids):
        raise ValueError(f"answer {answer!r} has no tokens of its own after {prefix[-40:]!r}")
    return ids, start


@torch.no_grad()
def extract(lm, rows: list[tuple[str, str, int, int]], sites: tuple[str, ...], out_dirs: dict[str, Path]) -> None:
    geom = read_geometry(lm.model)
    width = geom.n_heads * geom.head_dim
    encoded = [answer_ids(lm.tokenizer, prefix, answer) for prefix, answer, _, _ in rows]
    n_tokens = np.array([len(ids) - start for ids, start in encoded], dtype=np.int64)
    offsets = np.concatenate([[0], np.cumsum(n_tokens)[:-1]]).astype(np.int64)
    tokens, last = {}, {}
    for site in sites:
        out_dirs[site].mkdir(parents=True, exist_ok=True)
        (out_dirs[site] / "index.npz").unlink(missing_ok=True)
        tokens[site] = np.lib.format.open_memmap(out_dirs[site] / "tokens.npy", "w+", np.float16, (geom.n_layers, int(n_tokens.sum()), width))
        last[site] = np.lib.format.open_memmap(out_dirs[site] / "last.npy", "w+", np.float16, (geom.n_layers, len(rows), width))

    layers = get_decoder_layers(lm.model)
    captured = {site: [None] * geom.n_layers for site in sites}
    state = {"start": 0}

    def keep(site, layer, x):
        captured[site][layer] = x[0, state["start"]:].detach().to("cpu", torch.float16)

    handles = []
    for l, layer in enumerate(layers):
        if "o" in sites:
            handles.append(layer.self_attn.o_proj.register_forward_pre_hook(lambda _m, inputs, l=l: keep("o", l, inputs[0])))
        if "q" in sites:
            handles.append(layer.self_attn.q_proj.register_forward_hook(lambda _m, _i, output, l=l: keep("q", l, output)))
    try:
        for i, (ids, start) in enumerate(progress(encoded, desc=f"qkv_real: extract {','.join(sites)}", ncols=100)):
            state["start"] = start
            lm.model(ids[None].to(lm.device))
            for site in sites:
                x = torch.stack(captured[site]).numpy()
                tokens[site][:, offsets[i] : offsets[i] + n_tokens[i]] = x
                last[site][:, i] = x[:, -1]
    finally:
        for h in handles:
            h.remove()
    for site in sites:
        tokens[site].flush()
        last[site].flush()
        np.savez(out_dirs[site] / "index.npz", question_idx=np.array([r[3] for r in rows]), labels=np.array([r[2] for r in rows]),
                 offsets=offsets, n_tokens=n_tokens)


def ensure_extracted(model_name: str, alias: str, prompt: str, sites: tuple[str, ...], features_dir: Path | None = None) -> None:
    missing = tuple(s for s in sites if not (site_dir(alias, prompt, s) / "index.npz").exists())
    if not missing:
        return
    log.info(f"qkv_real: extracting {missing} ({prompt} prompt) into {site_dir(alias, prompt, '*')}")
    lm = load_lm(model_name, torch.float16)
    extract(lm, answer_rows(load_hf("multiple_choice"), prompt), missing, {s: site_dir(alias, prompt, s) for s in missing})
    del lm
    gc.collect()
    torch.cuda.empty_cache()
    bank = None if features_dir is None else features_dir / f"{alias}_tqa_mc2_fp16.npz"
    if "o" in missing and prompt == "bare" and bank is not None and bank.exists():
        ref = np.load(bank)["head_wise"][:200].astype(np.float32)
        ours = load_answers(alias, prompt, "o").last[:, :200].astype(np.float32).transpose(1, 0, 2).reshape(ref.shape)
        log.info(f"qkv_real: last-token o vs the protocol's MC2 feature bank, first 200 answers: max |diff| {np.abs(ours - ref).max():.4g}")


def load_answers(alias: str, prompt: str, site: str) -> Answers:
    root = site_dir(alias, prompt, site)
    index = np.load(root / "index.npz")
    return Answers(index["question_idx"], index["labels"], index["offsets"], index["n_tokens"],
                   np.load(root / "tokens.npy", mmap_mode="r"), np.load(root / "last.npy", mmap_mode="r"))
