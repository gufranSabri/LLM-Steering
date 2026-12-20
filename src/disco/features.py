# Last-token q_proj and v_proj outputs for the same "Q: ... A: ..." rows ITI and REAL read (pre-RoPE, fp16 model).

from __future__ import annotations

import gc
import hashlib
import json

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.disco.config import SITES
from src.disco.locate import SiteStats, site_stats
from src.protocol.data import load_hf, mc2_rows
from src.protocol.features import ActivationBatch
from src.protocol.model import load_lm

log = get_logger(__name__)

# Bump when the rows, the capture or the averages change.
STATS_VERSION = 1


@torch.no_grad()
def capture_sites(lm, rows) -> dict[str, ActivationBatch]:
    layers, head_dim = get_decoder_layers(lm.model), read_geometry(lm.model).head_dim
    captured: dict = {}

    def make_hook(site: str, layer: int):
        def hook(_module, _args, output):
            captured[site, layer] = output[0, -1]
        return hook

    handles = [getattr(block.self_attn, f"{site}_proj").register_forward_hook(make_hook(site, l))
               for site in SITES for l, block in enumerate(layers)]
    banks: dict[str, np.ndarray] = {}
    try:
        for i, row in enumerate(progress(rows, desc="features (tqa_mc2, q and v)", ncols=100)):
            lm.model(lm.tokenizer(row.prompt, return_tensors="pt").input_ids.to(lm.device))
            for site in SITES:
                acts = torch.stack([captured[site, l] for l in range(len(layers))]).unflatten(-1, (-1, head_dim)).half().cpu().numpy()
                if site not in banks:
                    banks[site] = np.empty((len(rows), *acts.shape), dtype=np.float16)
                banks[site][i] = acts
    finally:
        for h in handles:
            h.remove()
    question_idx = np.array([r.question_idx for r in rows], dtype=np.int64)
    labels = np.array([r.label for r in rows], dtype=np.int64)
    return {site: ActivationBatch(banks[site], question_idx, labels) for site in SITES}


def fold_stats(ctx) -> list[dict[str, SiteStats]]:
    # Only the averages and grades are cached; the raw q and v banks would take 3 GB.
    payload = json.dumps([ctx.cfg.llm.name, [[f.train.tolist(), f.val.tolist()] for f in ctx.folds], STATS_VERSION])
    path = ctx.cache_root / "disco" / f"{ctx.cfg.llm.alias}_stats_{hashlib.sha256(payload.encode()).hexdigest()[:16]}.npz"
    if not path.exists():
        log.info("capturing q_proj and v_proj outputs")
        lm = load_lm(ctx.cfg.llm.name, torch.float16)
        banks = capture_sites(lm, mc2_rows(load_hf("multiple_choice")))
        del lm
        gc.collect()
        torch.cuda.empty_cache()
        arrays = {}
        for site in SITES:
            for fold in ctx.folds:
                stats = site_stats(banks[site], fold.train, fold.val)
                arrays[f"{site}_{fold.index}_diff"], arrays[f"{site}_{fold.index}_accuracy"] = stats.diff.astype(np.float32), stats.accuracy
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, **arrays)
    data = np.load(path)
    return [{site: SiteStats(data[f"{site}_{f.index}_diff"], data[f"{site}_{f.index}_accuracy"]) for site in SITES} for f in ctx.folds]
