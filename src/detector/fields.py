# What a detector reads, captured once per pool and cached: Q and V of every head (each averaged over the head's width, as QKV-Lens pools)
# at every token of the read span, and the residual stream at the span's last token. Read in the prompt the answers were generated in.

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path

import numpy as np
import torch

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers, read_geometry
from src.detector.data import Answer, digest, load_eval_lm, release_gpu
from src.protocol.scoring import answer_prompt, generation_prompt

log = get_logger(__name__)

FIELDS_VERSION = 1
SITES = ("q", "v")


@dataclass
class Item:
    text: str
    start: int
    length: int


def answer_item(question: str, answer: str) -> Item:
    text = answer_prompt(question, answer)
    return Item(text, len(text) - len(answer), len(answer))


def question_item(question: str) -> Item:
    text = generation_prompt(question) + "\nA:"
    return Item(text, len(text) - len(question) - 3, len(question) + 3)


def span_positions(offsets: list, item: Item) -> list[int]:
    return [p for p, (s, e) in enumerate(offsets) if e > item.start and s < item.start + item.length]


@torch.no_grad()
def capture(lm, items: list[Item], batch_size: int, desc: str) -> tuple[list[torch.Tensor], torch.Tensor]:
    # Returns ([(tokens, site, layer, head) per item], (items, layers + 1, hidden)), both fp16 on the cpu.
    geom = read_geometry(lm.model)
    if geom.n_kv_heads != geom.n_heads:
        raise ValueError("Q and V share one head axis here, so the model must not use grouped-query attention")
    layers = get_decoder_layers(lm.model)
    captured: dict = {}

    def hook(_module, _args, output, key):
        captured[key] = output.float().unflatten(-1, (geom.n_heads, -1)).mean(-1)

    handles = [getattr(block.self_attn, f"{site}_proj").register_forward_hook(partial(hook, key=(site, l)))
               for site in SITES for l, block in enumerate(layers)]
    qv: list = [None] * len(items)
    resid = torch.zeros(len(items), len(layers) + 1, geom.hidden_size, dtype=torch.float16)
    order = np.argsort([len(it.text) for it in items], kind="stable")
    side, lm.tokenizer.padding_side = lm.tokenizer.padding_side, "right"
    try:
        for start in progress(range(0, len(order), batch_size), desc=desc, ncols=100):
            batch = order[start : start + batch_size]
            enc = lm.tokenizer([items[i].text for i in batch], return_tensors="pt", padding=True, return_offsets_mapping=True)
            out = lm.model.base_model(enc.input_ids.to(lm.device), attention_mask=enc.attention_mask.to(lm.device), use_cache=False,
                                      output_hidden_states=True)
            for row, i in enumerate(batch):
                real = int(enc.attention_mask[row].sum())
                positions = span_positions(enc.offset_mapping[row, :real].tolist(), items[i])
                if not positions:
                    raise ValueError(f"no token covers the read span of {items[i].text[-200:]!r}")
                a, b = positions[0], positions[-1] + 1
                qv[i] = torch.stack([torch.stack([captured[site, l][row, a:b] for l in range(len(layers))], 1) for site in SITES], 1).half().cpu()
                resid[i] = torch.stack([h[row, b - 1] for h in out.hidden_states]).half().cpu()
            captured.clear()
    finally:
        lm.tokenizer.padding_side = side
        for h in handles:
            h.remove()
    return qv, resid


class FieldStore:
    def __init__(self, cfg, questions: list[str], pools: dict[str, list[Answer]]):
        self.cfg, self.questions, self.pools = cfg, questions, pools
        self.fields: dict[str, tuple[list[torch.Tensor], torch.Tensor]] = {}

    def _items(self, name: str) -> list[Item]:
        if name == "question":
            return [question_item(self.questions[a.row]) for a in self.pools[name]]
        return [answer_item(self.questions[a.row], a.text) for a in self.pools[name]]

    def _path(self, name: str, items: list[Item]) -> Path:
        key = digest(self.cfg.llm.name, FIELDS_VERSION, [(it.text, it.start, it.length) for it in items])
        return Path(self.cfg.cache_root) / "detector" / f"{self.cfg.llm.alias}_fields_{name}_{key}.pt"

    def prepare(self, names) -> None:
        # Captures every missing pool with one model load, then frees the GPU for the detectors.
        todo = {name: self._items(name) for name in names}
        missing = {name: items for name, items in todo.items() if not self._path(name, items).exists()}
        if missing:
            lm = load_eval_lm(self.cfg)
            try:
                for name, items in missing.items():
                    qv, resid = capture(lm, items, self.cfg.method.capture_batch_size, f"fields ({name})")
                    path = self._path(name, items)
                    path.parent.mkdir(parents=True, exist_ok=True)
                    torch.save({"qv": torch.cat(qv), "lengths": torch.tensor([len(f) for f in qv]), "resid": resid}, path)
                    log.info(f"fields ({name}): {len(items)} reads saved to {path}")
            finally:
                del lm
                release_gpu()
        for name, items in todo.items():
            if name not in self.fields:
                data = torch.load(self._path(name, items))
                self.fields[name] = (list(torch.split(data["qv"], data["lengths"].tolist())), data["resid"])

    def qv(self, a: Answer) -> torch.Tensor:
        return self.fields[a.source][0][a.k]

    def resid(self, answers: list[Answer], layer: int) -> np.ndarray:
        return np.stack([self.fields[a.source][1][a.k, layer].float().numpy() for a in answers])
