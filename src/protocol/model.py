from __future__ import annotations

import gc
from contextlib import contextmanager
from dataclasses import dataclass

import torch


@dataclass
class LM:
    model: torch.nn.Module
    tokenizer: object
    device: torch.device


@dataclass
class Geometry:
    num_layers: int
    num_heads: int
    head_dim: int
    num_value_heads: int


def load_lm(name: str, dtype: torch.dtype) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", attn_implementation="sdpa")
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return LM(model, tokenizer, next(model.parameters()).device)


@contextmanager
def temporary_lm(name: str, dtype: torch.dtype):
    # For work before the eval model is loaded: only one 7B model fits on the GPU at a time.
    lm = load_lm(name, dtype)
    try:
        yield lm
    finally:
        lm.model = None  # the caller still holds lm, so dropping the name here would not free the weights
        gc.collect()
        torch.cuda.empty_cache()


def geometry(name: str) -> Geometry:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(name)
    heads = config.num_attention_heads
    return Geometry(config.num_hidden_layers, heads, config.hidden_size // heads, getattr(config, "num_key_value_heads", None) or heads)


def eval_determinism() -> None:
    # hl_determinism.set_global_determinism(strict=True), then validate_2fold re-enables TF32 (--deterministic unset).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
