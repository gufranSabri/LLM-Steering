from __future__ import annotations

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


def load_lm(name: str, dtype: torch.dtype) -> LM:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype, device_map="auto", attn_implementation="sdpa")
    model.eval()
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model.generation_config.pad_token_id = tokenizer.pad_token_id
    return LM(model, tokenizer, next(model.parameters()).device)


def geometry(name: str) -> Geometry:
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(name)
    return Geometry(config.num_hidden_layers, config.num_attention_heads, config.hidden_size // config.num_attention_heads)


def eval_determinism() -> None:
    # hl_determinism.set_global_determinism(strict=True), then validate_2fold re-enables TF32 (--deterministic unset).
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
