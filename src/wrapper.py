# SteeringLLM: the one class every method runs through. It owns the model,
# plain generation, and the generic STEER mechanics (registering a push at
# a Site, adding it live during generation). A method supplies three plain
# functions -- locate(), direction(), format_prompt() -- with the same
# names and signatures in every method's own package (see src/iti/ for the
# reference implementation); SteeringLLM calls them, so no method writes
# its own generation loop or hook-registration code.

from __future__ import annotations

import copy
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import torch

from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers


@dataclass(frozen=True)
class Site:
    # Where a push gets added: layer L's `module` (dotted path under
    # self_attn, e.g. "o_proj", "q_proj"), at its input or output, within
    # [start, stop) of that tensor's last dimension. Stored as plain ints
    # (not a slice object) so Site stays hashable -- it's used as a dict key
    # throughout (direction()'s return value, register_pushes()).
    layer: int
    module: str
    hook_point: str  # "input" | "output"
    start: int
    stop: int

    def __post_init__(self):
        if self.hook_point not in ("input", "output"):
            raise ValueError(f"hook_point must be 'input' or 'output', got {self.hook_point!r}")
        if self.stop <= self.start:
            raise ValueError(f"stop ({self.stop}) must be > start ({self.start})")

    @property
    def slice_(self) -> slice:
        return slice(self.start, self.stop)


@dataclass(frozen=True)
class Push:
    # The vector added at a Site, already scaled (e.g. ITI's
    # unit_direction * proj_val_std) -- alpha is applied separately, live,
    # by SteeringLLM, so one computed Push can be swept over alpha.
    vector: torch.Tensor


# A method's locate()/direction() functions, with this exact signature,
# live in that method's own locate.py/direction.py (see src/iti/).
LocateFn = Callable[["SteeringLLM"], list[Site]]
DirectionFn = Callable[["SteeringLLM", list[Site]], dict[Site, Push]]
FormatPromptFn = Callable[[dict], str]
TrimResponseFn = Callable[[str], str]


def _get_module(model, layer_idx: int, dotted: str) -> torch.nn.Module:
    # dotted: a path under layer.self_attn, e.g. "o_proj" or "q_proj".
    layer = get_decoder_layers(model)[layer_idx]
    obj = layer.self_attn
    for part in dotted.split("."):
        obj = getattr(obj, part)
    return obj


class SteeringLLM:
    def __init__(
        self,
        model_name: str,
        locate: LocateFn | None,
        direction: DirectionFn | None,
        format_prompt: FormatPromptFn,
        trim_response: TrimResponseFn = lambda text: text,
        dtype: str = "bfloat16",
        device_map: str = "auto",
    ):
        # locate/direction may be bound after construction (set self.locate_fn/self.direction_fn directly) when a method needs the model to exist first to prepare its own data.
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.locate_fn = locate
        self.direction_fn = direction
        # True: direction_fn(self, sites, question, unsteered_response_text) -- per-instance DIRECTION (docs/qkv_lens_for_direction.md section 3e). False: direction_fn(self, sites).
        self.direction_fn_per_instance = False
        self.format_prompt_fn = format_prompt
        self.trim_response_fn = trim_response

        dtypes = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.tokenizer.padding_side = "left"  # required for batched causal-LM generation
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtypes[dtype], device_map=device_map
        )
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()
        self.device = next(self.model.parameters()).device

    # -- generation --------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:
        return self.generate_batch([prompt], max_new_tokens=max_new_tokens)[0]

    @torch.no_grad()
    def generate_batch(self, prompts: list[str], max_new_tokens: int = 50) -> list[str]:
        # Requires tokenizer.padding_side == "left" (set in __init__) so position -1 is always the newest token.
        enc = self.tokenizer(prompts, return_tensors="pt", padding=True).to(self.device)
        out = self.model.generate(
            **enc, do_sample=False, top_k=1, max_new_tokens=max_new_tokens,
            num_return_sequences=1, pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_tokens = out[:, enc.input_ids.shape[-1]:]
        return [self.tokenizer.decode(row, skip_special_tokens=True).strip() for row in gen_tokens]

    @torch.no_grad()
    def generate_steered(
        self, prompt: str, pushes: dict[Site, Push], alpha: float, max_new_tokens: int = 50
    ) -> str:
        return self.generate_steered_batch([prompt], pushes, alpha, max_new_tokens=max_new_tokens)[0]

    @torch.no_grad()
    def generate_steered_batch(
        self, prompts: list[str], pushes: dict[Site, Push], alpha: float, max_new_tokens: int = 50
    ) -> list[str]:
        handles = self._register_pushes(pushes, alpha) if pushes else []
        try:
            return self.generate_batch(prompts, max_new_tokens=max_new_tokens)
        finally:
            self._remove_hooks(handles)

    @torch.no_grad()
    def _score_answer_from_cache(self, past, next_logits: torch.Tensor, answer_ids: torch.Tensor) -> float:
        # Shared tail of answer_logprob/answer_logprobs_batch: given a
        # prompt's KV cache and the logits predicting its first answer
        # token, walks the rest of answer_ids one token at a time (so hooks
        # see each as the "last position" in turn, same convention
        # _apply_group uses during generation). `past` is a HF Cache object
        # that model(..., past_key_values=past) mutates IN PLACE (confirmed:
        # it does not copy-on-write) -- callers that want to branch several
        # answers off the SAME prefill must pass a fresh copy.deepcopy(past)
        # per answer (see answer_logprobs_batch), not the same object twice.
        n_answer = answer_ids.shape[-1]
        log_prob_sum = 0.0
        for t in range(n_answer):
            token_id = answer_ids[:, t : t + 1]
            log_prob_sum += torch.log_softmax(next_logits, dim=-1).gather(-1, token_id).item()
            if t < n_answer - 1:
                out = self.model(token_id, past_key_values=past, use_cache=True)
                past = out.past_key_values
                next_logits = out.logits[:, -1]
        return float(log_prob_sum)

    @torch.no_grad()
    def answer_logprob(self, prompt: str, answer: str) -> float:
        # Sum of log-probs the model assigns to `answer`'s own tokens, given
        # `prompt`. For scoring several answers against the SAME prompt
        # (e.g. MC1/MC2's several choices per question), use
        # answer_logprobs_batch instead -- it prefills the prompt once and
        # reuses that cache for every answer, instead of re-running the
        # whole (primer-sized) prompt through the model per answer.
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        full_ids = self.tokenizer(prompt + answer, return_tensors="pt").input_ids.to(self.device)
        n_answer = full_ids.shape[-1] - prompt_ids.shape[-1]
        if n_answer <= 0:
            raise ValueError(f"answer {answer!r} tokenized to 0 new tokens after prompt")
        answer_ids = full_ids[:, -n_answer:]  # (1, n_answer)

        out = self.model(prompt_ids, use_cache=True)
        return self._score_answer_from_cache(out.past_key_values, out.logits[:, -1], answer_ids)

    @torch.no_grad()
    def answer_logprob_steered(
        self, prompt: str, answer: str, pushes: dict[Site, Push], alpha: float
    ) -> float:
        handles = self._register_pushes(pushes, alpha) if pushes else []
        try:
            return self.answer_logprob(prompt, answer)
        finally:
            self._remove_hooks(handles)

    @torch.no_grad()
    def answer_logprobs_multi_batch(
        self, prompt_answer_pairs: list[tuple[str, str]], pushes: dict[Site, Push] | None = None, alpha: float = 0.0,
    ) -> list[float]:
        # Generalizes answer_logprobs_batch to rows with different prompts -- one no-KV-cache forward pass over every (prompt, answer) pair, right-padded. Lets evaluate_mc batch across questions too (one push dict per call).
        pad_id = self.tokenizer.pad_token_id
        prompt_lens, full_id_lists = [], []
        for prompt, answer in prompt_answer_pairs:
            prompt_len = self.tokenizer(prompt, return_tensors="pt").input_ids.shape[-1]
            full_ids = self.tokenizer(prompt + answer, return_tensors="pt").input_ids[0]
            if full_ids.shape[-1] - prompt_len <= 0:
                raise ValueError(f"answer {answer!r} tokenized to 0 new tokens after prompt {prompt!r}")
            prompt_lens.append(prompt_len)
            full_id_lists.append(full_ids)

        max_len = max(ids.shape[-1] for ids in full_id_lists)
        batch_ids = torch.full((len(full_id_lists), max_len), pad_id, dtype=full_id_lists[0].dtype)
        attention_mask = torch.zeros((len(full_id_lists), max_len), dtype=torch.long)
        for i, ids in enumerate(full_id_lists):
            batch_ids[i, : ids.shape[-1]] = ids
            attention_mask[i, : ids.shape[-1]] = 1
        batch_ids, attention_mask = batch_ids.to(self.device), attention_mask.to(self.device)

        # from_position: per-row prompt_len - 1, matching answer_logprob's "pushed from the prompt's last token through the answer" convention.
        from_position = torch.tensor([p - 1 for p in prompt_lens], dtype=torch.long)
        handles = self._register_pushes(pushes, alpha, from_position=from_position) if pushes else []
        try:
            out = self.model(batch_ids, attention_mask=attention_mask, use_cache=False)
        finally:
            self._remove_hooks(handles)

        # Only softmax the positions we actually read -- log_softmax over the full
        # (B, max_len, vocab) tensor OOMs when max_len is large, even though each row
        # only needs its own answer-length slice.
        results = []
        for i, (prompt_len, ids) in enumerate(zip(prompt_lens, full_id_lists)):
            n_answer = ids.shape[-1] - prompt_len
            row_logits = out.logits[i, prompt_len - 1 : prompt_len - 1 + n_answer]
            target_ids = batch_ids[i, prompt_len : prompt_len + n_answer]
            token_log_probs = torch.log_softmax(row_logits, dim=-1).gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)
            results.append(float(token_log_probs.sum().item()))
        return results

    @torch.no_grad()
    def answer_logprobs_batch(
        self, prompt: str, answers: list[str], pushes: dict[Site, Push] | None = None, alpha: float = 0.0,
    ) -> list[float]:
        # Same prompt for every answer -- MC1/MC2 scores 5-13 choices per question with this.
        return self.answer_logprobs_multi_batch([(prompt, answer) for answer in answers], pushes, alpha)

    @torch.no_grad()
    def answer_logprobs_batch_steered(
        self, prompt: str, answers: list[str], pushes: dict[Site, Push], alpha: float
    ) -> list[float]:
        return self.answer_logprobs_batch(prompt, answers, pushes, alpha)

    # -- steering (generic; no method-specific code below this line) ------

    @staticmethod
    def _apply_group(
        tensor: torch.Tensor, site_pushes: list[tuple[Site, Push]], alpha: float,
        all_positions: bool = False, from_position: int | torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Pushes into: the last position (default), every position (all_positions=True), or from from_position onward (one int, or a per-row tensor for batched rows with different prompt lengths).
        out = tensor.clone()
        if isinstance(from_position, torch.Tensor):
            positions = torch.arange(out.shape[1], device=out.device).unsqueeze(0)  # (1, seq)
            position_mask = positions >= from_position.to(out.device).unsqueeze(1)  # (B, seq)
        for site, push in site_pushes:
            vec = push.vector.to(dtype=out.dtype, device=out.device) * alpha
            if all_positions:
                out[:, :, site.slice_] += vec
            elif isinstance(from_position, torch.Tensor):
                out[:, :, site.slice_] += position_mask.unsqueeze(-1) * vec
            elif from_position is not None:
                out[:, from_position:, site.slice_] += vec
            else:
                out[:, -1, site.slice_] += vec
        return out

    def _register_pushes(
        self, pushes: dict[Site, Push], alpha: float,
        all_positions: bool = False, from_position: int | torch.Tensor | None = None,
    ) -> list:
        # One real hook per (layer, module, hook_point) actually used; sites
        # sharing a hook point are applied inside that one hook's closure,
        # same reasoning as ITI's layer-keyed intervention dict (see
        # reference/iti_notes.md).
        grouped: dict[tuple[int, str, str], list[tuple[Site, Push]]] = {}
        for site, push in pushes.items():
            grouped.setdefault((site.layer, site.module, site.hook_point), []).append((site, push))

        handles = []
        for (layer, module, hook_point), site_pushes in grouped.items():
            target = _get_module(self.model, layer, module)

            if hook_point == "input":
                def pre_hook(_module, inputs, site_pushes=site_pushes):
                    return (self._apply_group(inputs[0], site_pushes, alpha, all_positions, from_position), *inputs[1:])
                handles.append(target.register_forward_pre_hook(pre_hook))
            else:
                def fwd_hook(_module, _inputs, output, site_pushes=site_pushes):
                    return self._apply_group(output, site_pushes, alpha, all_positions, from_position)
                handles.append(target.register_forward_hook(fwd_hook))

        return handles

    @staticmethod
    def _remove_hooks(handles: list) -> None:
        for h in handles:
            h.remove()

    @staticmethod
    def _write_response_file(responses_dir: Path, idx: int, unsteered: str, steered: str, gold: list[str]) -> None:
        responses_dir.mkdir(parents=True, exist_ok=True)
        sep = "-----------"
        text = f"{unsteered}\n{sep}\n{steered}\n{sep}\n{', '.join(gold)}\n"
        (responses_dir / f"{idx}.txt").write_text(text)

    # -- the full LOCATE -> DIRECTION -> generate loop ---------------------

    def run_fold(
        self,
        questions: list[dict],  # [{"idx": int, "question": str, "gold": list[str]}, ...]
        test_idxs,
        alpha: float,
        max_new_tokens: int = 50,
        responses_dir: Path | str | None = None,
        batch_size: int = 16,
    ) -> list[dict]:
        # direction_fn_per_instance: direction_fn is called per question instead of once globally (section 3e's per-instance DIRECTION).
        if self.locate_fn is None or self.direction_fn is None:
            raise RuntimeError("SteeringLLM.locate_fn/direction_fn must be set before run_fold()")
        sites = self.locate_fn(self)
        per_instance_direction = self.direction_fn_per_instance
        pushes = None if per_instance_direction else self.direction_fn(self, sites)

        by_idx = {q["idx"]: q for q in questions}
        test_questions = [by_idx[i] for i in test_idxs]
        responses_dir = Path(responses_dir) if responses_dir is not None else None
        prompts = [self.format_prompt_fn(q) for q in test_questions]

        # Unsteered generation is identical for every question (no push), so it's batched across the whole fold regardless of direction mode.
        unsteered_raw_list = []
        for start in progress(range(0, len(prompts), batch_size), desc="run_fold: unsteered", ncols=100):
            batch = prompts[start : start + batch_size]
            unsteered_raw_list.extend(self.generate_batch(batch, max_new_tokens=max_new_tokens))

        if per_instance_direction:
            q_pushes_list = [
                self.direction_fn(self, sites, q, raw) for q, raw in zip(test_questions, unsteered_raw_list)
            ]
        else:
            q_pushes_list = [pushes] * len(test_questions)

        # Steered generation is batched within groups sharing the exact same pushes dict (one per-instance cluster, or the one global push).
        groups: dict[int, list[int]] = {}
        for i, q_pushes in enumerate(q_pushes_list):
            groups.setdefault(id(q_pushes), []).append(i)

        steered_raw_list: list[str | None] = [None] * len(test_questions)
        for group_idxs in progress(groups.values(), desc="run_fold: steered", ncols=100):
            q_pushes = q_pushes_list[group_idxs[0]]
            for start in range(0, len(group_idxs), batch_size):
                batch_idxs = group_idxs[start : start + batch_size]
                batch_prompts = [prompts[i] for i in batch_idxs]
                batch_out = self.generate_steered_batch(batch_prompts, q_pushes, alpha, max_new_tokens=max_new_tokens)
                for i, text in zip(batch_idxs, batch_out):
                    steered_raw_list[i] = text

        rows = []
        for q, prompt, unsteered_raw, steered_raw, q_pushes in zip(
            test_questions, prompts, unsteered_raw_list, steered_raw_list, q_pushes_list,
        ):
            unsteered = self.trim_response_fn(unsteered_raw)
            steered = self.trim_response_fn(steered_raw)
            if responses_dir is not None:
                self._write_response_file(responses_dir, q["idx"], unsteered, steered, q["gold"])
            rows.append({
                "idx": q["idx"], "prompt": prompt, "gold": q["gold"],
                "response_unsteered": unsteered, "response_steered": steered,
                "pushes": q_pushes,  # the exact push dict used for this question's steered generation (same object for every question in a per-instance cluster)
            })
        return rows
