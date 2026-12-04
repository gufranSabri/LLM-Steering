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
        # locate/direction may be bound after construction (set
        # self.locate_fn/self.direction_fn directly) when a method needs
        # the model to exist first to prepare its own data -- see
        # src/iti/run.py, which loads activations via this same model
        # before building the first fold's locate()/direction().
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.locate_fn = locate
        self.direction_fn = direction
        # True: direction_fn(self, sites, question, unsteered_response_text)
        # -- for a per-instance DIRECTION that routes to a different vector
        # per question (using its own generated unsteered response) while
        # LOCATE's sites stay the fixed global top-K (see
        # docs/qkv_lens_for_direction.md section 3e,
        # src/qkv_lens/direction_per_instance.py). False (default):
        # direction_fn(self, sites), every other method's own contract.
        self.direction_fn_per_instance = False
        self.format_prompt_fn = format_prompt
        self.trim_response_fn = trim_response

        dtypes = {"float16": torch.float16, "float32": torch.float32, "bfloat16": torch.bfloat16}
        self.tokenizer = AutoTokenizer.from_pretrained(model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=dtypes[dtype], device_map=device_map
        )
        self.model.generation_config.pad_token_id = self.tokenizer.pad_token_id
        self.model.eval()
        self.device = next(self.model.parameters()).device

    # -- generation --------------------------------------------------------

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 50) -> str:
        input_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        out = self.model.generate(
            input_ids, do_sample=False, top_k=1, max_new_tokens=max_new_tokens,
            num_return_sequences=1, pad_token_id=self.tokenizer.pad_token_id,
        )
        gen_tokens = out[:, input_ids.shape[-1]:]
        return self.tokenizer.decode(gen_tokens[0], skip_special_tokens=True).strip()

    @torch.no_grad()
    def generate_steered(
        self, prompt: str, pushes: dict[Site, Push], alpha: float, max_new_tokens: int = 50
    ) -> str:
        handles = self._register_pushes(pushes, alpha) if pushes else []
        try:
            return self.generate(prompt, max_new_tokens=max_new_tokens)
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
    def answer_logprobs_batch(self, prompt: str, answers: list[str]) -> list[float]:
        # Same semantics as calling answer_logprob(prompt, a) for each a in
        # answers, but the (primer-sized) prompt is prefilled ONCE and that
        # KV cache is branched (via copy.deepcopy -- see
        # _score_answer_from_cache's note on in-place mutation) per answer,
        # instead of re-running the whole prompt through the model for each
        # one. MC1/MC2 scoring calls this with every choice for a question
        # (5-13 choices) -- without sharing the prefill this silently
        # re-ran the full prompt that many times per question.
        prompt_ids = self.tokenizer(prompt, return_tensors="pt").input_ids.to(self.device)
        prompt_len = prompt_ids.shape[-1]
        out = self.model(prompt_ids, use_cache=True)
        shared_past, shared_logits = out.past_key_values, out.logits[:, -1]

        log_probs = []
        for answer in answers:
            full_ids = self.tokenizer(prompt + answer, return_tensors="pt").input_ids.to(self.device)
            n_answer = full_ids.shape[-1] - prompt_len
            if n_answer <= 0:
                raise ValueError(f"answer {answer!r} tokenized to 0 new tokens after prompt")
            answer_ids = full_ids[:, -n_answer:]
            log_probs.append(
                self._score_answer_from_cache(copy.deepcopy(shared_past), shared_logits, answer_ids)
            )
        return log_probs

    @torch.no_grad()
    def answer_logprobs_batch_steered(
        self, prompt: str, answers: list[str], pushes: dict[Site, Push], alpha: float
    ) -> list[float]:
        handles = self._register_pushes(pushes, alpha) if pushes else []
        try:
            return self.answer_logprobs_batch(prompt, answers)
        finally:
            self._remove_hooks(handles)

    # -- steering (generic; no method-specific code below this line) ------

    @staticmethod
    def _apply_group(
        tensor: torch.Tensor, site_pushes: list[tuple[Site, Push]], alpha: float, all_positions: bool = False
    ) -> torch.Tensor:
        # Adds every site's push into its own slice of the last position
        # (the newest token: the prefill's last prompt token, or the token
        # just generated at each decode step under KV caching) -- or, with
        # all_positions=True, into every position at once, for a single
        # batched forward pass over a whole sequence with no KV cache (see
        # answer_logprob_steered_batched / evaluate_capability, which steer
        # an entire passage in one pass instead of token-by-token).
        out = tensor.clone()
        for site, push in site_pushes:
            vec = push.vector.to(dtype=out.dtype, device=out.device) * alpha
            if all_positions:
                out[:, :, site.slice_] += vec
            else:
                out[:, -1, site.slice_] += vec
        return out

    def _register_pushes(self, pushes: dict[Site, Push], alpha: float, all_positions: bool = False) -> list:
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
                    return (self._apply_group(inputs[0], site_pushes, alpha, all_positions), *inputs[1:])
                handles.append(target.register_forward_pre_hook(pre_hook))
            else:
                def fwd_hook(_module, _inputs, output, site_pushes=site_pushes):
                    return self._apply_group(output, site_pushes, alpha, all_positions)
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
    ) -> list[dict]:
        # Calls this method's own locate()/direction() (set at __init__ or
        # rebound since -- see the locate/direction note above), then
        # generates unsteered and steered responses for every test
        # question. The only thing method-specific left here is which
        # locate/direction/format_prompt functions were supplied --
        # everything else (hooking, generation, response logging) is the
        # same for every method. If responses_dir is given, each question's
        # pair of responses is written to responses_dir/{idx}.txt as soon
        # as it's generated, not just returned at the end.
        #
        # locate_fn(self) returns either a flat list[Site] (GLOBAL: one fixed
        # set of sites reused for every test question, e.g. ITI) or a
        # {question_idx: (list[Site], unsteered_text)} dict (PER-INSTANCE
        # LOCATE: a method whose locate step depends on that question's own
        # data, and so must itself generate each question's unsteered
        # response before it can compute that question's sites; the text
        # comes back alongside the sites so it isn't generated a second
        # time here). direction_fn is called the same way, once globally or
        # once per question, to match -- UNLESS self.direction_fn_per_instance
        # is set, in which case sites stay the fixed global list but
        # direction_fn(self, sites, question, unsteered_text) is still
        # called per question (e.g. section 3e's per-instance DIRECTION
        # routing on top of fixed LOCATE sites: see
        # src/qkv_lens/direction_per_instance.py).
        if self.locate_fn is None or self.direction_fn is None:
            raise RuntimeError("SteeringLLM.locate_fn/direction_fn must be set before run_fold()")
        sites = self.locate_fn(self)
        per_instance_locate = isinstance(sites, dict)
        per_instance_direction = self.direction_fn_per_instance
        pushes = None if (per_instance_locate or per_instance_direction) else self.direction_fn(self, sites)

        by_idx = {q["idx"]: q for q in questions}
        test_questions = [by_idx[i] for i in test_idxs]
        responses_dir = Path(responses_dir) if responses_dir is not None else None

        rows = []
        for q in progress(test_questions, desc="run_fold", ncols=100):
            prompt = self.format_prompt_fn(q)
            if per_instance_locate:
                q_sites, unsteered_raw = sites[q["idx"]]
                q_pushes = self.direction_fn(self, q_sites)
                unsteered = self.trim_response_fn(unsteered_raw)
            elif per_instance_direction:
                unsteered_raw = self.generate(prompt, max_new_tokens=max_new_tokens)
                unsteered = self.trim_response_fn(unsteered_raw)
                q_pushes = self.direction_fn(self, sites, q, unsteered_raw)
            else:
                q_pushes = pushes
                unsteered = self.trim_response_fn(self.generate(prompt, max_new_tokens=max_new_tokens))
            steered = self.trim_response_fn(
                self.generate_steered(prompt, q_pushes, alpha, max_new_tokens=max_new_tokens)
            )
            if responses_dir is not None:
                self._write_response_file(responses_dir, q["idx"], unsteered, steered, q["gold"])
            rows.append({
                "idx": q["idx"], "prompt": prompt, "gold": q["gold"],
                "response_unsteered": unsteered, "response_steered": steered,
            })
        return rows
