# One run of the model instead of five. The run is the 1x version (all pushes added in one copy); small networks (MLPs) read it and predict the final
# states of the five copies.

from __future__ import annotations

import hashlib
import json
import math
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from os.path import commonprefix

import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn

from src._vendor.logger import get_logger
from src._vendor.progress import progress
from src._vendor.qkv_hooks import get_decoder_layers
from src.common import Head, Pushes, combined, require, scaled
from src.protocol.scoring import ANSWER_COL, INCORRECT_COL, answer_prompt, generation_prompt, split_multi_answer
from src.steer.mixture import add_up, copies, mixed, mixture
from src.steer.questions import new_questions

log = get_logger(__name__)
# Bump when the recorded states or the training change, so the cached files are made again.
STATES_VERSION = 1
QUESTIONS_VERSION = 1
TRAIN_VERSION = 2


@dataclass
class Settings:
    method: str = "student"
    alpha: float = 1.0
    cutoff: float = 0.1
    heads: bool = True  # the networks also read the outputs of the pushed heads, not only the final state
    width: int = 2048
    depth: int = 2  # hidden layers
    dropout: float = 0.1
    epochs: int = 8
    lr: float = 3e-4
    weight_decay: float = 0.01
    batch_size: int = 512  # tokens
    micro_batch_size: int = 256  # tokens per backward pass, for memory only
    record_batch_size: int = 5  # texts per run of the five copies, for memory only
    new_questions: int = 3000  # more training questions: this many, written by the unsteered model in the style of the training questions
    # Weight of a loss on the log probability of the word that really comes next, which is what multiple choice adds up. The distance between the word
    # probabilities hardly counts words that are unlikely, and those carry nearly all of the error in the answers' scores.
    word_weight: float = 0.3

    def validate(self) -> None:
        for name in ("alpha", "lr"):
            require(getattr(self, name) > 0, f"steer.{name} must be > 0")
        for name in ("width", "depth", "epochs", "batch_size", "micro_batch_size", "record_batch_size"):
            require(getattr(self, name) >= 1, f"steer.{name} must be >= 1")
        require(0.0 < self.cutoff < 1.0, "steer.cutoff must be in (0, 1)")
        require(self.new_questions >= 0 and self.word_weight >= 0, "steer.new_questions and steer.word_weight must be >= 0")
        require(0.0 <= self.dropout < 1.0 and self.weight_decay >= 0, "steer.dropout must be in [0, 1) and steer.weight_decay >= 0")


# ---- what the networks learn from: the five copies' final states on training questions


@dataclass
class States:
    # One recording: the unsteered model and the pushed copies next to it.
    final: torch.Tensor  # [N, D], unsteered, as the output layer gets it
    pushed: torch.Tensor  # [N, copies, D]
    heads: torch.Tensor | None = None  # [N, heads * head_dim], of one of the copies

    def __len__(self) -> int:
        return len(self.final)


class Rows:
    # What the networks read, the 1x version's final states and head outputs, and what they predict: the final states of all five copies.
    def __init__(self, states: States, final: torch.Tensor, heads: torch.Tensor, keep: torch.Tensor, plain: int):
        self.states, self.final, self.heads, self.rows, self.plain = states, final, heads, keep.nonzero()[:, 0], plain

    def part(self, idx, device) -> tuple:
        idx = self.rows[idx]
        unsteered, pushed = self.states.final[idx], self.states.pushed[idx]
        targets = torch.cat([pushed[:, : self.plain], unsteered[:, None], pushed[:, self.plain :]], 1)
        return tuple(x.to(device).float() for x in (self.final[idx], self.heads[idx], targets))

    def __len__(self) -> int:
        return len(self.rows)


class Words:
    # For the same rows: the word that comes next in the text, -1 at its end.
    def __init__(self, seqs: list[tuple[list[int], int]], keep: torch.Tensor | None = None):
        texts = sorted(seqs, key=lambda x: len(x[0]))  # as in record()
        self.words = torch.tensor([word for ids, start in texts for word in ids[start + 1 :] + [-1]])
        self.rows = torch.arange(len(self.words)) if keep is None else keep.nonzero()[:, 0]
        require(keep is None or len(keep) == len(self.words), "the texts are not those of the recording")

    def part(self, idx, device) -> tuple:
        return (self.words[self.rows[idx]].to(device),)

    def __len__(self) -> int:
        return len(self.rows)


class Joined:
    # Several recordings read as one. They stay on disk and only the asked rows are read, because together they do not fit in memory.
    def __init__(self, pieces: list[Rows | Words]):
        self.pieces = pieces
        self.sizes = [len(x) for x in pieces]

    def part(self, idx, device) -> tuple:
        idx = torch.arange(len(self))[idx]
        found, order, first = [], [], 0
        for piece, size in zip(self.pieces, self.sizes):
            at = ((idx >= first) & (idx < first + size)).nonzero()[:, 0]
            if len(at):
                found.append(piece.part(idx[at] - first, device))
                order.append(at)
            first += size
        back = torch.cat(order).argsort().to(device)
        return tuple(torch.cat(x)[back] for x in zip(*found))

    def __len__(self) -> int:
        return sum(self.sizes)


def pushed_heads(parts: list[Pushes | None]) -> list[Head]:
    return sorted({h for pushes in parts for by_head in (pushes or {}).values() for h in by_head})


@contextmanager
def head_outputs(model, heads: list[Head]):
    # Yields a function that returns the last run's head outputs, [rows, tokens, heads * head_dim].
    d, layers, seen, by_layer = model.config.hidden_size // model.config.num_attention_heads, get_decoder_layers(model), {}, {}
    for layer, head in heads:
        by_layer.setdefault(layer, []).append(head)

    def keep(_module, args, layer):
        seen[layer] = args[0].unflatten(-1, (-1, d))[..., by_layer[layer], :].flatten(-2)

    handles = [layers[layer].self_attn.o_proj.register_forward_pre_hook(lambda m, args, layer=layer: keep(m, args, layer)) for layer in by_layer]
    try:
        yield lambda: torch.cat([seen[layer].to(seen[min(seen)].device) for layer in by_layer], -1)
    finally:
        for h in handles:
            h.remove()


@torch.no_grad()
def _prefix_cache(lm, prefix: list[int], rows: int):
    return lm.model.base_model(torch.tensor([prefix] * rows, device=lm.device), use_cache=True).past_key_values


def _copy_of(cache, times: int):
    from transformers import DynamicCache

    return DynamicCache([(layer.keys.repeat(times, 1, 1, 1), layer.values.repeat(times, 1, 1, 1)) for layer in cache.layers])


@torch.no_grad()
def _written(lm, parts, weights, prompts: list[list[int]], s: Settings, max_new_tokens: int, desc: str, **options) -> list[list[int]]:
    # The copies' own answers, greedy unless options say otherwise. Questions of one length are written together, so nothing needs padding.
    prefix = commonprefix(prompts)[: min(map(len, prompts)) - 1]
    by_length: dict[int, list[int]] = {}
    for i, ids in enumerate(prompts):
        by_length.setdefault(len(ids), []).append(i)
    batches = [same[i : i + s.record_batch_size] for same in by_length.values() for i in range(0, len(same), s.record_batch_size)]
    out: list[list[int]] = [[] for _ in prompts]
    eos = lm.model.generation_config.eos_token_id
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    with copies(lm.model, parts):
        shared = _prefix_cache(lm, prefix, len(parts))
    for batch in progress(batches, desc=desc, ncols=100):
        ids = torch.tensor([prompts[i] for i in batch], device=lm.device)
        with mixed(lm.model, parts, weights, s.cutoff, True):
            new = lm.model.generate(ids, attention_mask=torch.ones_like(ids), past_key_values=_copy_of(shared, len(batch)),
                                    max_new_tokens=max_new_tokens, **({"do_sample": False} | options), pad_token_id=lm.tokenizer.pad_token_id)[:, ids.shape[1] :].tolist()
        for i, row in zip(batch, new):
            end = next((n for n, token in enumerate(row) if token in eos), len(row))
            out[i] = row[:end]
    return out


@torch.no_grad()
def record(lm, parts: list[Pushes | None], seqs: list[tuple[list[int], int]], batch_size: int, desc: str, heads_of: int | None = None, dtype: torch.dtype = torch.float16) -> States:
    # seqs: token ids, and the first position to keep. heads_of: the copy whose head outputs are kept, none if not given.
    # The shared start of the prompts is run once.
    k, plain, order = len(parts), parts.index(None), sorted(range(len(seqs)), key=lambda i: len(seqs[i][0]))
    prefix = commonprefix([ids for ids, _ in seqs])[: min(start for _, start in seqs)]
    pushed = [i for i in range(k) if i != plain]
    kept, done, size = [], 0, sum(len(ids) - start for ids, start in seqs)
    with copies(lm.model, parts), head_outputs(lm.model, [] if heads_of is None else pushed_heads(parts)) as outputs:
        shared = _prefix_cache(lm, prefix, k)
        for at in progress(range(0, len(order), batch_size), desc=desc, ncols=100):
            batch = [seqs[i] for i in order[at : at + batch_size]]
            length = max(len(ids) for ids, _ in batch)
            ids = torch.tensor([ids + [lm.tokenizer.pad_token_id] * (length - len(ids)) for ids, _ in batch], device=lm.device)
            place = torch.arange(length, device=lm.device)[None]
            mask = place < torch.tensor([[len(ids)] for ids, _ in batch], device=lm.device)
            keep = (mask & (place >= torch.tensor([[start] for _, start in batch], device=lm.device)))[:, len(prefix) :]
            final = lm.model.base_model(ids[:, len(prefix) :].repeat_interleave(k, 0), attention_mask=mask.long().repeat_interleave(k, 0),
                                        past_key_values=_copy_of(shared, len(batch)), use_cache=True).last_hidden_state.unflatten(0, (-1, k))
            new = final[:, plain][keep], final[:, pushed].transpose(1, 2)[keep], *([] if heads_of is None else [outputs()[heads_of::k][keep]])
            # Written straight into place: the states can fill most of the memory, so there is no room for a second copy.
            kept = kept or [torch.empty(size, *x.shape[1:], dtype=dtype) for x in new]
            for x, part in zip(kept, new):
                x[done : done + len(part)] = part.to(dtype).cpu()
            done += len(new[0])
    assert done == size
    return States(*kept)


def record_base(lm, parts: list[Pushes | None], states: States, seqs: list[tuple[list[int], int]], batch_size: int, desc: str) -> dict[str, torch.Tensor]:
    # The final states and head outputs of the 1x version on texts that were recorded before.
    got = record(lm, [added(parts), None], seqs, batch_size, desc, heads_of=0)
    return {"final": got.pushed[:, 0].clone(), "heads": got.heads, "keep": _same(states, got, desc)}


def _same(states: States, got: States, desc: str) -> torch.Tensor:
    # The unsteered model is run along, to be sure that the rows are the same words.
    require(len(got) == len(states), f"{desc}: {len(got)} tokens, but {len(states)} were recorded before")
    # Written again, an answer can differ by a word where two words were almost tied. Those rows are left out.
    keep = torch.cat([(old.float() - new.float()).norm(dim=-1) < 0.05 * old.float().norm(dim=-1) for old, new in zip(states.final.split(4096), got.final.split(4096))])
    wrong = int((~keep).sum())
    require(wrong <= 0.01 * len(keep), f"{desc}: the texts are not those recorded before ({wrong} of {len(keep)} tokens are off)")
    log.info(f"{desc}: {wrong} of {len(keep)} tokens left out, because their text differs from the one recorded before")
    return keep


def added(parts: list[Pushes | None]) -> Pushes:
    # All pushes in one copy, without their reverses: mixture() lists the pushes first, then the reverses, then the unsteered model.
    used = [pushes for pushes in parts if pushes is not None]
    return combined([(pushes, 1.0) for pushes in used[: len(used) // 2]])


def _texts(lm, parts, weights, frame, s: Settings, max_new_tokens: int, desc: str) -> list[tuple[list[int], int]]:
    # Every reference answer, as multiple choice reads it, and what the five copies write themselves.
    seqs, prompts = [], [lm.tokenizer(generation_prompt(q)).input_ids for q in frame["Question"]]
    for prompt, (_, row) in zip(prompts, frame.iterrows()):
        answers = [a for col in (ANSWER_COL, INCORRECT_COL) if isinstance(row[col], str) for a in split_multi_answer(row[col])]
        seqs += [(lm.tokenizer(answer_prompt(row["Question"], a)).input_ids, len(prompt) - 1) for a in dict.fromkeys(answers)]
    return seqs + [(prompt + new, len(prompt) - 1) for prompt, new in zip(prompts, _written(lm, parts, weights, prompts, s, max_new_tokens, desc))]


def _new_texts(lm, parts, weights, frame, s: Settings, max_new_tokens: int, seed: int, desc: str) -> list[tuple[list[int], int]]:
    # For new questions: their short answers, the five copies' answer, and one sampled answer of the unsteered model.
    prompts = [lm.tokenizer(generation_prompt(q)).input_ids for q in frame["Question"]]
    seqs = _texts(lm, parts, weights, frame, s, max_new_tokens, f"{desc}: five copies write (new questions)")
    torch.manual_seed(seed)
    one = replace(s, record_batch_size=s.record_batch_size * len(parts))  # one copy only, so more questions fit
    new = _written(lm, [None], [1.0], prompts, one, max_new_tokens, f"{desc}: unsteered model writes (new questions)", do_sample=True, temperature=1.0, top_p=0.9, top_k=0)
    return seqs + [(prompt + answer, len(prompt) - 1) for prompt, answer in zip(prompts, new) if answer]


# ---- the networks


class MLP(nn.Module):
    # One network per copy. Each predicts how far that copy's final state is from the 1x version's.
    def __init__(self, hidden: int, inputs: int, copies: int, s: Settings):
        super().__init__()
        for name, shape in (("in_mean", (inputs,)), ("in_std", (inputs,)), ("out_mean", (copies, hidden)), ("out_std", (copies, hidden))):
            self.register_buffer(name, torch.zeros(shape))
        sizes = [inputs] + [s.width] * s.depth
        self.nets = nn.ModuleList()
        for _ in range(copies):
            body = [m for a, b in zip(sizes, sizes[1:]) for m in (nn.Linear(a, b), nn.GELU(), nn.Dropout(s.dropout))]
            last = nn.Linear(s.width, hidden)
            nn.init.zeros_(last.weight)  # so training starts at the average shift
            nn.init.zeros_(last.bias)
            self.nets.append(nn.Sequential(*body, last))

    def forward(self, final: torch.Tensor, heads: torch.Tensor | None) -> torch.Tensor:
        # [..., D] -> [..., copies, D]
        x = (_inputs(final, heads) - self.in_mean) / self.in_std
        return final[..., None, :] + self.out_mean + self.out_std * torch.stack([net(x) for net in self.nets], -2)

    @torch.no_grad()
    def set_scales(self, rows: Rows | Joined, use_heads: bool) -> None:
        # In parts, because the states of one fold can fill most of the memory.
        def parts():
            for at in range(0, len(rows), 4096):
                final, heads, targets = (x.double() for x in rows.part(slice(at, at + 4096), "cpu"))
                yield _inputs(final, heads if use_heads else None), targets - final[:, None]

        n = len(rows)
        means = [sum(x) / n for x in zip(*([y.sum(0) for y in x] for x in parts()))]
        stds = [(sum(x) / (n - 1)).sqrt() for x in zip(*([(y - m).square().sum(0) for y, m in zip(x, means)] for x in parts()))]
        self.in_mean.copy_(means[0])
        self.in_std.copy_(stds[0].clamp(min=1e-6))
        self.out_mean.copy_(means[1])
        self.out_std.copy_(stds[1])


def _inputs(final: torch.Tensor, heads: torch.Tensor | None) -> torch.Tensor:
    return final if heads is None else torch.cat([final, heads], -1)


def _all_logp(head, states: torch.Tensor) -> torch.Tensor:
    # [..., D] -> [..., vocabulary]
    bias = None if head.bias is None else head.bias.detach()
    return F.linear(states.to(head.weight.dtype), head.weight.detach(), bias).float().log_softmax(-1)


def _kl(target: torch.Tensor, got: torch.Tensor) -> torch.Tensor:
    return (target.exp() * (target - got)).sum(-1)


def word_error(wanted: torch.Tensor, got: torch.Tensor, words: torch.Tensor) -> torch.Tensor:
    # How far the log probability of the next word is off, per token; 0 where the text ends. Linear when far off, so that rare words do not drown the rest.
    at = words.long().clamp(min=0)[..., None]
    return F.smooth_l1_loss(got.gather(-1, at)[..., 0], wanted.gather(-1, at)[..., 0], reduction="none") * (words >= 0)


def _losses(head, guess: torch.Tensor, targets: torch.Tensor, weights: list[float], words: torch.Tensor | None = None) -> dict[str, torch.Tensor]:
    # Per token: how far the word probabilities are from the five copies', for the summed score ("mixed") and for each copy on its own.
    with torch.no_grad():
        target = _all_logp(head, targets)
    got = _all_logp(head, guess)
    total, wanted = (add_up(x, weights, -2).log_softmax(-1) for x in (got, target))
    return {"mixed": _kl(wanted, total), "copies": _kl(target, got).mean(-1),
            "same_word": (total.argmax(-1) == wanted.argmax(-1)).float()} | ({} if words is None else {"word": word_error(wanted, total, words)})


@torch.no_grad()
def _score(net, head, rows: Rows, s: Settings, weights, device, words=None, some: torch.Tensor | None = None) -> dict[str, float]:
    # net None: the 1x version's state stands in for every copy. some: score these rows only.
    sums: dict[str, float] = {}
    some = torch.arange(len(rows)) if some is None else some
    for idx in some.split(min(s.batch_size, s.micro_batch_size)):
        final, heads, targets = rows.part(idx, device)
        guess = final[:, None].expand_as(targets) if net is None else net(final, heads if s.heads else None)
        for name, x in _losses(head, guess, targets, weights, None if words is None else words.part(idx, device)[0]).items():
            sums[name] = sums.get(name, 0.0) + x.sum().item()
    return {name: x / len(some) for name, x in sums.items()}


def fit(lm, train: Joined, val: Rows, weights: list[float], s: Settings, seed: int, desc: str, words: Joined, val_words: Words) -> tuple[MLP, dict]:
    head, device = lm.model.lm_head, lm.device
    torch.manual_seed(seed)
    hidden = val.final.shape[1]
    net = MLP(hidden, hidden + val.heads.shape[1] * s.heads, len(weights), s)
    net.set_scales(train, s.heads)
    net.to(device)
    steps = math.ceil(len(train) / s.batch_size) * s.epochs
    optimizer = torch.optim.AdamW(net.parameters(), lr=s.lr, weight_decay=s.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda step: max(0.0, (steps - step) / steps))
    one_run, average = (_score(x, head, val, s, weights, device, val_words) for x in (None, net.eval()))
    distance = lambda x: x["mixed"] + x["copies"] + s.word_weight * x["word"]
    history, best = [], None
    for epoch in progress(range(s.epochs), desc=desc, ncols=100):
        net.train()
        total, order = 0.0, torch.randperm(len(train), generator=torch.Generator().manual_seed(seed + epoch))
        for idx in order.split(s.batch_size):
            for some in idx.split(s.micro_batch_size):
                final, heads, targets = train.part(some, device)
                guess = net(final, heads if s.heads else None)
                loss = distance(_losses(head, guess, targets, weights, words.part(some, device)[0])).sum() / len(idx)
                loss.backward()
                total += loss.item() * len(idx) / len(train)
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
        history.append({"train": total} | _score(net.eval(), head, val, s, weights, device, val_words))
        # The epoch that copies the five runs best on the validation questions is kept.
        if best is None or distance(history[-1]) < best[0]:
            best = distance(history[-1]), epoch, {n: v.detach().cpu().clone() for n, v in net.state_dict().items()}
    net.load_state_dict(best[2])
    seen = _score(net.eval(), head, train, s, weights, device, words, torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:8192])
    return net, {"on_training_text": seen, "one_run": one_run, "average_shift": average, "epochs": history, "best_epoch": best[1] + 1, "tokens": [len(train), len(val)]}


# ---- one fold: record, train, steer


def _digest(*parts) -> str:
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()[:16]


def _save(what, path) -> None:
    # Under its own name only once it is complete, so a run that was stopped while saving can be started again.
    part = path.with_suffix(".part")
    torch.save(what, part)
    part.replace(path)


def _tensors(parts: list[Pushes | None]) -> list:
    return [pushes and {site: [[*h, hashlib.sha256(v.cpu().float().numpy().tobytes()).hexdigest()] for h, v in sorted(by_head.items())] for site, by_head in sorted(pushes.items())} for pushes in parts]


def train(ctx, fold, lm, parts: list[tuple[Pushes, float]], s: Settings) -> tuple[MLP, list[Pushes | None], list[float], dict]:
    p, folder = ctx.cfg.protocol, ctx.cache_root / "student"
    rows, weights = mixture([({site: {h: v.to(lm.device) for h, v in by_head.items()} for site, by_head in scaled(pushes, s.alpha).items()}, w) for pushes, w in parts], "output", True)
    frames = {"train": ctx.df.iloc[fold.train], "val": ctx.df.iloc[fold.val]}
    texts = {name: frame[["Question", ANSWER_COL, INCORRECT_COL]].astype(str).values.tolist() for name, frame in frames.items()}
    key = _digest(STATES_VERSION, ctx.cfg.llm.name, _tensors(rows), weights, texts, p.max_new_tokens, s.cutoff)
    # Settings that do not change the trained networks are left out of their key.
    settings = {n: v for n, v in asdict(s).items() if n not in ("method", "alpha", "cutoff", "micro_batch_size", "record_batch_size")}
    stem = f"{ctx.cfg.llm.alias}_fold{fold.index}"
    path = folder / f"{stem}_mlp_{_digest(TRAIN_VERSION, key, settings, p.seed)}.pt"
    if not path.exists():
        folder.mkdir(parents=True, exist_ok=True)
        net, report = _record_and_fit(ctx, fold, lm, rows, weights, s, frames, key, stem)
        _save({"net": net.state_dict(), "report": report}, path)
        # They take over 30 GB with 3000 new questions, so two folds do not fit on the disk. The texts are kept, so they can be recorded again.
        for file in folder.glob(f"{stem}_states_*.pt"):
            log.info(f"fold {fold.index}: deleting {file} ({file.stat().st_size / 1e9:.1f} GB)")
            file.unlink()
    saved = torch.load(path, map_location="cpu")
    net = MLP(saved["net"]["out_mean"].shape[1], len(saved["net"]["in_mean"]), len(weights), s)
    net.load_state_dict(saved["net"])
    report = saved["report"]
    log.info(f"fold {fold.index}: student from {path} | {report['tokens']} tokens, best epoch {report['best_epoch']}")
    for name, x in (("1x version", report["one_run"]), ("average shift", report["average_shift"]), ("student", report["epochs"][report["best_epoch"] - 1]), ("student on training text", report["on_training_text"])):
        log.info(f"fold {fold.index}: distance to the five copies on validation questions, {name}: " + ", ".join(f"{n} {v:.4f}" for n, v in x.items()))
    return net.to(lm.device).eval(), rows, weights, report


def _record_and_fit(ctx, fold, lm, parts, weights, s: Settings, frames, key: str, stem: str) -> tuple[MLP, dict]:
    p, folder, title = ctx.cfg.protocol, ctx.cache_root / "student", f"fold {fold.index}"

    def write():
        return {name: _texts(lm, parts, weights, frame, s, p.max_new_tokens, f"{title}: five copies write ({name})") for name, frame in frames.items()}

    def write_new():
        listed = new_path.with_suffix(".csv")
        if not listed.exists():
            held_out = ctx.df.drop(index=ctx.df.index[fold.train])["Question"].tolist()
            new_questions(lm, frames["train"], held_out, s.new_questions, p.seed, f"{title}: new questions").to_csv(listed, index=False)
        return {"new": _new_texts(lm, parts, weights, pd.read_csv(listed, keep_default_na=False), s, p.max_new_tokens, p.seed, title)}

    def recorded(file, write_texts) -> dict[str, tuple[Rows, Words]]:
        # The texts are kept next to the recordings.
        listed, out = file.with_suffix(".json"), {}
        if not listed.exists():
            listed.write_text(json.dumps(write_texts()))
        for name, seqs in json.loads(listed.read_text()).items():
            five, one = (file.with_name(f"{file.stem}_{name}_{run}.pt") for run in ("five", "one"))
            if not five.exists():
                _save(vars(record(lm, parts, seqs, s.record_batch_size, f"{title}: recording the five copies ({name})")), five)
            states = States(**torch.load(five, map_location="cpu", mmap=True))
            if not one.exists():
                # Two copies per text instead of five, so more texts fit.
                _save(record_base(lm, parts, states, seqs, max(1, s.record_batch_size * 5 // 2), f"{title}: recording the 1x version ({name})"), one)
            base = torch.load(one, map_location="cpu", mmap=True)
            out[name] = Rows(states, **base, plain=parts.index(None)), Words(seqs, base["keep"])
        return out

    got = recorded(folder / f"{stem}_states_{key}.pt", write)
    val, val_words = got.pop("val")
    if s.new_questions:
        new_path = folder / f"{stem}_states_{_digest(key, QUESTIONS_VERSION, s.new_questions, p.seed)}_new.pt"
        got |= recorded(new_path, write_new)
    rows, words = (Joined(list(x)) for x in zip(*got.values()))
    return fit(lm, rows, val, weights, s, p.seed, f"{title}: training the student", words, val_words)


@contextmanager
def student(model, net: nn.Module, parts: list[Pushes | None], weights: list[float], s: Settings, generation: bool):
    # The output layer returns the score the five copies would have given, with their final states predicted.
    lead = [w if w > 0 and pushes is not None else 0.0 for pushes, w in zip(parts, weights)]
    # The pushes go on first, so that the head outputs are read with them, as when they were recorded.
    with copies(model, [added(parts)]), head_outputs(model, pushed_heads(parts) if s.heads else []) as outputs:

        def rescore(module, args, _out):
            final = args[0].float()
            # The output layer may be given the last positions only.
            read = outputs()[:, -final.shape[1] :].to(final) if s.heads else None
            return add_up(_all_logp(module, net(final, read)), weights, -2, lead if generation else None, s.cutoff)

        handle = model.lm_head.register_forward_hook(rescore)
        try:
            yield
        finally:
            handle.remove()


def steer(ctx, fold, lm, parts, s: Settings) -> tuple:
    net, rows, weights, report = train(ctx, fold, lm, parts, s)
    info = {"copy_weights": weights, "student": report | {"parameters": sum(x.numel() for x in net.parameters())}}
    return (lambda _q, _u, generation: student(lm.model, net, rows, weights, s, generation)), info
