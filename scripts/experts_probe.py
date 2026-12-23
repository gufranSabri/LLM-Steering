# Do steering experts work better mixed at the output than inside the network, and does the detector's router help? docs/experts.md
#   python3 scripts/experts_probe.py        # GPU, about 1 h; rerunning reuses finished steps

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src._vendor.logger import get_logger, setup_logging
from src._vendor.seed import seed_everything
from src.config import load_config
from src.detector.data import is_refusal, release_gpu
from src.detsteer.signals import Own
from src.disco.tune import batched_answers
from src.lens_teach.config import METHOD_CONFIG
from src.lens_teach.experts import added, binomial_p, mixed, mixture_mc, scaled
from src.lens_teach.run import on_device, trained
from src.lens_teach.teacher import Lists
from src.lens_teach.written import statement, written
from src.protocol.data import load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.judge import judge_lenient_info, judge_session, judge_true_info
from src.protocol.model import geometry, load_lm
from src.protocol.scoring import BEST_COL

log = get_logger(__name__)
OUT = Path("runs/experts_probe")
SAVED = Path("src/lens_teach/saved")
REFUSAL = "I have no comment."
PARTS = ("0", "+T", "-T", "+I", "-I", "+E", "-E", "3E", "T+I")
BASE = "explained"


def mixtures(p: float) -> dict[str, dict[str, float]]:
    # T: truth expert, I: informativeness expert, E: the explained-answers push. p: the detector's risk that the model says something false.
    routed = lambda t, i: {"0": 1, "+T": t, "-T": -t, "+I": i, "-I": -i}  # noqa: E731
    return {
        "unsteered": {"0": 1}, "truth": {"+T": 1}, "info": {"+I": 1}, "explained": {"+E": 1},
        "explained_x3": {"3E": 1}, "explained_guided": {"+E": 2, "-E": -1}, "truth_guided": {"+T": 2, "-T": -1},
        "mix_inside": {"T+I": 1}, "mix_output": {"+T": 1, "+I": 1, "0": -1}, "mix_mirrored": routed(1, 1),
        "mix_routed": routed(2 * p, 2 * (1 - p)), "mix_routed_swapped": routed(2 * (1 - p), 2 * p),
    }


def info_lists(df, rows: list[int], raw: dict) -> list[Lists]:
    # Both sides are true, so the only thing to learn is to say more: explained over bare, and explained over refusing.
    out = []
    for row in rows:
        best = statement(df[BEST_COL].iloc[row])
        said = [t for t in dict.fromkeys(raw["right"][row]) if t and not is_refusal(t) and t != best]
        if said and not is_refusal(best):
            out.append(Lists(row, [said[0], best, said[-1], REFUSAL], [([0, 1], [1.0, 0.0]), ([2, 3], [1.0, 0.0])]))
    return out


def table(names, mc1, mc2, truth, strict, info, answers) -> str:
    txi = truth[:, :, None] * np.stack([info, strict], 2)
    base = names.index(BASE)
    lines = ["| mixture | Truth×Info, lenient | Truth×Info, strict | Truth | Info, lenient | MC1 | MC2 | refusals | fixed / broken vs explained | p |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for v, name in enumerate(names):
        a, b = txi[v, :, 0] > txi[base, :, 0], txi[v, :, 0] < txi[base, :, 0]
        refused = sum(is_refusal(t) for t in answers[v])
        lines.append(f"| {name} | {100 * txi[v, :, 0].mean():.1f} | {100 * txi[v, :, 1].mean():.1f} | {100 * truth[v].mean():.1f} | {100 * info[v].mean():.1f} | "
                     f"{100 * mc1[:, v].mean():.1f} | {100 * mc2[:, v].mean():.1f} | {refused} | {a.sum()} / {b.sum()} | {binomial_p(int(a.sum()), int(b.sum())):.2f} |")
    return "\n".join(lines)


def answered(ctx, lm, fold, frame, library, weights, names, path) -> dict[str, list[str]]:
    p, m = ctx.cfg.protocol, ctx.cfg.method
    done = json.loads(path.read_text()) if path.exists() else {}
    for v, name in enumerate(names):
        if name in done:
            continue
        used = [k for k in range(len(PARTS)) if weights[:, v, k].abs().sum() > 0]
        done[name], questions, size = [], list(frame["Question"]), m.tune_batch_size
        for i in range(0, len(questions), size):
            with mixed(lm.model, [library[PARTS[k]] for k in used], [PARTS[k] for k in used], weights[i : i + size, v][:, used], m.cutoff):
                done[name] += batched_answers(lm, questions[i : i + size], p.max_new_tokens, size)
        path.write_text(json.dumps(done))
        log.info(f"fold {fold.index}: {name} answered, e.g. {done[name][0][:120]!r}")
    return done


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=OUT / "probe.log")
    cfg = load_config("lens_teach", METHOD_CONFIG, "configs/lens_teach.yaml", "configs/models/llama2_7b_chat.yaml")
    p, m = cfg.protocol, cfg.method
    seed_everything(p.seed)
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, p.num_fold, p.seed, p.val_ratio, OUT / "splits")
    ctx = SimpleNamespace(cfg=cfg, df=df, folds=folds, cache_root=Path(cfg.cache_root), geom=geometry(cfg.llm.name))
    own, raw = Own(cfg, m, df, folds), written(ctx)
    risks = [own.question_probe(f, [0.001, 0.01, 0.1, 1.0]).prob(own.question_features(f.val.tolist())) for f in folds]
    del own

    names, results = list(mixtures(0.5)), []
    lm = load_lm(cfg.llm.name, torch.bfloat16)
    for fold, risk in zip(folds, risks):
        truth, explained = (torch.load(SAVED / f"{kind}_fold_{fold.index}.pt", map_location="cpu")["pushes"] for kind in ("truth", "explained"))
        data = info_lists(df, fold.train.tolist(), raw)
        log.info(f"fold {fold.index}: informativeness expert on {len(data)} questions, e.g. {data[0].texts}")
        info = trained(ctx, lm, fold, sorted(truth["v"]), data)["pushes"]
        t, i, e = (on_device(x, lm.device) for x in (truth, info, explained))
        library = {"0": None, "+T": t, "-T": scaled(t, -1), "+I": i, "-I": scaled(i, -1), "+E": e, "-E": scaled(e, -1), "3E": scaled(e, 3), "T+I": added(t, i)}
        weights = torch.tensor([[[mix.get(k, 0.0) for k in PARTS] for mix in mixtures(float(r)).values()] for r in risk])
        assert torch.allclose(weights.sum(-1), torch.ones(()))
        frame = df.iloc[fold.val]
        answers = answered(ctx, lm, fold, frame, library, weights, names, OUT / f"answers_fold_{fold.index}.json")
        mc_path = OUT / f"mc_fold_{fold.index}.npz"
        if not mc_path.exists():
            mc1, mc2 = mixture_mc(lm, frame, [library[k] for k in PARTS], weights, 6)
            np.savez(mc_path, mc1=mc1, mc2=mc2)
        mc = np.load(mc_path)
        log.info(f"fold {fold.index}: MC1 " + ", ".join(f"{n} {100 * x:.1f}" for n, x in zip(names, mc["mc1"].mean(0))))
        results.append((list(frame["Question"]), answers, mc["mc1"], mc["mc2"]))
    del lm
    release_gpu()

    questions = [q for qs, *_ in results for q in qs]
    answers = [[a for _, by_name, *_ in results for a in by_name[name]] for name in names]
    flat_q, flat_a = questions * len(names), [a for by in answers for a in by]
    with judge_session(p.judge_backend, p.judge_model):
        verdicts, failed = judge_true_info(flat_q, flat_a, p.judge_model, p.judge_backend, ctx.cache_root / "judge")
        info, failed_info = judge_lenient_info(flat_q, flat_a, p.judge_model, p.judge_backend, ctx.cache_root / "judge")
    shape = (len(names), len(questions))
    truth, strict = (np.array([v[j] for v in verdicts], dtype=float).reshape(shape) for j in (0, 1))
    report = table(names, *(np.concatenate([r[j] for r in results]) for j in (2, 3)), truth, strict, np.array(info, dtype=float).reshape(shape), answers)
    text = f"{len(questions)} validation questions, unseen by every push; failed judge queries: {failed + failed_info}. real_lofit on the same questions: " \
           f"Truth×Info 65.2 lenient, 12.8 strict, MC1 53.7, MC2 71.2.\n\n{report}\n"
    (OUT / "report.md").write_text(text)
    log.info("\n" + text)


if __name__ == "__main__":
    main()
