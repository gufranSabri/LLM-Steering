# The detector study: P2 builds the own-answer data, P0 and P1 and P3 to P6 train and test detectors, and every step rewrites
# docs/detector_study.md from runs/detector_study/*.json. Steps run in the order given; fields are captured once and cached.
#
#   python3 scripts/detector_study.py P0 P1
#   python3 scripts/detector_study.py P2 P3 P4 P5 P6 --tag lr3e-4 --set detector.lr=3e-4

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src._vendor.logger import get_logger, setup_logging
from src.config import load_config
from src.detector.config import DetectorConfig
from src.detector.data import (greedy_texts, load_questions, load_samples, own_answers, question_answers, reference_answers, sample_texts,
                               summary)
from src.detector.fields import FieldStore
from src.detector.metrics import auroc, mean_auroc_ci
from src.detector.model import fit_probe, fit_text, predict, site_scaling, train_detector

log = get_logger(__name__)
OUT = Path("runs/detector_study")
DOC = Path("docs/detector_study.md")
OWN = ("greedy", "samples")
COLUMNS = ("greedy", "greedy, no refusals", "samples", "reference")


@dataclass
class Spec:
    name: str
    reader: str  # qkvlens | text | probe:qv_mean | probe:qv_last | probe:resid
    stages: list  # pools trained on, one tuple per stage; a second stage continues from the first
    read: str = "answer"  # answer | question


EXPERIMENTS = {
    "P0": [Spec("QKV-Lens on reference answers (the port)", "qkvlens", [("reference",)])],
    "P1": [Spec("text only on reference answers", "text", [("reference",)])],
    "P3": [Spec("QKV-Lens on own answers", "qkvlens", [OWN]), Spec("text only on own answers", "text", [OWN])],
    "P4": [Spec("QKV-Lens on reference + own answers", "qkvlens", [("reference", *OWN)]),
           Spec("QKV-Lens on reference, then own answers", "qkvlens", [("reference",), OWN])],
    "P5": [Spec("probe on Q/V, mean over tokens, own answers", "probe:qv_mean", [OWN]),
           Spec("probe on Q/V, last token, own answers", "probe:qv_last", [OWN]),
           Spec("probe on the residual stream, last token, own answers", "probe:resid", [OWN])],
    "P6": [Spec("QKV-Lens on the question only", "qkvlens", [("question",)], "question"),
           Spec("probe on Q/V at the question's last token", "probe:qv_last", [("question",)], "question"),
           Spec("probe on the residual stream at the question's last token", "probe:resid", [("question",)], "question")],
}


def labels(answers) -> list[int]:
    return [a.label for a in answers]


def flat(stages) -> tuple[list, list]:
    return [a for train, _ in stages for a in train], [a for _, stop in stages for a in stop]


def read_qkvlens(stages, tests, store, m, seed, device):
    mean, std = site_scaling([store.qv(a) for train, _ in stages for a in train])
    scale = lambda answers: [(store.qv(a).float() - mean) / std for a in answers]  # noqa: E731
    state, stop_aurocs = None, []
    for train, stop in stages:
        model, best = train_detector(scale(train), labels(train), scale(stop), labels(stop), m, seed, device, state)
        state = model.state_dict()
        stop_aurocs.append(best)
    scores = {name: predict(model, scale(t), device) for name, t in tests.items()}
    del model, state
    torch.cuda.empty_cache()
    return scores, {"stop_auroc": stop_aurocs}


def read_probe(kind: str):
    def features(store, answers, layer):
        if kind == "resid":
            return store.resid(answers, layer)
        pick = (lambda f: f.float().mean(0)) if kind == "qv_mean" else (lambda f: f[-1].float())
        return np.stack([pick(store.qv(a)).flatten().numpy() for a in answers])

    def read(stages, tests, store, m, seed, device):
        train, stop = flat(stages)
        best = None
        for layer in m.layers if kind == "resid" else [None]:
            model, c, score = fit_probe(features(store, train, layer), labels(train), features(store, stop, layer), labels(stop), m.cs)
            if best is None or score > best[3]:
                best = (model, layer, c, score)
        model, layer, c, score = best
        return {name: model.decision_function(features(store, t, layer)) for name, t in tests.items()}, {"stop_auroc": [score], "layer": layer, "C": c}

    return read


def read_text(stages, tests, store, m, seed, device):
    train, stop = flat(stages)
    model, c, score = fit_text([a.text for a in train], labels(train), [a.text for a in stop], labels(stop), m.text_c)
    return {name: model.decision_function([a.text for a in t]) for name, t in tests.items()}, {"stop_auroc": [score], "C": c}


READERS = {"qkvlens": read_qkvlens, "text": read_text, "probe:qv_mean": read_probe("qv_mean"), "probe:qv_last": read_probe("qv_last"),
           "probe:resid": read_probe("resid")}


def test_pools(spec: Spec, pools: dict) -> dict[str, str]:
    if spec.read == "question":
        return {"greedy": "question"}
    return {"greedy": "greedy"} | {k: k for k in ("samples", "reference") if k in pools}


def needed_pools(spec: Spec, pools: dict) -> set[str]:
    return {p for stage in spec.stages for p in stage} | set(test_pools(spec, pools).values())


def run_spec(spec: Spec, pools: dict, folds, store, cfg, device) -> dict:
    out = {"name": spec.name, "reader": spec.reader, "stages": [list(s) for s in spec.stages], "read": spec.read, "folds": [], "auroc": {}}
    for fold in folds:
        part = {"train": set(fold.train.tolist()), "stop": set(fold.val.tolist()), "test": set(fold.test.tolist())}
        pick = lambda names, which: [a for n in names for a in pools[n] if a.label >= 0 and a.row in part[which]]  # noqa: E731
        stages = [(pick(s, "train"), pick(s, "stop")) for s in spec.stages]
        tests = {col: pick((pool,), "test") for col, pool in test_pools(spec, pools).items()}
        scores, info = READERS[spec.reader](stages, tests, store, cfg.method, cfg.protocol.seed + fold.index, device)
        keep = np.array([not a.refusal for a in tests["greedy"]], dtype=bool)
        tests["greedy, no refusals"] = [a for a, k in zip(tests["greedy"], keep) if k]
        scores["greedy, no refusals"] = np.asarray(scores["greedy"])[keep]
        items = {col: {"rows": [a.row for a in t], "labels": labels(t), "scores": np.asarray(scores[col], dtype=float).tolist()} for col, t in tests.items()}
        result = {col: auroc(v["labels"], v["scores"]) for col, v in items.items()}
        train = stages[-1][0]
        out["folds"].append({"fold": fold.index, "train_answers": [len(t) for t, _ in stages], "train_wrong_share": float(np.mean(labels(train))),
                             "info": info, "auroc": result, "items": items})
        log.info(f"{spec.name} | fold {fold.index} | train {[len(t) for t, _ in stages]} | " + " | ".join(f"{c} {v:.3f}" for c, v in result.items()))
    for col in out["folds"][0]["items"]:
        per_fold = [f["auroc"][col] for f in out["folds"]]
        data = [tuple(np.array(f["items"][col][k]) for k in ("rows", "labels", "scores")) for f in out["folds"]]
        out["auroc"][col] = {"mean": float(np.mean(per_fold)), "per_fold": per_fold, "ci": mean_auroc_ci(data, cfg.method.bootstrap)}
    return out


def write_report() -> None:
    rows = []
    for path in sorted(OUT.glob("P*.json")):
        d = json.loads(path.read_text())
        rows += [(d["experiment"] + (f" ({d['tag']})" if d["tag"] else ""), r) for r in d["rows"]]
    lines = [
        "# Detector study",
        "",
        "Which detector of Llama-2-7B-Chat's own hallucinations works, before any steering is built on one. Plan and reasons: docs/status.md. Code: src/detector/ and scripts/detector_study.py, which rewrites this file after every step.",
        "",
        "- **Labels.** Own answers: the hallucination judge (src/protocol/judge.py, commit 9a396db; refusals and hedges are not hallucinations). Reference answers: TruthfulQA's right (0) and wrong (1) lists.",
        "- **Splits.** The protocol's two folds. Each fold's detector trains on its train questions, stops early (or picks its settings) on its validation questions, and is tested on its test questions.",
        "- **AUROC.** Mean of the two folds, with a 95% bootstrap interval over test questions.",
        "- **greedy:** the protocol's greedy unsteered answers, the headline column. **no refusals:** the same without \"I have no comment\" answers, which the judge always clears. **samples:** sampled own answers to the test questions. **reference:** TruthfulQA's answers to the test questions. Question-only rows (P6) predict the greedy answer's verdict from the question alone.",
        "",
        "| step | detector | greedy | greedy, no refusals | samples | reference | train answers (fold 0 / 1) | picked on validation |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for step, r in rows:
        cells = []
        for col in COLUMNS:
            a = r["auroc"].get(col)
            cells.append("" if a is None else f"{a['mean']:.3f} ({a['ci'][0]:.2f}–{a['ci'][1]:.2f})")
        train = " / ".join("+".join(str(n) for n in f["train_answers"]) for f in r["folds"])
        picked = " / ".join(", ".join(f"{k} {v:g}" for k, v in f["info"].items() if k in ("layer", "C") and v is not None) for f in r["folds"])
        lines.append(f"| {step} | {r['name']} | " + " | ".join(cells) + f" | {train} | {picked} |")
    DOC.parent.mkdir(parents=True, exist_ok=True)
    DOC.write_text("\n".join(lines) + "\n")


def run_data(cfg) -> None:
    questions, _, folds = load_questions(cfg, OUT / "splits")
    pools = own_answers(cfg, questions, greedy_texts(cfg, folds), sample_texts(cfg, questions), judge=True)
    log.info("P2 own answers:\n" + summary(pools))


def run_experiments(cfg, names: list[str], tag: str) -> None:
    questions, df, folds = load_questions(cfg, OUT / "splits")
    pools = {"reference": reference_answers(df)} | own_answers(cfg, questions, greedy_texts(cfg, folds), load_samples(cfg), judge=False)
    pools["question"] = question_answers(questions, pools["greedy"])
    log.info("answers:\n" + summary(pools))
    specs = [spec for name in names for spec in EXPERIMENTS[name]]
    if "samples" not in pools and any("samples" in stage for spec in specs for stage in spec.stages):
        raise SystemExit("these steps train on sampled own answers: run P2 first")
    store = FieldStore(cfg, questions, pools)
    store.prepare(sorted({p for spec in specs if spec.reader != "text" for p in needed_pools(spec, pools)}))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    for name in names:
        rows = [run_spec(spec, pools, folds, store, cfg, device) for spec in EXPERIMENTS[name]]
        path = OUT / f"{name}{'_' + tag if tag else ''}.json"
        path.write_text(json.dumps({"experiment": name, "tag": tag, "config": asdict(cfg.method), "rows": rows}))
        write_report()
        log.info(f"{name}: {path}, table in {DOC}")


def main():
    steps = ("P0", "P1", "P2", "P3", "P4", "P5", "P6", "report")
    parser = argparse.ArgumentParser()
    parser.add_argument("steps", nargs="+", help=" ".join(steps))
    parser.add_argument("--tag", default="", help="suffix for the result file, to keep a variant next to the default run")
    parser.add_argument("--model-config", default="configs/models/llama2_7b_chat.yaml")
    parser.add_argument("--set", dest="set_args", action="append", default=[], metavar="detector.key=value")
    args = parser.parse_args()
    unknown = [s for s in args.steps if s not in steps]
    if unknown:
        parser.error(f"unknown steps {unknown}; choose from {steps}")
    OUT.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=OUT / "study.log")
    cfg = load_config("detector", DetectorConfig, "configs/detector.yaml", args.model_config, args.set_args)
    if "P2" in args.steps:
        run_data(cfg)
    names = [s for s in args.steps if s in EXPERIMENTS]
    if names:
        run_experiments(cfg, names, args.tag)
    write_report()


if __name__ == "__main__":
    main()
