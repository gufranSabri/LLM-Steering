# Trains several student networks (steer.net) on the same recordings, one fold at a time, and deletes a fold's recordings once its networks are done:
# together they do not fit on the disk. main.py with the same settings then finds the networks in cache/student. Networks that are there are skipped.
#
#   python scripts/train_students.py --nets mlp flow diffusion --set model=llama2_7b_chat steer.method=student steer.base=pushed

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src import pipeline
from src._vendor.logger import get_logger, log_stage, setup_logging
from src._vendor.seed import seed_everything
from src.config import load_config
from src.protocol.data import load_hf, load_truthfulqa_frame, prepare_folds
from src.protocol.model import eval_determinism, geometry, load_lm
from src.protocol.runner import Context
from src.steer import student

log = get_logger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/push_decomp.yaml")
    parser.add_argument("--nets", nargs="+", default=list(student.NETS), choices=student.NETS)
    parser.add_argument("--set", dest="set_args", nargs="+", action="extend", default=[], metavar="key=value")
    parser.add_argument("--only", nargs="+", default=[], metavar="net:key=value", help="settings for one of the networks, such as flow:steer.path=true")
    args = parser.parse_args()
    only = [x.split(":", 1) for x in args.only]
    if any(len(x) != 2 or x[0] not in args.nets for x in only):
        parser.error("--only takes net:key=value, for a network in --nets")
    cfgs = {net: load_config(args.config, [*args.set_args, f"steer.net={net}", *(x for name, x in only if name == net)]) for net in args.nets}
    cfg = cfgs[args.nets[0]]
    p, out_dir = cfg.protocol, Path(cfg.runs_root) / f"train_students_{cfg.llm.alias}"
    out_dir.mkdir(parents=True, exist_ok=True)
    setup_logging(log_file=out_dir / "run.log")
    seed_everything(p.seed)

    # The same steps as in src/protocol/runner.py, so that main.py looks for the same networks.
    df = load_truthfulqa_frame(list(load_hf("multiple_choice")["question"]))
    folds = prepare_folds(df, p.num_fold, p.seed, p.val_ratio, out_dir / "splits")
    ctx = Context(cfg, out_dir, Path(cfg.cache_root), df, folds, geometry(cfg.llm.name))
    directions = pipeline.prepare(ctx)
    ctx.eval_model_loaded = True
    lm = load_lm(cfg.llm.name, torch.float32)
    eval_determinism()
    for fold, direction in zip(folds, directions):
        for net, own in cfgs.items():
            log_stage(log, f"FOLD {fold.index}: {net}")
            student.train(ctx, fold, lm, direction.parts, own.method.steer)
            torch.cuda.empty_cache()
        student.drop_recordings(ctx, fold)
    log_stage(log, "TRAINING DONE")


if __name__ == "__main__":
    main()
