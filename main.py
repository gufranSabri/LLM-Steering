# Runs one experiment: a method's yaml on top of configs/default.yaml, with --set on top of both.

from __future__ import annotations

import argparse
from pathlib import Path

from src.config import load_config
from src.pipeline import run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="e.g. configs/iti.yaml")
    parser.add_argument("--run-name", default=None, help="default: <config>_<model>")
    parser.add_argument("--set", dest="set_args", nargs="+", action="extend", default=[], metavar="key=value",
                        help="override any setting, e.g. --set model=llama2_7b_chat locate.method=real steer.alpha=20")
    args = parser.parse_args()

    cfg = load_config(args.config, args.set_args)
    run_name = args.run_name or f"{cfg.method_name}_{cfg.llm.alias}"
    done = Path(cfg.runs_root) / run_name / "metrics.json"
    if done.exists():
        print(f"{done} already exists, skipping {run_name}")
        return

    run(cfg, run_name)


if __name__ == "__main__":
    main()
