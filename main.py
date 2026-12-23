# Routes to a steering method: every method runs under the same shared protocol (src/protocol/), only LOCATE/DIRECTION differ.

from __future__ import annotations

import argparse
import importlib

from src.config import load_config

METHODS = ("iti", "real_iti", "disco", "detsteer", "lens_teach", "phased")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=METHODS)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--config", default=None, help="method config; default configs/<method>.yaml")
    parser.add_argument("--model-config", default=None, help="e.g. configs/models/qwen2.5_7b_instruct.yaml")
    parser.add_argument(
        "--set", dest="set_args", action="append", default=[], metavar="section.key=value",
        help="override any config value, e.g. --set iti.alpha=20 --set protocol.seed=43; applied last",
    )
    args = parser.parse_args()

    method_config = importlib.import_module(f"src.{args.method}.config").METHOD_CONFIG
    cfg = load_config(args.method, method_config, args.config or f"configs/{args.method}.yaml", args.model_config, args.set_args)
    importlib.import_module(f"src.{args.method}.run").run(cfg, args.run_name)


if __name__ == "__main__":
    main()
