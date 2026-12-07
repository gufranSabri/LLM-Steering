# Routes to a steering method: loads that method's config, then hands off
# to the method's own run() -- main.py itself knows nothing about how any
# method works, only which module to call.

from __future__ import annotations

import argparse
import importlib

from src.config import coerce_overrides, parse_set_args

METHODS = {
    "iti": "src.iti",
    "qkv_lens": "src.qkv_lens",
    "real_iti": "src.real_iti",
    "real_lofit": "src.real_lofit",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--cache-dir", default=None)
    parser.add_argument(
        "--set", dest="set_args", action="append", default=[], metavar="section.key=value",
        help="Override any config value, e.g. --set iti.alpha=20 --set iti.num_heads=64. "
             "Repeatable; applied last, so these win over --config/--dataset-config.",
    )
    args = parser.parse_args()

    package = METHODS[args.method]
    config_module = importlib.import_module(f"{package}.utils.config")
    run_module = importlib.import_module(f"{package}.run")

    overrides = None
    if args.set_args:
        tree = parse_set_args(args.set_args)
        overrides = coerce_overrides(tree, config_module.SECTION_CLASSES)

    cfg, method_cfg = config_module.load_config(
        args.config, dataset_config=args.dataset_config, overrides=overrides
    )

    cache_dir = args.cache_dir or f"cache/{args.method}"
    run_module.run(cfg, method_cfg, args.run_name, cache_dir)


if __name__ == "__main__":
    main()
