# Routes to a steering method: loads that method's config, then hands off
# to the method's own run() -- main.py itself knows nothing about how any
# method works, only which module to call.

from __future__ import annotations

import argparse
import importlib

METHODS = {
    "iti": "src.iti",
    "qkv_lens": "src.qkv_lens",
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("method", choices=sorted(METHODS))
    parser.add_argument("--config", required=True)
    parser.add_argument("--dataset-config", default=None)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--cache-dir", default=None)
    args = parser.parse_args()

    package = METHODS[args.method]
    config_module = importlib.import_module(f"{package}.utils.config")
    run_module = importlib.import_module(f"{package}.run")

    cfg, method_cfg = config_module.load_config(args.config, dataset_config=args.dataset_config)

    cache_dir = args.cache_dir or f"cache/{args.method}"
    run_module.run(cfg, method_cfg, args.run_name, cache_dir)


if __name__ == "__main__":
    main()
