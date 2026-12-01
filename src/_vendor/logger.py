# Console + file logging, configured once.

from __future__ import annotations

import logging
import sys
from pathlib import Path

_CONFIGURED = False
_FMT = "%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"
_DATEFMT = "%H:%M:%S"

# Every logger inherits root's level unless given its own -- without this,
# setting root to INFO makes every HTTP/library call in these packages (one
# line per request, cache lookup, download, etc.) show up as "our" logs too.
# None of it is signal for a run's progress, so it's pinned to WARNING here,
# once, regardless of how many times setup_logging() runs.
_NOISY_LOGGERS = (
    "httpx", "httpcore", "openai", "urllib3", "filelock",
    "huggingface_hub", "transformers", "datasets", "fsspec",
)


def _quiet_third_party_loggers() -> None:
    for name in _NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)


def setup_logging(level: int = logging.INFO, log_file: str | Path | None = None) -> None:
    global _CONFIGURED
    root = logging.getLogger()
    root.setLevel(level)
    _quiet_third_party_loggers()

    if not _CONFIGURED:
        handler = logging.StreamHandler(sys.stdout)
        handler.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
        root.addHandler(handler)
        _CONFIGURED = True

    if log_file:
        path = Path(log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        fh = logging.FileHandler(path)
        fh.setFormatter(logging.Formatter(_FMT, datefmt=_DATEFMT))
        root.addHandler(fh)


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)


def log_stage(log: logging.Logger, stage: str) -> None:
    # A visually distinct section break for the pipeline's major stages
    # (activation capture, each fold's LOCATE/DIRECTION/STEER, each
    # evaluator) so a reader can skim run.log and see exactly where the run
    # is without parsing every line.
    bar = "=" * 70
    log.info(bar)
    log.info(stage)
    log.info(bar)
