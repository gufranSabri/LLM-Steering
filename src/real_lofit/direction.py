# DIRECTION for real_lofit: LoFiT's own Step 2 (Bias Tuning, Yin et al. 2024
# Sec 3 / Fig. 1), applied to REAL's selected heads instead of LoFiT's own
# Step-1 scaling-factor localization -- see src/real_lofit/dpo_bias.py for
# the actual DPO training loop this wraps.
#
# make_direction(...) binds this fold's training data and returns
# direction(llm, sites) -> dict[Site, Push], the exact signature
# SteeringLLM.run_fold() calls -- identical shape to every other method's
# DIRECTION, even though what runs underneath (a full gradient-trained DPO
# loop) is nothing like ITI/REAL's closed-form mass-mean math.

from __future__ import annotations

import numpy as np

from src.real_lofit.dpo_bias import build_dpo_pairs, train_dpo_bias
from src.wrapper import Push, Site


def make_direction(questions: list[dict], train_question_idxs: np.ndarray, real_lofit_cfg):
    # In-memory cache, keyed by the exact `sites` tuple passed in: run.py's
    # _generate_fold calls direction(llm, sites) explicitly AND
    # SteeringLLM.run_fold() calls it again internally (src/wrapper.py,
    # "pushes = self.direction_fn(self, sites)") for the very same fold.
    # Without this cache, DPO bias tuning -- a full 5-epoch gradient-trained
    # run from a fresh random bias init -- would run TWICE per fold,
    # producing two DIFFERENT trained bias vectors: one used for STEER
    # generation, a separate one used for MC1/MC2 eval. Caching makes both
    # calls return the exact same trained Push dict, as every other method
    # in this repo implicitly relies on (ITI's own DIRECTION is cheap and
    # deterministic enough that this was never visible as a bug there).
    cache: dict[tuple, dict[Site, Push]] = {}

    def direction(llm, sites: list[Site]) -> dict[Site, Push]:
        key = tuple(sites)
        if key not in cache:
            pairs = build_dpo_pairs(questions, train_question_idxs, real_lofit_cfg.seed)
            cache[key] = train_dpo_bias(
                llm, sites, pairs,
                beta=real_lofit_cfg.dpo_beta, sigma_v=real_lofit_cfg.sigma_v, lr=real_lofit_cfg.bias_lr,
                epochs=real_lofit_cfg.bias_epochs, batch_size=real_lofit_cfg.bias_batch_size,
                seed=real_lofit_cfg.seed,
            )
        return cache[key]

    return direction
