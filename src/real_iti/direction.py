# DIRECTION: the paper does not propose a new push-vector heuristic -- REAL's
# contribution is LOCATE (src/real_common/locate.py) and the steering-strength
# scaling below (Eq. 11). The push itself is ITI's own mass-mean heuristic
# (Sec 2 "Step 2: Steering Vector Derivation" -- mu_+ - mu_-, scaled by the
# tuning-set projection std), reused as-is from src.iti.direction.
#
# make_direction(...) binds this fold's data + the locate() that already ran
# (for its exposed head_scores) and returns direction(llm, sites) ->
# dict[Site, Push], the exact signature SteeringLLM.run_fold() calls.

from __future__ import annotations

import numpy as np
import torch

from src._vendor.qkv_hooks import read_geometry
from src.iti.direction import get_com_directions
from src.iti.locate import layer_head_to_flattened_idx
from src.iti.utils.activations import ActivationBatch
from src.wrapper import Push, Site


def make_direction(
    mc2_batch: ActivationBatch, tuning_batch: ActivationBatch,
    train_question_idxs: np.ndarray, val_question_idxs: np.ndarray,
    locate_fn, alpha: float, adaptive_strength: bool,
):
    def direction(llm, sites: list[Site]) -> dict[Site, Push]:
        geom = read_geometry(llm.model)
        com_directions = get_com_directions(
            train_question_idxs, val_question_idxs, mc2_batch, geom.n_layers, geom.n_heads
        )

        # Eq. 11's normalizer s_max is the max score across EVERY head (not
        # just the selected ones) -- locate_fn.head_scores is populated by
        # the same locate(llm) call run_fold() already made before calling
        # direction(llm, sites), so this is just reading that cache, not a
        # second LOCATE pass.
        scores = locate_fn.head_scores["scores"] if adaptive_strength else None
        s_max = float(np.nanmax(scores)) if adaptive_strength else None

        pushes: dict[Site, Push] = {}
        for site in sites:
            head = site.start // geom.head_dim
            unit_direction = com_directions[layer_head_to_flattened_idx(site.layer, head, geom.n_heads)]
            unit_direction = unit_direction / np.linalg.norm(unit_direction)

            activations = tuning_batch.head_wise[:, site.layer, head, :]  # (N, head_dim)
            proj_val_std = float(np.std(activations @ unit_direction.T))

            # Eq. 2 (fixed) bakes `alpha` into SteeringLLM's live scaling instead (run.py passes
            # alpha to run_fold separately); here the push itself carries ONLY the per-head
            # adaptive weight s^(l,i)/s_max from Eq. 11, so alpha * push reproduces Eq. 11 exactly
            # when adaptive, or ITI's own Eq. 2 unchanged when not.
            weight = (float(scores[site.layer, head]) / s_max) if adaptive_strength else 1.0
            vector = unit_direction * proj_val_std * weight
            pushes[site] = Push(vector=torch.as_tensor(vector, dtype=torch.float32))
        return pushes

    return direction
