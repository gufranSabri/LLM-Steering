# QKV-Lens method

QKV-Lens is identical to ITI in DIRECTION and STEER. The only thing that differs is LOCATE: instead of one fixed, global set of heads chosen once per fold (ITI), QKV-Lens picks a fresh set of heads for every individual test question, based on that question's own generated response.

## LOCATE (per instance, not global)

For each test question, before STEER runs:

1. Generate the question's unsteered response, capturing its own per-layer Q and K projection activations at the same time (`capture_all` in `src/_vendor/qkv_hooks.py` does both in one pass).
2. Build the `(T, L, M)` field a trained hallucination detector expects: `T` = number of generated tokens, `L` = number of transformer layers, `M` = number of segments per layer. For the shipped detector (`detectors/llama3.1_8b_truthfulqa/best.pt`), `M = 32`, which is exactly Llama-3.1-8B's number of attention heads — so each `M`-index in the Q channel is literally one Q-head.
3. Run Integrated Gradients through the detector (`src/qkv_lens/utils/attribution.py`), producing a signed saliency value for every `(token, layer, segment)` cell: how much that cell pushed the detector's hallucination logit up or down.
4. Collapse the token axis `T` into one `(L, M)` map, three ways to choose from (`collapse:` config key):
   - `first` — only the first generated token's saliency.
   - `last` — only the last generated token's saliency.
   - `average` — mean saliency across all generated tokens.
5. Pick the top-K `(layer, head)` cells by saliency magnitude in that collapsed map. K is `qkv_lens.num_heads`, same role as ITI's K.

This whole process repeats independently for every test question — two questions in the same fold can end up steering completely different heads, because each one's LOCATE is driven by what *that question's own generation* actually did.

## Where the saliency-picked heads get applied (`site_mode`)

Two choices, both using the same Q-channel saliency from step 4 above:

- **`o_proj` mode** (default): maps each picked `(layer, head)` to the exact same site ITI uses — `self_attn.o_proj.input`, sliced to that head's `head_dim`-wide span. This makes QKV-Lens's heads directly comparable to ITI's heads, since both methods end up pushing at the identical point in the model.
- **`qkv` mode**: maps each picked `(layer, head)` to `self_attn.q_proj.output` instead — the actual point the saliency was measured at, before `o_proj` recombines all heads together. Q-only: K is not used for site selection in either mode (see below).

## Why K doesn't contribute to site picking

The detector was trained with K's activations pooled down to the same `M=32` segments as Q, purely so the two channels could be stacked into one field. But Llama-3.1-8B uses grouped-query attention: K only has 8 real heads (width 1024), not 32. Squeezing K into 32 segments means each segment is a quarter of one real K-head — the segment boundaries don't correspond to anything meaningful on the K side. Rather than invent a different, weaker saliency signal for K (e.g. raw activation magnitude instead of a real gradient-based attribution) and mix it into the same top-K ranking as Q's real IG scores, K is left out of site selection entirely in both modes. It's still part of the detector's input (the detector needs it to compute an accurate hallucination probability, and that's what IG differentiates through) — it just never produces a head pick of its own.

## DIRECTION and STEER: unchanged from ITI

Once LOCATE has picked a question's `K` heads, everything downstream is exactly ITI's machinery, reused as-is (`src/qkv_lens/direction.py` is a two-line re-export of `src.iti.direction`):

- DIRECTION computes the same global mass-mean shift (`true_mean - false_mean` per head, scaled by `proj_val_std`) from the same labeled MC2 corpus ITI uses — this does not change per instance. A per-instance direction would have no independent truthful/false signal to anchor on (the only data available at that point is the single response about to be steered), so it would be circular.
- STEER is `SteeringLLM.run_fold`, the same generic hook-registration and push-application code every method shares.

## The actual difference this produces

Because LOCATE is global for ITI and per-instance for QKV-Lens, `SteeringLLM.run_fold` has to support two shapes of `locate_fn` output:

- ITI's `locate(llm) -> list[Site]` — one set of sites, reused for every test question in the fold.
- QKV-Lens's `locate(llm) -> {question_idx: (list[Site], unsteered_text)}` — a different set of sites per question, computed fresh each time (the unsteered text comes along for free since generating it was necessary to get that question's activations in the first place, so `run_fold` doesn't generate it a second time).

`run_fold` detects which shape it got (`isinstance(sites, dict)`) and branches accordingly; nothing else about STEER changes.

## Comparing the two methods' head choices

`src/analysis/head_agreement.py` measures how much QKV-Lens's per-instance picks agree with ITI's one global set, in `o_proj`-head space (so the comparison is apples-to-apples): it computes ITI's global top-K heads from a held-out slice of the MC2 corpus, then runs QKV-Lens's per-instance LOCATE on a separate, disjoint sample of test questions, and reports the Jaccard overlap between the global set and each instance's set, averaged across instances.
