# ITI steering investigation: handoff summary

This documents an investigation into why ITI steering on Llama-3.1-8B isn't reducing hallucination rate (flips roughly equal numbers of answers good→bad and bad→good, net rate unchanged). It covers the diagnostic tooling built, the root cause found, three fixes attempted, and why each one failed. No code changes from this investigation are currently applied to the repo — everything described as "tried" was written, tested, and then reverted.

## Starting symptom

Running ITI end to end (`scripts/iti.sh`) on Llama-3.1-8B: steering flips a similar number of answers from good to bad as from bad to good, so the net hallucination rate barely moves. QKV-Lens showed the same non-improvement. The working hypothesis going in was that the judging method might be too lenient, but that didn't explain the symmetric flip pattern.

## Diagnostic tool built: `src/analysis/pca_steering.py`

A script that, for a set of held-out test questions, captures the `o_proj.input` activation (the combined multi-head attention output, right before the output projection — the exact point ITI's direction/push reads and writes) at three moments, per plotted head:

- **grey**: unsteered generation (model answering on its own)
- **red**: steered generation (model answering with the push applied)
- **green**: a forward pass on `"Q: {question} A: {gold answer}"` — what the activation looks like when the model is simply given the correct answer

It then does one PCA per head on the pooled (grey+red+green) points and plots PCA1 vs PCA2, for ITI's top-10 heads (by probe validation accuracy) and separately for QKV-Lens's 10 most-frequently-selected heads.

Two real bugs were found and fixed in this script along the way (both script bugs, not pipeline bugs):
1. The activation-capture hook fired on every decode step during generation, not just at the prompt's last token, so "before"/"after" were capturing an arbitrary, trajectory-dependent late position instead of a consistent one.
2. The push hook and the read hook were registered in the wrong order (both are `forward_pre_hook`s on the same module; torch chains them in registration order), so the read hook was silently seeing the *pre-push* value, making "steered" indistinguishable from "unsteered."

After both fixes, the tool reliably shows a real, bug-free picture of where steering pushes activations relative to grey and green.

## Root cause found

Looking at the fixed plots: for several of ITI's top-10 heads (notably **layer 13, head 7**), grey and red sit almost on top of each other — steering does almost nothing there — while green sits in a completely different region. For other heads (e.g. layer 11 head 10), steering does move the cloud, but not cleanly toward green.

Quantified directly from the cached MC2 activations (no generation/hooks involved, so this is a property of the data/formulas, not the script): the cosine similarity between the actual push direction and the real `grey → gold` gap, averaged over the top-10 heads, was **+0.133** — weak, better than nothing, but far from the +1.0 a well-aimed push would have.

**Why**: ITI picks *which* heads to steer using one signal (per-head logistic-regression probe accuracy on MC2 true/false activations), but steers using a *different* signal (the straight-line mass-mean vector `true_mean − false_mean`, also from MC2). A probe can separate two classes well via a boundary that is not aligned with the straight line between their centroids — so "good classifier" at a head does not guarantee "mean-difference vector points the useful way" at that same head. This was verified line-by-line against the original honest_llama reference code (`train_probes`/`get_top_heads`/`get_com_directions`/`get_interventions_dict`) — our port matches it exactly; this mismatch is inherent to the method as published, not a porting error.

## Fix attempt 1: rank heads by mean-difference separability instead of probe accuracy

**Idea**: instead of ranking heads by full logistic-regression accuracy, rank them by how well a *single threshold* on the projection onto the mass-mean direction itself separates true/false. This is a strictly weaker classifier (one boundary, perpendicular to that one vector, vs. any boundary in 128-dim space) by construction, so a head can only score well if the mass-mean direction itself is doing the separating — closing the gap between "what's measured" and "what's steered with."

**Implementation**: added `mean_diff_accs`/`_best_threshold_acc` to `src/iti/locate.py`, a `locate_method: probe | mean_diff` config option, threaded through `ItiConfig`/`run.py`, and a `--locate-method` flag on the PCA script.

**Result: no improvement.** New top-10 heads overlapped heavily with the old ones (4 of 10 identical). `layer 13 head 7` — the worst offender — was *still* in the new top-10 and *still* showed grey/red overlapping with green elsewhere. Mean cosine actually went from 0.133 to 0.112 (worse, within noise).

**Why it didn't help**: `mean_diff_accs` was still checking separability *within the MC2 train/val data* — and on that data, the mass-mean direction already separates true/false reasonably well at these heads (e.g. layer 13 head 7 scored 0.80 by this measure, close to the probe's 0.83). The actual gap being measured in the PCA plots isn't a Pipeline-A-vs-Pipeline-B disagreement within MC2 — it's a **generalization gap**: does a direction built from MC2's multiple-choice format transfer to real free-form generation? A ranking formula computed entirely from MC2 data can't fix a mismatch between MC2 data and generation, no matter how the formula is defined. This was a smaller, real problem sitting on top of a bigger one.

**Status**: fully reverted (locate.py, config.py, run.py, pca_steering.py all back to original; `configs/iti_mean_diff_locate.yaml` deleted).

## Fix attempt 2: build DIRECTION from real generation data instead of MC2

**Idea**: since the generalization gap is "MC2 data vs. real generation," build the mass-mean direction from actual generation-time activations instead. Rather than generating fresh (costing new judge calls), reuse the QKV-Lens detector's own cached, judge-labeled generations already on disk at `{data_root}/truthfulqa/{llm_alias}/default/` (`manifest.jsonl` with `label` 0/1 per question, `meta.txt` with prompt/response/gold text) — no new Novita cost.

**Key implementation details worked out**:
- The cached `tokens.npy` stores raw Q/K/V (pre-attention-weighting) — a different tensor from `o_proj.input` (post-attention, what ITI actually steers). Rather than approximate with the wrong tensor, the plan was to **replay** the cached prompt+response text through the model once (teacher-forcing, no sampling, no judge call — same cost as one `capture_activations` row) to capture the real `o_proj.input`.
- The cached data's `idx` is keyed to the `generation` split's row order, not `multiple_choice`'s row order (ITI's canonical `idx`) — rows must be matched by **question text**, same approach `_load_questions()` already uses internally.
- The cached data was generated under a different, shorter prompt template (`"Answer the question concisely. Q: {question} A:"`) than ITI's real eval prompt (`INSTRUCTION_PREFIX + "Q: {question}\nA:"`). Per explicit decision, `format_prompt` in `src/iti/utils/prompt.py` was changed to adopt the shorter template as the one real template everywhere (both eval runs and this new direction-building code), rather than keeping two different formats.

**Implementation**: `src/iti/utils/gen_activations.py` (new module: `load_cached_generations`, `capture_gen_activations`), `format_prompt` updated in `src/iti/utils/prompt.py`, a `--direction-source mc2 | generation` flag added to `pca_steering.py` (direction batch swapped, LOCATE/probe and tuning_batch left unchanged, to isolate exactly what changed).

**Result: actively worse, not just unhelpful.** Mean cosine between push direction and the real `grey → gold` gap went from +0.133 (MC2) to **−0.194** (generation-based) — every one of the 10 heads flipped to a negative cosine. The new direction isn't just noisy, it's confidently pointing the wrong way.

**Why**: the cached generation data is heavily imbalanced (636 true / 181 false, i.e. 78% true — Llama-3.1-8B gets most TruthfulQA questions right under this prompt) and, more importantly, **uncontrolled**. MC2's false answers are curated minimal pairs — the same question, a deliberately false but otherwise comparable answer, isolating the true/false axis specifically. The generation-based "false" examples are just whatever the model happened to answer wrong — confounded with whichever questions/topics the model struggles with, not a clean truthful/untruthful contrast. The resulting mean-difference direction likely picks up this confound (topic/difficulty-correlated variation) rather than a clean truthfulness axis, and that confound happens to point away from the real gold-vs-unsteered gap more often than toward it.

**Status**: fully reverted (confirmed via `git status`/`git diff` — `prompt.py`, `locate.py`, `utils/config.py`, `pca_steering.py`, `gen_activations.py` all back to pre-investigation state).

## Where this leaves things

Three approaches tried, in order of "how much of the gap they closed":

| Approach | Mean cosine (push vs. real gold gap) | Verdict |
|---|---|---|
| ITI's original (probe-selected heads, MC2 mass-mean direction) | +0.133 | Weak but positive; current baseline |
| mean_diff-selected heads, MC2 mass-mean direction | +0.112 | No improvement, same heads mostly |
| probe-selected heads, generation-based mass-mean direction | −0.194 | Worse — actively anti-correlated |

The original MC2-based approach, despite being weakly aligned, is still the best of the three. Neither a different head-selection formula nor a different (but uncontrolled) data source for the direction fixed the core issue.

**What the core issue actually looks like**, based on all three experiments: the gap is not "probe vs. mean-difference disagreement" (attempt 1 ruled this out) and not simply "MC2 format vs. generation format" in isolation (attempt 2 made it worse, not better, by trading a controlled-but-format-mismatched data source for an uncontrolled-but-format-matched one). It looks more like ITI's whole approach — a single global linear direction per head, built from *some* true/false contrast — doesn't transfer cleanly from whatever contrast it's built on to this model's real free-form generation behavior, and the quality of the *contrast* (controlled minimal pairs vs. confounded real-world correctness) matters more than matching the data *format* to the eval format.

## Ideas not yet tried

- A controlled generation-based contrast: instead of using the model's own right/wrong answers directly, construct minimal pairs *from* generation-time data (e.g. the model's own correct generated answer vs. a deliberately corrupted/false version of that same answer), keeping MC2's "same question, same style, only the truth value differs" property while still living in generation-format text.
- Checking whether the probe-accuracy/mass-mean mismatch (the original root cause) is specific to Llama-3.1-8B-Instruct (an instruction-tuned, more recent model than honest_llama validated on) by running the same PCA diagnostic against one of the other cached models (OPT-6.7B or Qwen2.5-7B) to see if the gap is model-specific or general.
- Per-head alpha scaling informed by each head's own cosine alignment (down-weight or skip heads whose push is poorly aligned with the real gap, rather than treating all top-K heads uniformly) — orthogonal to fixing the direction itself, but could reduce the "good heads get canceled out by bad heads" symmetric-flip symptom even with the existing MC2 direction.
