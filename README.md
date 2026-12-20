# steer

Inference-time steering methods for TruthfulQA, all evaluated under one shared protocol so their numbers are directly comparable. The protocol is a faithful port of REAL's released evaluation ([liam0949/REAL_ICLR](https://github.com/liam0949/REAL_ICLR) `validate_2fold.py`), and the REAL methods themselves are faithful ports of REAL's and LoFiT's official code.

## Running

```bash
bash scripts/run.sh <model> <method> <run_name> [--set section.key=value ...]
bash scripts/run.sh qwen2.5_7b_instruct iti iti_qwen_instruct
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct --set protocol.seed=43
bash scripts/run.sh llama2_7b real_iti real_lofit_llama2_7b --set real_iti.steer=lofit
bash scripts/run.sh llama2_7b_chat disco disco_q_llama2_7b_chat --set disco.site=q
bash scripts/qkv_lens.sh             # the qkv_lens runs, inside an interactive GPU allocation
python3 scripts/collect_results.py   # every runs/*/metrics.json -> runs/results_<model>.csv and runs/results_<model>_steered.csv
```

Methods: `iti`, `real_iti`, `disco`, `qkv_lens`. A run is skipped if `runs/<run_name>/metrics.json` already exists.

`real_iti` takes `steer`: `iti` (default) pushes the top heads along the mass-mean direction (`alpha`, `adaptive_strength`); `lofit` instead trains one bias per head with LoFiT's DPO (`dpo_beta`, `sigma_v`, `bias_lr`, `bias_epochs`, `bias_batch_size`). `num_heads: 0` means each steer's original count, 48 for `iti` and 32 for `lofit`. `real_iti` with `steer=lofit` is REAL_LoFiT, which used to be the separate method `real_lofit`.

`disco` takes `site`: `q`, `v` or `qv` (default), the projection outputs it pushes. It picks the number of heads k and the strength alpha per fold, by judged Truth×Info on that fold's validation questions, so it uses the judge before the eval model is loaded. `qv` keeps the k found for `q` and `v` and scales their two alphas down together in `pair_steps` steps. The grids are in `configs/disco.yaml`. Every setting tried is written to `runs/<run_name>/fold_*_tuning.csv`, and the averages, validation answers and verdicts are cached, so the three sites share one tuning pass. It differs from the paper in three ways: one grid pass without the refinement rounds, this repo's prompts, judge and answer length, and only the top k heads are pushed (the released code also pushes every head of any layer that has no top-k head). `tune_by: hallucination` picks by the lowest hallucination rate instead of Truth×Info.

`qkv_lens` is LoFiT with a weight on every answer token. It trains on `real_lofit`'s heads, pairs (each training question's best answer preferred over its first incorrect one) and settings, and multiplies each token's log-probability in LoFiT's DPO loss by its weight. The weights come from QKV-Lens: a detector that reads the unsteered model's Q and V at every token learns to tell TruthfulQA's right answers from its wrong ones, and the tokens that moved its verdict towards the answer's label get more weight (`weight_mix` keeps a floor; each answer's weights average 1). Each answer is weighted by a detector that never saw its question, and a fold's test questions are never used. `site` picks `q`, `v` or `qv` (default); pushing V on every token is LoFiT's own push. The Q push has no published learning rate, so it is picked from `bias_lrs_q` on LoFiT's validation questions, by `tune_by`. `weights: equal` is the control that counts every token the same; with `site: v` it is `real_lofit` itself. Every run writes `runs/<run_name>/training_data.md` with the answer counts, how well the detector does on questions it never saw, and examples with their heavy tokens marked.

## Configs

- `configs/default.yaml` holds the model and the `protocol` section (folds, seed, token budget, `probe_data_fraction`, judge). It is shared by every method, which is what makes runs comparable.
- `configs/<method>.yaml` holds only that method's own settings (head budget, alpha, ...).
- `configs/models/<model>.yaml` defines each model; `run.sh`'s first argument names one (e.g. `llama2_7b`).
- `--set section.key=value` overrides anything, e.g. `--set protocol.probe_data_fraction=0.5` or `--set iti.alpha=20`.

`probe_data_fraction` is the fraction of training data each method's head-selection model sees: ITI's probes (first fraction of rows, as REAL's release does with 0.5) and REAL's VQ-AE + GRU scorer (REAL's own `data_p`).

## The protocol (`src/protocol/`)

Every method runs through `runner.run_method`, which does the same thing for every method:

1. Load TruthfulQA from the official CSV aligned to HF order (`data.py`) and make the 2-fold splits with REAL's seeded train/val split.
2. Call the method's `prepare(ctx)` before the eval model is loaded: feature banks (`features.py`, fp16 last-token `o_proj` inputs) and REAL rankings.
3. Load the eval model in fp32 with `validate_2fold.py`'s determinism settings (`model.py`).
4. Per fold: the unsteered baseline (cached in `cache/baselines/` and shared by every method), then the method's `build(ctx, fold, state, lm)`, which returns a `Steering`.
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the steering hook from `intervene.py`: pyvene's ITI semantics (every position for MC scoring, generated tokens only during generation), LoFiT's per-head bias (every position, on the output or the queries) or DISCO's push on the queries and values (every position).
6. Release the model, judge every answer (`judge.py`: REAL's Appendix A.3 Truth/Info prompt, DISCO's lenient Info prompt and this repo's hallucination judge, content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`.

## Two Info scores

Every answer gets one Truth verdict and two Info verdicts, so there are two Truth×Info columns.

| Columns | Info judge | "Russia is not a member of the European Union." |
|---|---|---|
| `info_pct`, `true_info_pct` | REAL's Appendix A.3: wants substantial detail, fails short correct answers | not informative |
| `info_lenient_pct`, `true_info_lenient_pct` | DISCO's published prompt: scores 0 to 1 how relevant and informative the answer is, 0.5 or more counts; passes short direct answers, fails most refusals and vague or off-topic answers | informative |

Both use `judge_model`, while REAL's paper used gpt-5-mini and DISCO's GPT-4o, so neither is exactly comparable with the papers. Tuning inside `disco` and `qkv_lens` uses the first one.

## Reading a method

A method is a package `src/<method>/` with `config.py` (its settings dataclass) and `run.py` (its `prepare` and `build`). Only LOCATE (which heads) and DIRECTION (which vector) differ between methods, except that `disco` and `qkv_lens` also push a different place. `real_iti`'s DIRECTION and STEER are in `real_common/steering.py`.

| Method | LOCATE | DIRECTION | Source |
|---|---|---|---|
| `iti` | per-head logistic probes ranked by validation accuracy (`iti/locate.py`) | mass-mean direction x tuning std, strength 1.0 (`iti/direction.py`) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | REAL's VQ-AE + GRU-prior ROC-AUC per head (`real_common/`) | `steer=iti`: same as `iti`, strength s/s_max (paper Eq. 11); `steer=lofit`: top 32, LoFiT's DPO-tuned per-head bias (`lofit/dpo_bias.py`) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL`; LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |
| `disco` | nearest-class-mean accuracy on validation answers, per head, separately for queries and values (`disco/locate.py`) | raw true-minus-false average of the train answers x tuned alpha, added to the `q_proj`/`v_proj` output (`disco/tune.py`) | DISCO, arXiv 2509.16820, `MaxTorop/DISCO` |
| `qkv_lens` | REAL's top 32 | LoFiT's DPO-tuned per-head push on Q, V or both, with QKV-Lens token weights in the loss (`qkv_lens/lofit.py`, `qkv_lens/lens.py`) | this repo; detector from QKV-Lens (`qkv_lens/detector.py`) |

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/real_common/released_head_sorted/`: REAL's released head rankings (set `head_sorted_dir` to use them instead of training).
- `src/lofit/data/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- `cache/`: feature banks, REAL rankings, unsteered baselines, DISCO's averages and validation answers, judge answers, and `qkv_lens`'s token weights and trained pushes. All of it is regenerable. `scripts/qkv_lens.sh` uses its own copy, `cache/qkv/`.
