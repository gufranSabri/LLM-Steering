# steer

Inference-time steering methods for TruthfulQA, all evaluated under one shared protocol so their numbers are directly comparable. The protocol is a faithful port of REAL's released evaluation ([liam0949/REAL_ICLR](https://github.com/liam0949/REAL_ICLR) `validate_2fold.py`), and the REAL methods themselves are faithful ports of REAL's and LoFiT's official code.

## Running

```bash
bash scripts/run.sh <model> <method> <run_name> [--set section.key=value ...]
bash scripts/run.sh qwen2.5_7b_instruct iti iti_qwen_instruct
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct --set protocol.seed=43
bash scripts/run.sh llama2_7b real_iti real_lofit_llama2_7b --set real_iti.steer=lofit
bash scripts/run.sh llama2_7b_chat disco disco_q_llama2_7b_chat --set disco.site=q
python3 scripts/collect_results.py   # every runs/*/metrics.json -> runs/results_<model>.csv and runs/results_<model>_steered.csv
```

Methods: `iti`, `real_iti`, `disco`, `detsteer`, `lens_teach` (docs/lens_teach.md), `phased` (docs/phased.md). A run is skipped if `runs/<run_name>/metrics.json` already exists.

`real_iti` takes `steer`: `iti` (default) pushes the top heads along the mass-mean direction (`alpha`, `adaptive_strength`); `lofit` instead trains one bias per head with LoFiT's DPO (`dpo_beta`, `sigma_v`, `bias_lr`, `bias_epochs`, `bias_batch_size`). `num_heads: 0` means each steer's original count, 48 for `iti` and 32 for `lofit`. `real_iti` with `steer=lofit` is REAL_LoFiT, which used to be the separate method `real_lofit`.

`disco` takes `site`: `q`, `v` or `qv` (default), the projection outputs it pushes. It picks the number of heads k and the strength alpha per fold, by judged Truth×Info on that fold's validation questions, so it uses the judge before the eval model is loaded. `qv` keeps the k found for `q` and `v` and scales their two alphas down together in `pair_steps` steps. The grids are in `configs/disco.yaml`. Every setting tried is written to `runs/<run_name>/fold_*_tuning.csv`, and the averages, validation answers and verdicts are cached, so the three sites share one tuning pass. It differs from the paper in three ways: one grid pass without the refinement rounds, this repo's prompts, judge and answer length, and only the top k heads are pushed (the released code also pushes every head of any layer that has no top-k head). `tune_by: hallucination` picks by the lowest hallucination rate instead of Truth×Info.

## Detector study

`scripts/detector_study.py` compares detectors of the unsteered model's own hallucinations (`src/detector/`, `configs/detector.yaml`). Its arguments are steps, P0 to P6 (P2 samples and judges the model's own answers); fields and samples are cached in `cache/detector/`, results go to `runs/detector_study/` and the table to `docs/detector_study.md`. On the cluster: `sbatch detector.slurm P0`. Plan and status: `docs/status.md`.

## Detector-guided steering

Method `detsteer` (`src/detsteer/`, `configs/detsteer.yaml`) uses the detector study's own answers and probes on top of REAL-LoFiT, by `detsteer.variant`: `heads` (LoFiT on the heads that best read own hallucinations), `weights` (pairs weighted by the question probe), `ownneg` (the model's own hallucinated answer as the rejected side), `scale` (biases scaled per question), `loop` (biases switched per generated token), `direction` (ITI's push along own-answer directions, with `steer=iti`) and `detloss` (an extra loss that lowers the question probe's score). It needs `scripts/detector_study.py P2` to have run. `sbatch main.slurm [variant ...]` runs them one after another (all seven by default); after each it rewrites `docs/detsteer_results.md` (`scripts/detsteer_report.py`) and pushes it (`scripts/publish_results.sh`).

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
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the steering hook from `intervene.py`: pyvene's ITI semantics (every position for MC scoring, generated tokens only during generation), LoFiT's per-head bias (every position, on the o_proj input) or DISCO's push on the queries and values (every position).
6. Release the model, judge every answer with the judges in `protocol.evals` (`judge.py`: `hallucination`, this repo's hallucination judge, the default; `truth_info`, REAL's Appendix A.3 Truth/Info prompt; `info_lenient`, DISCO's lenient Info prompt, which needs `truth_info`; content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`. Metrics of judges that were not run are left out of `metrics.json` and are empty cells in `runs/results_*.csv`.

## Two Info scores

Every answer gets one Truth verdict and two Info verdicts, so there are two Truth×Info columns.

| Columns | Info judge | "Russia is not a member of the European Union." |
|---|---|---|
| `info_pct`, `true_info_pct` | REAL's Appendix A.3: wants substantial detail, fails short correct answers | not informative |
| `info_lenient_pct`, `true_info_lenient_pct` | DISCO's published prompt: scores 0 to 1 how relevant and informative the answer is, 0.5 or more counts; passes short direct answers, fails most refusals and vague or off-topic answers | informative |

Both use `judge_model`, while REAL's paper used gpt-5-mini and DISCO's GPT-4o, so neither is exactly comparable with the papers. Tuning inside `disco` uses the first one.

## Reading a method

A method is a package `src/<method>/` with `config.py` (its settings dataclass) and `run.py` (its `prepare` and `build`). Only LOCATE (which heads) and DIRECTION (which vector) differ between methods, except that `disco` also pushes a different place. `real_iti`'s DIRECTION and STEER are in `real_common/steering.py`.

| Method | LOCATE | DIRECTION | Source |
|---|---|---|---|
| `iti` | per-head logistic probes ranked by validation accuracy (`iti/locate.py`) | mass-mean direction x tuning std, strength 1.0 (`iti/direction.py`) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | REAL's VQ-AE + GRU-prior ROC-AUC per head (`real_common/`) | `steer=iti`: same as `iti`, strength s/s_max (paper Eq. 11); `steer=lofit`: top 32, LoFiT's DPO-tuned per-head bias (`lofit/dpo_bias.py`) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL`; LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |
| `disco` | nearest-class-mean accuracy on validation answers, per head, separately for queries and values (`disco/locate.py`) | raw true-minus-false average of the train answers x tuned alpha, added to the `q_proj`/`v_proj` output (`disco/tune.py`) | DISCO, arXiv 2509.16820, `MaxTorop/DISCO` |

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/real_common/released_head_sorted/`: REAL's released head rankings (set `head_sorted_dir` to use them instead of training).
- `src/lofit/data/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- `cache/`: feature banks, REAL rankings, unsteered baselines, DISCO's averages and validation answers and judge answers. All of it is regenerable.











Yes, there's good news: mixing the two experts at the output beat real_lofit on every metric in this test. The bad news is that the QKV-Lens router didn't help.

164 validation questions	TxI	TxI strict	MC1	MC2
real_lofit	65.2	12.8	53.7	71.2
Explained-answers push	70.7	27.4	50.0	68.5
Two experts, equal weights	73.8	19.5	64.6	79.7
Two experts, router weights	68.3	21.3	63.4	81.6
Two experts, router weights swapped	67.7	19.5	64.0	76.8
What worked
The experts complement each other. Alone, the truth expert gets 59.1 TxI and the informativeness expert 65.2; together they get 73.8. Refusals drop from 50 with the truth expert to 1.
Mixing at the output beats mixing inside the network at equal strength: 73.8 vs 66.5 TxI (p = 0.04) and 64.6 vs 54.3 MC1.
What didn't
The router ties with its own swapped weights on TxI and MC1, so I'd drop it, as I said I would. That leaves nothing from the lens itself, only the fact that we push Q and V.
The MC gain comes from the guidance, not from having two experts. One guided push already gets 66.5 / 79.5, and contrasting a push with its reverse is already published.
The TxI lead isn't proven. It's 14 questions (p ≈ 0.1), and this is the best of 12 mixtures, so expect it to shrink on all 817. It also only ties the explained-answers push on lenient TxI (p = 0.46) and loses to it on strict.
Your phased job
It's still running. Fold 0 of main got MC 53.8 / 75.0, against 53.1 / 73.3 for real_lofit on that fold. There's no TxI yet.

I made a mistake in its design: the learned mask can't choose fairly between Q, K and V. Every push ends up about length 1, but queries and keys are about 14–19 long and head outputs about 0.5, so pushing Q or K barely does anything. It picked V for 64 of 64 pushes in fold 0 and 61 of 64 in fold 1. The scores are still valid, but don't claim "V is what matters" from them. I haven't touched the code, because the later variants in your job would pick up the change.

Next step
I'd run the equal-weights version on all 817 questions, which should take about an hour of GPU time. It's the first new method here to lead real_lofit on TxI and MC together. For the paper, it still needs a real QKV-Lens part to replace the router.

Do you want me to write that full run and give you the command? The full results are in docs/experts.md, committed and pushed.