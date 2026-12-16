# steer

Inference-time steering methods for TruthfulQA, all evaluated under one shared protocol so their numbers are directly comparable. The protocol is a faithful port of REAL's released evaluation ([liam0949/REAL_ICLR](https://github.com/liam0949/REAL_ICLR) `validate_2fold.py`), and the REAL methods themselves are faithful ports of REAL's and LoFiT's official code.

## Running

```bash
bash scripts/run.sh <model> <method> <run_name> [--set section.key=value ...]
bash scripts/run.sh qwen2.5_7b_instruct iti iti_qwen_instruct
bash scripts/run.sh qwen2.5_7b_instruct real_iti real_iti_qwen_instruct --set protocol.seed=43
bash scripts/run.sh llama2_7b real_iti real_lofit_llama2_7b --set real_iti.steer=lofit
python3 scripts/collect_results.py   # every runs/*/metrics.json -> runs/results.csv
```

Methods: `iti`, `real_iti`. A run is skipped if `runs/<run_name>/metrics.json` already exists.

`real_iti` takes `steer`: `iti` (default) pushes the top heads along the mass-mean direction (`alpha`, `adaptive_strength`); `lofit` instead trains one bias per head with LoFiT's DPO (`dpo_beta`, `sigma_v`, `bias_lr`, `bias_epochs`, `bias_batch_size`). `num_heads: 0` means each steer's original count, 48 for `iti` and 32 for `lofit`. `real_iti` with `steer=lofit` is REAL_LoFiT, which used to be the separate method `real_lofit`.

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
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the steering hook from `intervene.py`: pyvene's ITI semantics (every position for MC scoring, generated tokens only during generation) or LoFiT's per-head bias (every position).
6. Release the model, judge every answer (`judge.py`: REAL's Appendix A.3 Truth/Info prompt plus this repo's hallucination judge, content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`.

## Reading a method

A method is a package `src/<method>/` with `config.py` (its settings dataclass) and `run.py` (its `prepare` and `build`). Only LOCATE (which heads) and DIRECTION (which vector) differ between methods. `real_iti`'s DIRECTION and STEER are in `real_common/steering.py`.

| Method | LOCATE | DIRECTION | Source |
|---|---|---|---|
| `iti` | per-head logistic probes ranked by validation accuracy (`iti/locate.py`) | mass-mean direction x tuning std, strength 1.0 (`iti/direction.py`) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | REAL's VQ-AE + GRU-prior ROC-AUC per head (`real_common/`) | `steer=iti`: same as `iti`, strength s/s_max (paper Eq. 11); `steer=lofit`: top 32, LoFiT's DPO-tuned per-head bias (`lofit/dpo_bias.py`) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL`; LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/real_common/released_head_sorted/`: REAL's released head rankings (set `head_sorted_dir` to use them instead of training).
- `src/lofit/data/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- `cache/`: feature banks, REAL rankings, unsteered baselines, judge answers. All of it is regenerable.
- `cache/adhoc/<alias>/`, `cache/head_sets/<alias>/`, `analysis/<alias>/`: scores, steerable head sets and reports from `scripts/adhoc/` (model set by `MODEL_CONFIG`).
