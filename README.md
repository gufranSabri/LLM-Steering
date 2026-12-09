# steer

Inference-time steering methods for TruthfulQA, all evaluated under one shared protocol so their numbers are directly comparable. The protocol is a faithful port of REAL's released evaluation ([liam0949/REAL_ICLR](https://github.com/liam0949/REAL_ICLR) `validate_2fold.py`), and the REAL methods themselves are faithful ports of REAL's and LoFiT's official code.

## Running

```bash
bash scripts/run.sh <method> <run_name> [--set section.key=value ...]
bash scripts/run.sh iti iti_qwen_instruct
bash scripts/run.sh real_iti real_iti_qwen_instruct --set protocol.seed=43
MODEL_CONFIG=configs/models/llama_7b.yaml bash scripts/run.sh iti iti_llama7b
python3 scripts/collect_results.py   # every runs/*/metrics.json -> runs/results.csv
```

Methods: `iti`, `real_iti`, `real_lofit`, `qkv_lens`. A run is skipped if `runs/<run_name>/metrics.json` already exists. `main.slurm` runs all four.

## Configs

- `configs/default.yaml` holds the model and the `protocol` section (folds, seed, token budget, `probe_data_fraction`, judge). It is shared by every method, which is what makes runs comparable.
- `configs/<method>.yaml` holds only that method's own settings (head budget, alpha, ...).
- `configs/models/<alias>.yaml` swaps the model.
- `--set section.key=value` overrides anything, e.g. `--set protocol.probe_data_fraction=0.5` or `--set iti.alpha=20`.

`probe_data_fraction` is the fraction of training data each method's head-selection model sees: ITI's probes (first fraction of rows, as REAL's release does with 0.5), REAL's VQ-AE + GRU scorer (REAL's own `data_p`), and qkv_lens's detector (a seeded subset of its training questions).

## The protocol (`src/protocol/`)

Every method runs through `runner.run_method`, which does the same thing for every method:

1. Load TruthfulQA from the official CSV aligned to HF order (`data.py`) and make the 2-fold splits with REAL's seeded train/val split.
2. Call the method's `prepare(ctx)` before the eval model is loaded: feature banks (`features.py`, fp16 last-token `o_proj` inputs), REAL rankings, detector training.
3. Load the eval model in fp32 with `validate_2fold.py`'s determinism settings (`model.py`).
4. Per fold: the unsteered baseline (cached in `cache/baselines/` and shared by every method), then the method's `build(ctx, fold, state, lm)`, which returns a `Steering`.
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the steering hook from `intervene.py`: pyvene's ITI semantics (every position for MC scoring, generated tokens only during generation) or LoFiT's per-head bias (every position).
6. Release the model, judge every answer (`judge.py`: REAL's Appendix A.3 Truth/Info prompt plus this repo's hallucination judge, content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`.

## Reading a method

A method is a package `src/<method>/` with `config.py` (its settings dataclass) and `run.py` (its `prepare` and `build`). Only LOCATE (which heads) and DIRECTION (which vector) differ between methods.

| Method | LOCATE | DIRECTION | Source |
|---|---|---|---|
| `iti` | per-head logistic probes ranked by validation accuracy (`iti/locate.py`) | mass-mean direction x tuning std, strength 1.0 (`iti/direction.py`) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | REAL's VQ-AE + GRU-prior ROC-AUC per head (`real_common/`) | same as `iti`, strength s/s_max (paper Eq. 11) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL` |
| `real_lofit` | REAL rankings, top 32 | LoFiT's DPO-tuned per-head bias (`real_lofit/dpo_bias.py`) | LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |
| `qkv_lens` | IG attribution of a QKV-Lens detector over the held-out val split, one cell per head (`qkv_lens/locate.py`) | per-question routed cluster pushes, (truthful answers' mean - untruthful answer) per cluster at ITI's size, in the detector's own space (`qkv_lens/direction.py`) | this repo; see `docs/qkv_lens.md` |
| `qkv_real` | per-head PCA + one small QKV-Lens detector per head (o_proj input and/or q_proj output), ranked by held-out AUROC (`qkv_real/locate.py`) | mass-mean direction x within-class std in the head's own space, uniform strength, alpha chosen on val (`qkv_real/run.py`) | this repo; see `docs/qkv_real.md` |

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/real_common/released_head_sorted/`: REAL's released head rankings (set `head_sorted_dir` to use them instead of training).
- `src/real_lofit/data/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- QKV-Lens `truthfulqa_mc2` dataset (`QKV-Lens/configs/truthfulqa_mc2/`): the qkv_lens detectors' training data. Every TruthfulQA MC2 choice is teacher-forced after the steering prompt with REAL's label (no generation, no judge). There is one field per source, `o` (the `o_proj` input, i.e. each head's attention output) and `q` (the `q_proj` output), each with one segment per query head for any model. `qkv_lens.sources` picks the detectors (`o`, `q` or `o,q`), and each steers in its own space with its own alpha (`alpha_o`, `alpha_q`). The first run that needs a source extracts its field and trains both fold detectors.
- qkv_real per-token head vectors (`$QKV_REAL_DATA_ROOT`, default `/scratch/ahmedubc/qkv_real_data`): every MC2 choice's answer tokens at the `o_proj` input or `q_proj` output, after REAL's bare prompt or the MC-scoring prompt, about 12 GB per site and prompt. The first run that needs one extracts it.
- `cache/`: feature banks, REAL rankings, unsteered baselines, judge answers, qkv_lens head selections and detector splits, qkv_real slot scores. All of it is regenerable.




Hypothesis:

H1 is the core test: per-head PCA plus detector, at REAL's own site (O, last token, bare prompt). It asks whether this locator alone can match REAL's heads. It needs no new extraction, because the protocol's existing feature bank (which ITI also uses) covers it.
H2: reading all answer tokens instead of the last one.
H3–H5: reading and steering Q, V, and K.
H6: how many PCA components k each head needs.
H7: ranking Q and V heads in one pool.
H8: reading with the steering prompt instead of the bare one.
H9: a direction taken from the detector's gradient.
H10: one detector over all heads, the original QKV-Lens form.