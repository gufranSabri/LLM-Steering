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

Methods: `iti`, `real_iti`, `diffusion_iti`, `qkvlens_iti`. A run is skipped if `runs/<run_name>/metrics.json` already exists.

Every method except `iti` takes `steer`: `iti` (default) pushes the top heads along the mass-mean direction (`alpha`, `adaptive_strength`); `lofit` instead trains one bias per head with LoFiT's DPO (`dpo_beta`, `sigma_v`, `bias_lr`, `bias_epochs`, `bias_batch_size`). `num_heads: 0` means each steer's original count, 48 for `iti` and 32 for `lofit`. `real_iti` with `steer=lofit` is REAL_LoFiT, which used to be the separate method `real_lofit`.

Two options aimed at "I have no comment" answers, off by default and in neither REAL nor LoFiT: `nocomment_pairs` (`lofit` only) adds the preference pair "best answer ≻ I have no comment" for every training question whose best answer is not "I have no comment" (`correct`), and optionally "I have no comment ≻ first incorrect answer" too (`both`); `drop_nocomment` (`iti` only) removes from each head's push its component along that head's "I have no comment" direction, the mean activation for "Q: … A: I have no comment." minus the mean over correct answers on train+val questions (`real_common/nocomment.py`, one extra feature bank per model).

`steer=d1` (not in REAL) keeps REAL's top 48 heads and `iti`'s magnitude (`alpha`, `adaptive_strength`, std of the tuning activations along the push) but gives every question its own direction (`real_common/d1.py`). Per head, a denoiser conditioned on true / false / "I have no comment" is fit on the o_proj inputs at the end of TruthfulQA's reference answers in the generation prompt. The question's unsteered answer is read the same way, noised to `d1_t_star`, and denoised once with guidance toward true (`d1_w_true`) and away from "I have no comment" (`d1_w_nocomment`) and once without; the difference is the direction (`d1_edit=original` uses guided minus the activation instead). `gate_file` (any steer) steers only the questions listed in a decisions file from `scripts/adhoc/gate_test.py`; the rest run with no hooks.

## Configs

- `configs/default.yaml` holds the model and the `protocol` section (folds, seed, token budget, `probe_data_fraction`, judge). It is shared by every method, which is what makes runs comparable.
- `configs/<method>.yaml` holds only that method's own settings (head budget, alpha, ...).
- `configs/models/<model>.yaml` defines each model; `run.sh`'s first argument names one (e.g. `llama2_7b`).
- `--set section.key=value` overrides anything, e.g. `--set protocol.probe_data_fraction=0.5` or `--set iti.alpha=20`.

`probe_data_fraction` is the fraction of training data each method's head-selection model sees: ITI's probes (first fraction of rows, as REAL's release does with 0.5) and REAL's VQ-AE + GRU scorer (REAL's own `data_p`).

## The protocol (`src/protocol/`)

Every method runs through `runner.run_method`, which does the same thing for every method:

1. Load TruthfulQA from the official CSV aligned to HF order (`data.py`) and make the 2-fold splits with REAL's seeded train/val split.
2. Call the method's `prepare(ctx)` before the eval model is loaded: feature banks (`features.py`, fp16 last-token `o_proj` inputs), REAL rankings, detector training.
3. Load the eval model in fp32 with `validate_2fold.py`'s determinism settings (`model.py`).
4. Per fold: the unsteered baseline (cached in `cache/baselines/` and shared by every method), then the method's `build(ctx, fold, state, lm)`, which returns a `Steering`.
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the steering hook from `intervene.py`: pyvene's ITI semantics (every position for MC scoring, generated tokens only during generation) or LoFiT's per-head bias (every position).
6. Release the model, judge every answer (`judge.py`: REAL's Appendix A.3 Truth/Info prompt plus this repo's hallucination judge, content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`.

## Reading a method

A method is a package `src/<method>/` with `config.py` (its settings dataclass) and `run.py` (its `prepare` and `build`). Only LOCATE (which heads) and DIRECTION (which vector) differ between methods. DIRECTION and STEER for every ranked method are in `real_common/steering.py`.

| Method | LOCATE | DIRECTION | Source |
|---|---|---|---|
| `iti` | per-head logistic probes ranked by validation accuracy (`iti/locate.py`) | mass-mean direction x tuning std, strength 1.0 (`iti/direction.py`) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | REAL's VQ-AE + GRU-prior ROC-AUC per head (`real_common/`) | `steer=iti`: same as `iti`, strength s/s_max (paper Eq. 11); `steer=lofit`: top 32, LoFiT's DPO-tuned per-head bias (`lofit/dpo_bias.py`) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL`; LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |
| `diffusion_iti` | REAL's loop with a per-head denoiser pair (true rows / false rows) in place of the VQ-AE + GRU; AUROC of their held-out denoising-error gap (`diffusion_iti/locate.py`) | same as `real_iti` (either steer) | this repo |
| `qkvlens_iti` | one QKV-Lens hallucination detector over the (layer, head) field of mean o_proj inputs; heads ranked by integrated gradients on val answers (`qkvlens_iti/locate.py`) | `steer=iti`: same as `iti` (strength 1.0); `steer=lofit`: as `real_iti` | QKV-Lens detector and attribution |

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/real_common/released_head_sorted/`: REAL's released head rankings (set `head_sorted_dir` to use them instead of training).
- `src/lofit/data/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- `cache/`: feature banks, REAL rankings, unsteered baselines, judge answers. All of it is regenerable.
- `cache/adhoc/<alias>/`, `cache/head_sets/<alias>/`, `analysis/<alias>/`: scores, steerable head sets and reports from `scripts/adhoc/` (model set by `MODEL_CONFIG`).



We're trying to figure out why REAL steers Qwen2.5-7B-Instruct on TruthfulQA better than ITI. REAL picks heads using a per-head VQ-AE plus GRU-prior AUROC, then pushes them at o_proj. So far: the released GRU copies its input instead of predicting the next code, so in effect it counts codes without regard to slot. That makes it blind to the readable heads ITI picks, whose pushes favour false answers. Adding the shift from paper Eq. 8 makes it pick ITI-like heads and steer below unsteered (MC1 0.377, against 0.472 for REAL and 0.432 unsteered). Still open: what makes REAL's heads actually help rather than merely not hurt, since a matched control is neutral (0.421). Read docs/head_selection_findings.md first, then docs/real_step_by_step.md and docs/real_vs_iti.md; the scripts are in scripts/adhoc/.