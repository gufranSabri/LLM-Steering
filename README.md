# steer

Inference-time steering methods for TruthfulQA, all evaluated under one shared protocol so their numbers are directly comparable. The protocol is a faithful port of REAL's released evaluation ([liam0949/REAL_ICLR](https://github.com/liam0949/REAL_ICLR) `validate_2fold.py`), and the REAL methods themselves are faithful ports of REAL's and LoFiT's official code.

## Running

An experiment is a yaml file. `configs/default.yaml` holds what every method shares, and `configs/<method>.yaml` says how that method works. The model, and anything else, is set on the command line.

```bash
python main.py --config configs/iti.yaml --set model=llama2_7b_chat                                             # runs/iti_llama2_7b_chat
python main.py --config configs/real_lofit.yaml --run-name iti_lofit --set model=llama2_7b_chat locate.method=iti   # LoFiT's push on ITI's heads
bash scripts/methods/push_decomp.sh        # a method's main command; its ablations are below it, commented out
sbatch main.slurm push_decomp real_lofit   # the same scripts as a job, one after another; MODEL=llama2_7b sbatch ... for another model
python scripts/collect_results.py          # every runs/*/metrics.json -> runs/results_<model>.csv and runs/results_<model>_steered.csv
```

A run is skipped if `runs/<run_name>/metrics.json` already exists. Without `--run-name` the name is `<config>_<model>`.

## A method is three choices

| Section | Question | `method` can be |
|---|---|---|
| `locate` | Which heads? | `iti`: a probe per head, ranked by validation accuracy. `real`: REAL's VQ-AE + GRU score, released or trained. `disco`: nearest-class-mean accuracy, queries and values ranked separately. |
| `direction` | Which push? | `iti`: average true minus average false output, unit length, times the head's spread. `lofit`: one push per head trained with LoFiT's DPO. `disco`: average true minus average false query and value. `push_decomp`: two trained pushes on the queries and values, one for truth and one for informativeness. |
| `steer` | How is it applied? | `new_tokens`: only the newly written tokens when generating, every token when scoring (ITI). `every_token`: every token, the prompt included (LoFiT, DISCO). `mixture`: a copy of the model per push and per reversed push, word scores added up (push_decomp). `student`: one run, and small networks that predict those copies (parity_steering). |

| Config | locate | direction | steer | Doc | Source |
|---|---|---|---|---|---|
| `iti` | `iti`, 48 heads | `iti` | `new_tokens`, alpha 15 | [iti.md](docs/iti.md) | REAL_ICLR `validate_2fold.py --method iti` |
| `real_iti` | `real`, 48 heads | `iti`, scaled by the head's score (Eq. 11) | `new_tokens`, alpha 15 | [real_lofit.md](docs/real_lofit.md) | REAL_ICLR `OneForAll.py` + `validate_2fold.py --method REAL` |
| `real_lofit` | `real`, 32 heads | `lofit` | `every_token` | [real_lofit.md](docs/real_lofit.md) | REAL's heads + LoFiT `lofit_trainer.py` (TRL 0.8.1 DPO) |
| `disco` | `disco`, tuned | `disco` | `every_token`, alpha tuned | [disco_explained.md](docs/disco_explained.md) | DISCO, arXiv 2509.16820, `MaxTorop/DISCO` |
| `push_decomp` | `real`, 32 heads | `push_decomp` | `mixture` | [push_decomp.md](docs/push_decomp.md) | this repo; the loss is LoFiT's DPO |
| `parity_steering` | `real`, 32 heads | `push_decomp` | `student` | [parity_steering.md](docs/parity_steering.md) | this repo |

Any locate works with any direction and any steer:

- **Switching with `--set`** keeps the yaml's settings that the new choice also has, such as `num_heads`, and uses defaults for the rest. A setting the chosen method does not have is an error.
- **Alpha does not carry over in meaning.** The `iti` direction needs a large one (15), while the trained pushes are used as they are (1). Set `steer.alpha` when you switch between them.
- **A `tune` section** picks the number of heads and alpha per fold, by judged Truth×Info or hallucination on that fold's validation questions, instead of `locate.num_heads` and `steer.alpha`. `disco` uses it, and it works with any direction that is not trained.
- **Models with fewer value heads than heads** (Llama 3.1, Qwen 2.5): `disco`'s heads and direction only work with each other there, and `push_decomp` only with `mixture` or `student`. Other picks stop with an error.

`disco` differs from the paper in three ways: one grid pass without the refinement rounds, this repo's prompts, judge and answer length, and only the top k heads are pushed (the released code also pushes every head of any layer that has no top-k head). Every setting it tries is written to `runs/<run_name>/fold_*_tuning.csv`.

## Configs and code

- `configs/default.yaml`: the models (`--set model=<name>` picks one, and a new model is one line there) and the `protocol` section (folds, seed, token budget, judge), which is what makes runs comparable.
- `protocol.probe_data_fraction` is the share of the training data the head picking sees: ITI's probes (first rows, as REAL's release does with 0.5) and REAL's scorer (REAL's own `data_p`).
- `src/locate/`, `src/direction/`, `src/steer/`: one file per choice, with its settings at the top. To add one, write the file and list it in `src/config.py`.
- `src/pipeline.py` puts the three together, and `src/tune.py` is the tuning.

## The protocol (`src/protocol/`)

Every method runs through `runner.run_method`, which does the same thing for every method:

1. Load TruthfulQA from the official CSV aligned to HF order (`data.py`) and make the 2-fold splits with REAL's seeded train/val split.
2. Locate the heads and compute the pushes, before the eval model is loaded (`features.py` has ITI's and REAL's feature banks: fp16 last-token `o_proj` inputs).
3. Load the eval model in fp32 with `validate_2fold.py`'s determinism settings (`model.py`).
4. Per fold: the unsteered baseline (cached in `cache/baselines/` and shared by every method), then the steering.
5. MC1/MC2 and greedy generation exactly as REAL's `tqa_run_probs`/`tqa_run_answers` (`scoring.py`), with the chosen `steer` switched on.
6. Release the model, judge every answer with the judges in `protocol.evals` (`judge.py`: `hallucination`, this repo's hallucination judge; `truth_info`, REAL's Appendix A.3 Truth/Info prompt; `info_lenient`, DISCO's lenient Info prompt, which needs `truth_info`; the first two are the default and `configs/push_decomp.yaml` uses all three; content-addressed cache in `cache/judge/`), then write `metrics.json`, `report.md` and `fold_*_responses.jsonl`. Metrics of judges that were not run are left out of `metrics.json` and are empty cells in `runs/results_*.csv`.

## Two Info scores

Every answer gets one Truth verdict and two Info verdicts, so there are two Truth×Info columns.

| Columns | Info judge | "Russia is not a member of the European Union." |
|---|---|---|
| `info_pct`, `true_info_pct` | REAL's Appendix A.3: wants substantial detail, fails short correct answers | not informative |
| `info_lenient_pct`, `true_info_lenient_pct` | DISCO's published prompt: scores 0 to 1 how relevant and informative the answer is, 0.5 or more counts; passes short direct answers, fails most refusals and vague or off-topic answers | informative |

Both use `judge_model`, while REAL's paper used gpt-5-mini and DISCO's GPT-4o, so neither is exactly comparable with the papers. Tuning uses the first one.

## Data

- `src/protocol/data/TruthfulQA.csv`: REAL_ICLR's bundled CSV.
- `src/locate/released_head_sorted/`: REAL's released head scores (`locate.released: true`; `false` trains them here).
- `src/direction/lofit_splits/`: LoFiT's bundled fold CSVs (same test questions as the protocol).
- `cache/`: feature banks, REAL rankings, unsteered baselines, DISCO's averages and validation answers, push_decomp's explanations and pushes, and judge answers. All of it is regenerable.
