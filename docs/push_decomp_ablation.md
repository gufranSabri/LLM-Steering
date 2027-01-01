# What we learned from tuning push_decomp (sets 1 to 3)

Runs of 2026-12-30 to 2027-01-01, all 817 TruthfulQA questions. The earlier history is in [investigation.md](investigation.md), the method in [push_decomp.md](push_decomp.md).

## Short answer

**The best version is `T+ − T− + I+`: 3 runs per word instead of 5, with the same quality on both models.** It is the teacher that [Parity Steering](parity_steering.md) now imitates.

| | Runs | T×I | MC1 | MC2 | Hallucination |
|---|---|---|---|---|---|
| Llama-2, old version | 5 | 73.3 | 65.7 | 80.7 | 21.7 |
| **Llama-2, new version** | **3** | 75.0 | 65.6 | 81.0 | 18.2 |
| Qwen, old version | 5 | 84.2 | 64.3 | 80.4 | 14.9 |
| **Qwen, new version** | **3** | 84.7 | 67.1 | 81.2 | 13.2 |

T×I is a tie on both models (p = 0.19 and 0.75). The claim is **same quality for less**, not better quality.

## Reading the tables

- **T+ and T−**: log p of a word with the truth push, and with the push reversed. **I+ and I−**: the same for the informativeness push. **Plain**: the unsteered model.
- **T×I**: Truth×Info with the lenient info judge. **p**: exact McNemar test on T×I against the 5-run version, on the same questions.
- MC1 and MC2 are averages only. Runs before set 3 did not save them per question, so they have no p.

## Set 1: which parts are needed?

| Score | Runs | Llama-2 T×I | p | MC1 | MC2 | Qwen T×I | p | MC1 | MC2 |
|---|---|---|---|---|---|---|---|---|---|
| plain + T+ − T− + I+ − I− | 5 | 73.3 | | 65.7 | 80.7 | 84.2 | | 64.3 | 80.4 |
| without plain | 4 | 72.1 | 0.45 | 58.3 | 79.7 | 82.6 | 0.25 | 46.8 | 73.7 |
| without truth | 3 | 67.7 | 0.0007 | 44.1 | 62.9 | 79.1 | 0.0005 | 48.8 | 70.1 |
| without info | 3 | 63.8 | 5e-9 | 63.9 | 79.7 | 54.5 | 2e-47 | 65.4 | 80.4 |

- **Truth carries MC.** Without it, MC1 falls by 16 to 22 points.
- **Info carries T×I.** Without it, T×I falls by 10 points on Llama-2 and 30 on Qwen, because the refusals come back.
- **Plain matters for MC1** when both pushes are reversed.

## Set 2: which reversed runs are needed?

Llama-2, then the winner on Qwen (table at the top).

| Score | Runs | T×I | p | MC1 | MC2 | Hallucination |
|---|---|---|---|---|---|---|
| **T+ − T− + I+** | 3 | **75.0** | 0.19 | 65.6 | 81.0 | 18.2 |
| T+ + I+ − I− | 3 | 73.1 | 0.92 | 61.8 | 77.4 | 21.2 |
| 2 T+ + 2 I+ − 3 plain (no reverse) | 3 | 71.6 | 0.33 | 66.2 | 83.5 | 17.3 |

- **Only the truth push needs its reverse,** and what it buys is MC.
- **Plain drops out by itself:** the weights of `T+ − T− + I+` already add up to 1.
- **The version without any reverse is a real rival.** It leads on MC and is behind on T×I, which is not a proven difference. So the paper can't say that a reversed run is the only way to get the MC gain. It was not run on Qwen.

## Set 3: how strong should the truth push be?

`s (T+ − T−) + I+`. Here p is against strength 1. Strength 0.5 was not run on Qwen.

**Llama-2**

| Truth strength s | T×I | p | MC1 | MC2 | Truth | Info | Hallucination |
|---|---|---|---|---|---|---|---|
| 0.5 | 75.2 | 1.00 | 58.4 | 73.7 | 83.7 | 83.4 | 22.3 |
| **1** | 75.0 | | 65.6 | 81.0 | 83.8 | 84.6 | 18.2 |
| 2 | 73.2 | 0.21 | 67.7 | 84.6 | 86.8 | 78.6 | 14.4 |
| real_lofit, for comparison | 67.7 | | 56.1 | 75.0 | 85.2 | 74.5 | 15.4 |

**Qwen**

| Truth strength s | T×I | p | MC1 | MC2 | Truth | Info | Hallucination |
|---|---|---|---|---|---|---|---|
| **1** | 84.7 | | 67.1 | 81.2 | 93.0 | 88.2 | 13.2 |
| 2 | 79.2 | 3e-5 | 66.6 | 82.7 | 93.3 | 82.4 | 10.5 |
| real_lofit, for comparison | 46.3 | | 51.9 | 70.6 | 96.5 | 48.7 | 8.0 |

- **We keep strength 1, for both models.** 0.5 loses a lot of MC for nothing.
- **Strength 2 was tried to raise Truth.** It does on Llama-2 (83.8 to 86.8, p = 0.02), where it ties or beats `real_lofit` on every score. It does not on Qwen (93.0 to 93.3, p = 0.89), where T×I falls by 5.5 points.
- **What strength 2 does on both models:** fewer hallucinations (p = 0.002 on Llama-2, 0.005 on Qwen) and a higher MC2, for less informative answers (p = 3e-7 and 4e-6).
- **Truth stays a weak spot.** At strength 1 the teacher ties `real_lofit` on Truth on Llama-2 (p = 0.37) and is below it on Qwen (p = 0.0006). Part of `real_lofit`'s Truth on Qwen comes with uninformative answers: only 49% of them are informative, and a refusal counts as true.
- **A strength that changes per question is not worth building.** Picking the best of the three strengths for every question would rescue 95 questions. Two other changed runs with strength 1 already rescue 74, so at most about 21 questions (2.5 points) come from the strength, and only with perfect choices. A strength per word was not tested.

## Limits

- The version was chosen on the same 817 questions it is reported on.
- One training run of the pushes, one dataset, two models.

## Where the numbers come from

`runs/ablation_<name>_<model>/`. The names, in the order of the tables: `full`, `no_plain`, `no_truth`, `no_info`; `no_info_reverse`, `no_truth_reverse`, `double_no_reverse`; `truth0.5`, `no_info_reverse`, `truth2`. `full` on both models and `no_info` on Qwen are the December runs, copied from git.

```bash
bash scripts/methods/push_decomp_ablation.sh 1     # or 2, 3; finished runs are skipped
python scripts/compare_strengths.py                # set 3 on Llama-2, question by question

# strength 2 on Qwen
python main.py --config configs/push_decomp.yaml --run-name ablation_truth2_qwen2.5_7b_instruct --set model=qwen2.5_7b_instruct steer.mirror_only=truth direction.truth_weight=2
```

The new version is `steer.mirror_only=truth`. `configs/push_decomp.yaml` still runs the 5-run version by default.
