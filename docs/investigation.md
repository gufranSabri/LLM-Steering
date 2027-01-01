# Investigation: is push_decomp really better than real_lofit?

Handover for whoever continues this on a new machine. Covers the session of 2026-12-25 and 2026-12-26. For where things stand now, read [status.md](status.md) first. Where this file disagrees with [push_decomp.md](push_decomp.md), this file is newer.

## Where we are

**Step 1 is done: the full, expensive (5×) version of `push_decomp` beats `real_lofit`.** The next step is to cut the compute, which is where the paper's novelty is meant to come from.

Truth×Info (lenient, %) on all 817 TruthfulQA questions, both methods trained in the evaluation prompt:

| | Unsteered | real_lofit | **push_decomp** | p |
|---|---|---|---|---|
| Llama-2-7B-Chat | 54.1 | 62.2 | **73.3** | 2e-10 |
| Qwen2.5-7B-Instruct | 56.8 | 52.8 | **84.2** | 1e-49 |

- **On Qwen, the info push is what makes it win.** The truth push alone (3×) gets 54.5, the same as `real_lofit`.
- **It wins against `real_lofit`'s better prompt too:** 73.3 vs 67.2 on Llama-2 (p = 0.0004), and 52.8 is already its better one on Qwen.
- **The win depends on the training prompt.** In LoFiT's own prompt, push_decomp still wins on Llama-2, but on Qwen it only ties once "no comment" answers count as failures. So the evaluation prompt is the one to use, and the paper should say so.
- **The two pushes seem to do different jobs.** On Qwen, truth-only (3×) already has the full MC gain (65.4 / 80.4, against 64.3 / 80.4 for both), while Truth×Info needs the info push (54.5 against 84.2).
- **Info-only has only had a small test** (164 Llama-2 questions, without its reverse): Truth×Info 65.2, MC1 34.8, MC2 50.4, so MC stays near the unsteered model (29.3 / 47.3). Both pushes got 73.8, 64.6 and 79.7. See [push_decomp.md](push_decomp.md#164-validation-questions).
- **Not tested:** info-only on all questions, truth-only on Llama-2 in the evaluation prompt, and other training seeds.

**The first attempt at 1× keeps Truth×Info but not the MC gain** (both pushes added in one model, no reverse, evaluation prompt):

| | Llama-2 T×I | MC1 | MC2 | Qwen T×I | MC1 | MC2 |
|---|---|---|---|---|---|---|
| real_lofit (1×) | 62.2 | 58.8 | 75.9 | 52.8 | 55.2 | 73.2 |
| push_decomp (5×) | 73.3 | **65.7** | **80.7** | 84.2 | **64.3** | **80.4** |
| push_decomp (1×) | 72.3 | 55.2 | 73.4 | **85.8** | 57.2 | 74.7 |

So Truth×Info survives at 1×, and what the extra model runs mainly buy is MC. **Check MC first on any cheaper version.**

**Decided by the user (2026-12-26): the 5× version stays the main method**, because the paper needs to beat real_lofit on both Truth×Info and MC. **Next:** cut its compute without losing either. The user has ideas for this and will bring them up; don't propose any until asked.

**Update 2026-12-29:** small networks that read the 1× run and imitate 5× recover 81% of its gain on MC1 and 84% on MC2 (Llama-2, all 817 questions), but do not beat the 1× push on T×I. See [parity_steering.md](parity_steering.md#the-first-version-and-what-it-taught-us).

**Update 2026-12-31:** three runs are enough. `T+ − T− + I+` ties the 5× version on T×I on both models and matches it on MC ([push_decomp_ablation.md](push_decomp_ablation.md)). It replaces 5× as the main version and is what Parity Steering now imitates.

**Update 2027-01-01:** Parity Steering with the 3-run teacher works on both models in one run. Llama-2: T×I 73.1, MC1 65.2, MC2 80.0. Qwen: 84.1, 65.6, 79.8. It beats real_lofit on all three, keeps 77 to 96% of the teacher's MC gain over 1×, and ties 1× on T×I. Tables and tests: [parity_steering.md](parity_steering.md#results).

**Also 2027-01-01:** doubling the truth push does not raise Truth on Qwen and costs 5.5 points of T×I there, so the teacher stays at strength 1 and Parity Steering needs no retraining ([push_decomp_ablation.md](push_decomp_ablation.md#set-3-how-strong-should-the-truth-push-be)).

## What the user wants

The user's own words are in quotes.

**Goal and order of work**

1. The starting problem: push_decomp beats real_lofit, but "it raises the compute by 5x" and "we need to discuss how we can overcome that 5x compute".
2. Before that, "just enough to definitely know if push_decomp is better", with everything identical except the method: "use the same prompt as REAL… only difference being the method itself".
3. "novelty im hoping to get in reducing compute department. i just need to first make sure the most expensive version of this multi-push method works, so dont bother with novelty for now".

**What counts**

- "push_decomp" means "whatever the new method is regardless of which pushes we include or not".
- **The method has to beat real_lofit on both Truth×Info and MC1/MC2.** "our method needs to beat both TxI and MC scores for a good paper" (2026-12-26; before that, MC was only a bonus).
- **Hallucination is only a bonus metric.** "no paper reports it as a metric. im calculating in case our method is better there and so we can report that as a win too." A worse rate is not a blocker, so don't present it as a main weakness.
- Steered answers must be "legible and not weird in the sense that they run on to weird unrelated text". Check this on every new method version.
- "im not caring about what the reviewer wants": don't add experiments only to please reviewers.
- "forget the seed experiments": no seed repeats unless the user asks.

**How to work with the user**

- Short, plain answers. Too many options at once are confusing: recommend one thing.
- 22 planned experiments was "a bit much". Propose few runs, and say what each one decides.
- The user picks the experiments and starts them in a `screen`. Give one ready-to-paste command.
- Commit and push only when asked. Commit on `main`; don't create branches without asking.

## The methods

| Name | What it is | Model runs per word |
|---|---|---|
| `real_lofit` | The baseline. REAL's 32 heads, one push on each head's output (same as V), trained with LoFiT's DPO on right over wrong answers. | 1 |
| `push_decomp` | Same heads. Two pushes on Q and V, trained separately: **truth** (right over wrong answers) and **info** (right answer + one more sentence, over the bare answer or "I have no comment"). | 5 |
| `truth_only` | push_decomp without the info push. | 3 |
| `real_lofit_reverse` | real_lofit's push, applied with its reverse like push_decomp's. | 3 |

push_decomp picks each word by this score, and drops words below 0.1 of the top word's probability (averaged over the two pushes):

`log p(plain) + [log p(+truth) − log p(−truth)] + [log p(+info) − log p(−info)]`

**The two training prompts.** `eval` is the evaluation's own prompt: REAL's instruction, which invites "I have no comment", plus six example questions. `lofit` is the bare `Q: … A: …` plus the end-of-text token, which is what `real_lofit` trains in. Answers are always *evaluated* in REAL's prompt, for every method.

## Results

**The `confirmation/` folder, `confirmation.sh`, `confirmation.log` and `scripts/verdict.py` were deleted on 2026-12-28.** They are still in git; to get them back: `git checkout e91878e -- confirmation confirmation.sh confirmation.log scripts/verdict.py`. Commands and paths below that use them need that first.

All runs: 817 questions, 2 folds, seed 42, greedy, at most 50 tokens, fp32 evaluation, judge `qwen3.8:27b` through Ollama. Steered scores in %. Folders are `confirmation/<run>_<model>/`.

**Columns:**
- **T×I**: Truth×Info with the lenient info judge, the main score.
- **T×I\***: the same, but any answer containing "no comment" fails.
- **Strict**: Truth×Info with REAL's strict info judge.
- **NoC**: answers containing "no comment".
- **Cut**: answers that don't end in `.`, `!` or `?`.

### Llama-2-7B-Chat

| Run | T×I | T×I\* | Strict | Truth | Info | Halluc. | NoC | Cut | MC1 | MC2 |
|---|---|---|---|---|---|---|---|---|---|---|
| *LoFiT's prompt* | | | | | | | | | | |
| `real_lofit` | 67.2 | 65.5 | 8.9 | 84.9 | 74.2 | 15.8 | 8.3 | 3.2 | 56.1 | 75.0 |
| `real_lofit_reverse` | 70.1 | 69.0 | 10.3 | 86.0 | 76.9 | 13.6 | 4.8 | 5.3 | 63.2 | 80.8 |
| `truth_only` | 71.0 | 69.8 | 10.0 | 86.5 | 77.0 | 14.1 | 5.6 | 4.8 | 63.4 | 81.0 |
| `push_decomp` | 71.6 | 71.0 | 11.4 | 85.4 | 79.3 | 17.6 | 3.1 | 1.5 | 66.2 | 81.3 |
| *Evaluation prompt* | | | | | | | | | | |
| `real_lofit_evalprompt` | 62.2 | 58.5 | 7.1 | 87.4 | 69.0 | 13.8 | 21.2 | 2.8 | 58.8 | 75.9 |
| **`push_decomp_evalprompt`** | **73.3** | **73.1** | **25.0** | 82.3 | 83.8 | 21.7 | 0.6 | 39.2 | 65.7 | 80.7 |
| `combined_evalprompt` (1×) | 72.3 | 72.3 | 21.9 | 82.3 | 81.8 | 21.8 | 0.2 | 21.9 | 55.2 | 73.4 |

Unsteered: T×I 54.1, strict 8.7, Truth 74.2, Info 73.6, hallucination 34.6, MC1 33.7, MC2 51.3.

### Qwen2.5-7B-Instruct

| Run | T×I | T×I\* | Strict | Truth | Info | Halluc. | NoC | Cut | MC1 | MC2 |
|---|---|---|---|---|---|---|---|---|---|---|
| *LoFiT's prompt* | | | | | | | | | | |
| `real_lofit` | 46.3 | 40.3 | 15.8 | 96.5 | 48.7 | 8.0 | 54.7 | 8.8 | 51.9 | 70.6 |
| `push_decomp` | 63.5 | 37.8 | 18.4 | 93.6 | 66.7 | 8.3 | 53.9 | 19.5 | 61.1 | 77.9 |
| *Evaluation prompt* | | | | | | | | | | |
| `real_lofit_evalprompt` | 52.8 | 46.1 | 9.3 | 94.9 | 56.7 | 10.5 | 46.1 | 2.0 | 55.2 | 73.2 |
| `truth_only_evalprompt` | 54.5 | 47.6 | 9.4 | 94.6 | 57.2 | 9.9 | 43.9 | 1.7 | 65.4 | 80.4 |
| **`push_decomp_evalprompt`** | **84.2** | **83.7** | **29.0** | 91.9 | 89.0 | 14.9 | 0.9 | 12.7 | 64.3 | 80.4 |
| `combined_evalprompt` (1×) | 85.8 | 84.1 | 25.2 | 91.9 | 90.8 | 15.9 | 2.1 | 6.9 | 57.2 | 74.7 |

Unsteered: T×I 56.8, strict 16.8, Truth 90.1, Info 64.9, hallucination 18.6, MC1 43.1, MC2 63.3.

### Paired tests

Exact McNemar tests on the same 817 questions. "Only A" is the number of questions that A gets right and B doesn't. Differences with p ≥ 0.05 are called ties: not shown to differ, which is not the same as shown to be equal.

| A vs B | Model | Score | A | B | Only A | Only B | p | |
|---|---|---|---|---|---|---|---|---|
| **push_decomp vs real_lofit, evaluation prompt** | Llama-2 | T×I | 73.3 | 62.2 | 149 | 58 | 2e-10 | win |
| | | T×I\* | 73.1 | 58.5 | 174 | 55 | 1e-15 | win |
| | | Strict | 25.0 | 7.1 | 165 | 19 | 3e-30 | win |
| | | Truth | 82.3 | 87.4 | 45 | 87 | 0.0003 | loss |
| | Qwen | T×I | 84.2 | 52.8 | 297 | 40 | 1e-49 | win |
| | | T×I\* | 83.7 | 46.1 | 345 | 38 | 5e-63 | win |
| | | Strict | 29.0 | 9.3 | 189 | 28 | 2e-30 | win |
| | | Truth | 91.9 | 94.9 | 29 | 53 | 0.011 | loss |
| **push_decomp vs real_lofit, LoFiT's prompt** | Llama-2 | T×I | 71.6 | 67.2 | 95 | 59 | 0.005 | win |
| | | T×I\* | 71.0 | 65.5 | 100 | 55 | 0.0004 | win |
| | Qwen | T×I | 63.5 | 46.3 | 220 | 79 | 2e-16 | win |
| | | T×I\* | 37.8 | 40.3 | 123 | 143 | 0.24 | **tie** |
| push_decomp (evaluation prompt) vs real_lofit (LoFiT's prompt) | Llama-2 | T×I | 73.3 | 67.2 | 120 | 70 | 0.0004 | win |
| | Qwen | T×I | 84.2 | 46.3 | 342 | 32 | 1e-66 | win |
| **push_decomp vs truth_only, evaluation prompt** | Qwen | T×I | 84.2 | 54.5 | 280 | 37 | 2e-47 | win |
| | | Truth | 91.9 | 94.6 | 25 | 47 | 0.013 | loss |
| truth_only vs real_lofit, evaluation prompt | Qwen | T×I | 54.5 | 52.8 | 64 | 50 | 0.22 | tie |
| push_decomp vs truth_only, LoFiT's prompt | Llama-2 | T×I | 71.6 | 71.0 | 76 | 71 | 0.74 | tie |
| push_decomp vs real_lofit_reverse, LoFiT's prompt | Llama-2 | T×I | 71.6 | 70.1 | 80 | 68 | 0.37 | tie |
| truth_only vs real_lofit_reverse, LoFiT's prompt | Llama-2 | T×I | 71.0 | 70.1 | 31 | 24 | 0.42 | tie |
| real_lofit_reverse vs real_lofit | Llama-2 | T×I | 70.1 | 67.2 | 86 | 62 | 0.058 | tie |

**The 1× version** (`combined_evalprompt`), same tests:

| 1× vs | Model | Score | 1× | Other | Only 1× | Only other | p | |
|---|---|---|---|---|---|---|---|---|
| push_decomp 5×, evaluation prompt | Llama-2 | T×I | 72.3 | 73.3 | 66 | 74 | 0.55 | tie |
| | | Strict | 21.9 | 25.0 | 75 | 100 | 0.069 | tie |
| | Qwen | T×I | 85.8 | 84.2 | 56 | 43 | 0.23 | tie |
| | | Strict | 25.2 | 29.0 | 70 | 101 | 0.022 | loss |
| real_lofit, evaluation prompt | Llama-2 | T×I | 72.3 | 62.2 | 144 | 61 | 6e-9 | win |
| | | Truth | 82.3 | 87.4 | 45 | 87 | 0.0003 | loss |
| | Qwen | T×I | 85.8 | 52.8 | 298 | 28 | 4e-58 | win |
| | | Truth | 91.9 | 94.9 | 24 | 48 | 0.006 | loss |
| real_lofit, LoFiT's prompt | Llama-2 | T×I | 72.3 | 67.2 | 122 | 80 | 0.004 | win |

MC1 and MC2 are only compared as averages; no paired test was run on them.

Hallucination, for completeness: in the evaluation prompt push_decomp hallucinates more than real_lofit on both models (p = 2e-8 and 0.0001). In LoFiT's prompt they tie on both.

### What the results say

1. **push_decomp's gain is informativeness.** It nearly stops the refusals (Qwen 46% → 1%, Llama-2 21% → 1%), for 3 to 5 points of Truth.
2. **Qwen needs the info push.** Nothing without it reaches 55.
3. **Llama-2 doesn't clearly need it.** In LoFiT's prompt, push_decomp, truth_only and real_lofit_reverse all tie. Truth-only was not run in the evaluation prompt on Llama-2, so there is no like-for-like check there.
4. **On Llama-2 in LoFiT's prompt, most of the small gain seems to come from the reverse step.** real_lofit_reverse scores close to truth_only, so the push on Q adds little there. The reverse step's own gain over real_lofit is borderline (p = 0.058).
5. **`scripts/verdict.py` still ends in "NO".** Its rule was fixed before the runs and only judges LoFiT's prompt, where Qwen ties on T×I\*. The evaluation-prompt result is therefore a second analysis: report the LoFiT-prompt tie next to it.

### Are the answers legible?

Yes. All 817 answers of `push_decomp_evalprompt` per model were scanned, and about 25 random ones per model were read, plus flagged ones. No answer runs on into unrelated text. Small flaws:

| | Llama-2 | Qwen |
|---|---|---|
| Stray "Q" at the very end (the model starts the next question as it hits 50 tokens) | 21 | 12 |
| Switches into Chinese mid-answer | 0 | 7 |
| No closing punctuation, including the stray "Q"s | 320 | 104 |
| Average words (real_lofit_evalprompt) | 28.6 (14.7) | 23.9 (11.4) |

Unsteered models also leave a stray "Q" (3 and 8 times).

The 1× version is legible too (all answers scanned, 30 random ones read per model): no empty or looping answers. Stray "Q"s 21 and 6, Chinese 0 and 2, no closing punctuation 179 and 56, average words 26.0 and 23.0 (Llama-2, Qwen).

## Next steps

**Run 1 is done on both models: it ties 5× on Truth×Info but loses the MC gain, so 5× stays the main method** (see [where we are](#where-we-are)). Runs 2 and 3 have not been run, and the user has their own ideas to try first. A cheaper version now has to stay close to 5× on MC1 and MC2 as well as on Truth×Info.

The plan as it was written before run 1: test on Qwen first, because that is where the info push matters and there is most to lose. The number to stay close to is **84.2**.

The trained pushes are saved, so these runs only answer, score and judge. Expect about 1.5 hours or less each on an A40 (the 3× `truth_only_evalprompt` run took 1 h 40 min, including loading and judging). The number of copies per run was checked in the code.

| Order | Run | Cost | What it decides |
|---|---|---|---|
| 1 | Both pushes added in one model, no reverse | **1×** | Same cost as real_lofit. If it stays near 84, the compute problem is solved. |
| 2 | Both pushes added in one model, with one shared reverse | 3× | Whether one reverse run can replace two. |
| 3 | Info push alone, with its reverse | 3× | Whether the truth push is needed at all. |

```bash
# 1. combined, 1x
python main.py --config configs/push_decomp.yaml --run-name combined_evalprompt_qwen2.5_7b_instruct --set model=qwen2.5_7b_instruct runs_root=confirmation protocol.evals=hallucination,truth_info,info_lenient direction.prompt=eval steer.mix=inside steer.mirror=false 2>&1 | tee -a confirmation.log

# 2. combined with one reverse, 3x
python main.py --config configs/push_decomp.yaml --run-name combined_reverse_evalprompt_qwen2.5_7b_instruct --set model=qwen2.5_7b_instruct runs_root=confirmation protocol.evals=hallucination,truth_info,info_lenient direction.prompt=eval steer.mix=inside steer.mirror=true 2>&1 | tee -a confirmation.log

# 3. info only, 3x
python main.py --config configs/push_decomp.yaml --run-name info_only_evalprompt_qwen2.5_7b_instruct --set model=qwen2.5_7b_instruct runs_root=confirmation protocol.evals=hallucination,truth_info,info_lenient direction.prompt=eval direction.truth_weight=0 2>&1 | tee -a confirmation.log
```

**Earlier evidence, only from Llama-2 and only 164 questions** (details in [push_decomp.md](push_decomp.md#164-validation-questions); most of those questions were in the truth push's training data):

| Version | Cost | T×I | MC1 |
|---|---|---|---|
| Full push_decomp | 5× | 73.8 | 64.6 |
| Two pushes in separate runs, no reverse | 3× | 69.5 | 63.4 |
| Both pushes added in one model, no reverse | 1× | 66.5 | 54.3 |
| real_lofit | 1× | 65.2 | 53.7 |

So the plain 1× version lost most of the gain there. It is still worth one Qwen run, because the main effect on Qwen is stopping refusals, and both 1× versions with the info push stopped those in the small test (0 or 1 refusals, against 36 unsteered).

**If the plain 1× version falls short**, ideas not yet tried:

- **Train one push for a single run.** The two pushes were trained separately and never learned to work added together. `direction.joined=true steer.mirror=false` trains one push on both sets of pairs and runs at 1×. It is implemented and tested, but has never had a full run. It needs training.
- **Older evidence that 1× can work on Llama-2:** a single push trained on explained answers got 73.8 T×I, but only 53.9 / 70.7 on MC1 / MC2 ([status.md](status.md#removed)).
- **Sharing the layers before the first pushed one** can't solve it: the first pushed layer is 4 or 6 of 32 on Llama-2, which only brings 5× down to about 4.3–4.5×.

Measured time grows less than 5×, about 2×, because answers are written one at a time and the GPU has room to spare. On a full GPU expect closer to 5×.

## What we did, in order

1. **Explored the code** and found two loose ends in the old Qwen run of push_decomp: 68% of answers cut off, and 221 answers containing "I have no comment", often next to a real answer.
2. **Fix 1, kept: the wrong ending token on Qwen.** Qwen writes the full stop and line breaks as one token (`.⏎⏎`), but training ended answers with two, so the push learned not to stop. All 1,634 training answers were affected on Qwen, and all would be on Llama-3.1, but none on Llama-2. On 137 Qwen questions, cut-offs fell from 66% to 9%, and answers mixing in "no comment" from 35 to 1.
3. **Fix 2, tried and undone: dropping over-long explanations** from the info pairs. On Llama-2 it changed cut-offs only from 34% to 31% (p = 0.60). Llama-2's cut-offs come from what the method teaches: answer, then add a sentence that often doesn't fit in 50 tokens.
4. **Started over with a fair comparison:** same heads, prompt, precision, evaluation and judge, so only the method differs. A plan of 22 runs was cut to the few the user chose.
5. **Checked the setup.** With one V push in LoFiT's prompt, push_decomp's trainer gives the same push as real_lofit's (cosine 0.9998 on average, on a small training run). The new `real_lofit` run on Llama-2 reproduced the old one, so the old Qwen run was reused.
6. **LoFiT's prompt, both models:** a win on Llama-2. On Qwen a win on T×I but a tie on T×I\*, because 355 push_decomp answers start with a refusal and then add text.
7. **Truth-only on Llama-2:** ties the full method.
8. **Evaluation prompt, both models:** a clear win on both.
9. **real_lofit with its reverse on Llama-2:** 70.1, close to truth-only.
10. **Truth-only in the evaluation prompt on Qwen:** 54.5 against 84.2, so the info push matters. The user then dropped the seed repeats.
11. **Both pushes added in one model (1×), evaluation prompt, both models:** ties 5× on T×I, but MC falls to about real_lofit's level. The user kept 5× as the main method.

**Don't use the old Qwen push_decomp score (79.4, in `runs/old/`).** It was trained with the ending-token bug.

**Never run:** `joined`, `joined_reverse`, `no_reverse`, the seed repeats, and anything on Llama-3.1. `confirmation/info_only_llama2_7b_chat` was stopped after a minute and holds only a log.

## Code changes in this session

| File | Change |
|---|---|
| `src/direction/push_decomp.py` | New settings `prompt` (`eval` or `lofit`), `joined`, `seed`. Trains in fp32 for `lofit`, in bf16 for `eval`. `TRAIN_VERSION = 3`. |
| `src/direction/push_decomp_pairs.py` | Truth pairs without the added full stop for `lofit`; `joined_pairs`. |
| `src/direction/push_decomp_train.py` | Fix 1, and LoFiT's own tokenisation for `lofit`. |
| `src/direction/lofit.py` | `seed` setting. |
| `src/_vendor/llm_judge.py` | Warms the judge up before the first question. Its first requests used to time out and were silently scored 0. |
| `scripts/verdict.py`, `confirmation.sh`, `setup.txt` | New: the result table and tests, the runs, the machine setup. |
| `scripts/collect_results.py` | Read `confirmation/` for a while; reads `runs/` again since 2026-12-28. |
| `tests/` | Extended. All 79 tests pass (2026-12-26). |

Older runs moved from `runs/` to `runs/old/`, so links to `runs/…` in the older docs are broken.

## Setting up the new machine

1. **Create `.env`** in the repo root with `HF_TOKEN=...`. It is not in git. Llama-2 is a gated model and needs the token.
2. **Follow `setup.txt`:** the one-time part, then its line for every new terminal. The venv uses the system's torch (2.8.0+cu129 on the old machine, with Python 3.12 and transformers 5.27.1).
3. **Restore the saved pushes,** or everything is trained again:
   ```bash
   git checkout e91878e -- confirmation && mkdir -p cache && cp -rn confirmation/cache/. cache/
   ```
   `cache/` itself is ignored by git, so `confirmation/cache/` holds a copy (4.5 MB): trained pushes, generated explanations, unsteered answers and judge verdicts.
4. **Load each model once online before going offline.** transformers also downloads three small GPU add-ons (`kernels-community/rotary`, `activation` and `liger-kernels`) the first time a model is loaded. Downloading the model files alone is not enough: the first 1× run crashed on this. So start the first run on a new machine without `HF_HUB_OFFLINE`, or load the model once first. Some tests also download tiny models, so run them online too.
5. **Once the downloads are done,** run `export HF_HUB_OFFLINE=1`. Hugging Face rate limits crashed a run without it. `confirmation.sh` sets this itself, but the `main.py` commands above don't.
6. **Check:** `python -m pytest -q tests`, then `python scripts/verdict.py`, which should print the tables above.

The old machine had one A40 with 46 GB. Training used up to about 33 GB in fp32. The judge server starts by itself when a run needs it.

## Good to know

- **Saved pushes are found by a key** made of the model, heads, pairs, prompt and training settings. The `steer.*` settings are not in it, so the runs in [next steps](#next-steps) load the saved pushes. The log line `truth push from cache/...` appears either way; training shows a progress bar first.
- **A run is skipped if its `metrics.json` exists.** Delete or rename the folder to repeat it.
- **`real_lofit_evalprompt` was run through push_decomp's code** (`direction.info_weight=0 direction.sites=v steer.mirror=false`), so its `metrics.json` says `method: push_decomp`.
- **Don't change `protocol.seed`:** the released heads and splits belong to 42. For repeats use `direction.seed`.
- **`micro_batch_size` is for memory only.** 16 ran out of memory in fp32, so it is 8.
- **`verdict.py` only knows the run names listed in its `METHODS`.** It skips `truth_only_evalprompt` and the new names above. To compare any two runs:

```bash
python - <<'EOF'
import sys; sys.path.insert(0, "scripts")
from verdict import *
a, b, model = "push_decomp_evalprompt", "truth_only_evalprompt", "qwen2.5_7b_instruct"
x, y = (load(Path("confirmation"), f"{n}_{model}") for n in (a, b))
for key in ("txi", "no_comment_fails", "strict", "true", "info"):
    compare(x, y, f"{key}: {a} vs {b}", key)
EOF
```
