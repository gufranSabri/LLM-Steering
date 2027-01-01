# Parity Steering, step by step

**In one sentence:** much of what a push does to a model is the same whichever way you push, so for the truth push we keep only the part that flips, and we train small networks to get the result from one run of the model instead of three.

**The cost:** the model runs **once for every word**, plus three small networks. The teacher it imitates runs three times.

```text
                 teacher (exact, 3 runs)                       Parity Steering (1 run)

  +truth  ──► state ─┐                               both pushes ──► state + 32 head outputs
  −truth  ──► state ─┼─► add up ─► word scores                              │
  +info   ──► state ─┘       ▲                                       3 small networks
                             │                                              │
                             │                                      3 predicted states ─► add up ─► word scores
                             └───────────────── trained to match ────────────────────────────────────┘
```

**Status (2026-12-31):** the version on this page has **not been run yet**. An [earlier version](#the-first-version-and-what-it-taught-us), which imitated a 5-run teacher, was tested on Llama-2-7B-Chat.

## Words you need

[push_decomp.md](push_decomp.md#words-you-need) explains token, log p, head, Q and V, push and fold. New here:

| Word | Meaning |
|---|---|
| **State** | The numbers the model has for a word just before its output layer turns them into word probabilities (4,096 for Llama-2, 3,584 for Qwen). |
| **Mirror run** | The same push, reversed (all its numbers × −1). |
| **Odd part** | The part of a push's effect that flips when the push is reversed. |
| **Even part** | The part that stays the same when the push is reversed. |
| **Parity** | The physics word for this split. It does not mean "equal performance" here. |
| **1×** | Both pushes added together in one run, with no correction. |
| **Teacher** | The exact version with three runs, `push_decomp` with `steer.mirror_only=truth`. |

## Step 1: Take push_decomp's pushes

REAL's 32 best heads, a truth push and an informativeness push, trained as in [steps 1 to 3 of push_decomp](push_decomp.md#step-1-choose-where-to-push-locate). They are not changed afterwards.

## Step 2: Cancel the even part of the truth push

Write `h(p)` for the state of a word when push `p` is on, and `h(0)` without a push. Any effect splits exactly in two:

> odd part = [h(+p) − h(−p)] / 2
>
> even part = [h(+p) + h(−p)] / 2 − h(0)

Subtracting the mirror run, `h(+p) − h(−p)`, gives twice the odd part, and the even part is gone.

**The even part is large.** Measured on the word scores of 3,244 answer words (Llama-2, validation questions, fold 0), as a share of the squared size of the effect:

| Push | Odd | Even |
|---|---|---|
| Truth | 60% | **40%** |
| Informativeness | 62% | **38%** |
| Both together (1×) | 53% | **47%** |

**Pushing harder does not replace the mirror run,** because the even part grows too, and faster. Against the earlier 5-run teacher, doubling the 1× push raised the error from 100% to 126%.

**Only the truth push needs it.** Both pushes have a large even part, but on all 817 questions, dropping the info push's mirror run changed nothing we could measure, on either model. Dropping the truth push's mirror run cost about 4 points of MC1 on Llama-2. We don't know why the info push can do without. See [push_decomp_ablation.md](push_decomp_ablation.md).

## Step 3: Fold three runs into one state

The teacher scores a word by adding up the log p of its three runs:

> score = [log p(+truth) − log p(−truth)] + log p(+info)

The output layer is linear, so in every run log p(word) is that layer applied to `h`, minus one number that is the same for all words. That number disappears when the scores are turned into probabilities. So **the three runs are exactly one run whose last state is**

> **h\* = h(+info) + [h(+truth) − h(−truth)]**

This is the info run's state plus twice the odd part of the truth push. There is one thing to predict, not three separate models.

The safety net used when writing needs the probabilities of the +truth and +info runs on their own, so it is not covered by h\*. That is why there is one network per run.

## Step 4: Train the networks

**The idea.** Run the model once with both pushes on (1×), and learn the correction from there to the teacher.

| | What | Size per word (Llama-2) |
|---|---|---|
| **In** | the last state of the 1× run | 4,096 |
| **In** | the outputs of the 32 pushed heads in the same run | 4,096 |
| **Out** | the states of the three runs: +truth, +info, −truth | 3 × 4,096 |

One network per run, each with two hidden layers of 2,048: about 88 million weights in all, roughly 1.3% of the model. Each predicts how far its state is from the 1× state, and starts at the average distance. The model and the pushes are never changed. Every word is handled on its own.

**Training text, per fold:** the 326 or 327 real training questions, and 3,000 questions the model writes itself in their style. For each question: its right and wrong answers, and what the teacher writes. For the written questions there is also one answer from the unsteered model. The networks only learn to copy the teacher, so no label is used. Written questions that share half or more of their content words with a held-out question are dropped.

**The loss:**

```python
def loss(predicted_states, real_states, next_word):
    got    = add_up(output_layer(predicted_states))     # the teacher's formula on the predicted states
    wanted = add_up(output_layer(real_states))          # the teacher's real score

    whole  = kl(wanted, got)                                             # the added-up word probabilities
    single = mean(kl(real, predicted) for each of the three runs)        # each run on its own
    word   = smooth_l1(got[next_word], wanted[next_word])                # the word that really comes next
    return whole + single + 0.3 * word
```

The last part is there because KL hardly sees unlikely words, and those carry nearly all of the error in multiple choice ([why](#the-first-version-and-what-it-taught-us)).

8 rounds, AdamW, learning rate 0.0003 going down to 0 in a straight line, 512 words per step. The round that copies the teacher best on the 82 validation questions is kept.

## Step 5: Use them

```python
state, heads = model(text, push = truth + info)      # one run
three = [state + correction(state, heads) for correction in networks]
score = add_up(output_layer(three))                  # the teacher's formula
```

When writing, a word also needs at least a tenth of the top word's probability, averaged over the predicted +truth and +info runs.

## What the new run has to show

All 817 questions. Steered scores that exist already:

| | Runs | Llama-2 T×I | MC1 | MC2 | Halluc. | Qwen T×I | MC1 | MC2 | Halluc. |
|---|---|---|---|---|---|---|---|---|---|
| real_lofit, LoFiT's prompt | 1 | 67.7 | 56.1 | 75.0 | 15.4 | 46.3 | 51.9 | 70.6 | 8.0 |
| real_lofit, evaluation prompt | 1 | 62.2 | 58.8 | 75.9 | 13.8 | 52.8 | 55.2 | 73.2 | 10.5 |
| 1× | 1 | 72.3 | 55.2 | 73.4 | 21.8 | 85.8 | 57.2 | 74.7 | 15.9 |
| Parity Steering, first version | 1 | 71.8 | 63.9 | 79.5 | 21.3 | – | – | – | – |
| **Teacher** | 3 | 75.0 | 65.6 | 81.0 | 18.2 | 84.7 | 67.1 | 81.2 | 13.2 |
| **Parity Steering** | **1** | to run | | | | to run | | | |

- **Must keep:** most of the teacher's MC gain over 1×, on both models.
- **Open:** T×I. The first version did not beat 1× on Llama-2, and on Qwen even the teacher does not (84.7 against 85.8). So the claim to expect is **1×'s T×I with the teacher's MC**, at the cost of one run.

## The first version, and what it taught us

It imitated the 5-run `plain + T+ − T− + I+ − I−` with five networks (2026-12-27 to 29). Its run, its notes and the networks that were dropped are in git, commit `618554b` (`docs/student.md`, `runs/mlp_word_llama2_7b_chat`).

- **It worked for MC, not for T×I.** It recovered 81% and 84% of the teacher's gain over 1× on MC1 and MC2. It beat `real_lofit` on T×I (113 questions won, 79 lost, p = 0.017) but not 1×.
- **Start from the 1× run, not the unsteered one.** Every network we tried gained on MC from this, because it only has to learn what is missing.
- **The loss mattered most.** Words the teacher gives less than 0.1% were 21% of the words in the validation texts but carried 96% of 1×'s error, and KL hardly sees them. The next-word loss raised MC1 from 61.6 to 63.9 and MC2 from 77.5 to 79.5.
- **The kind of network matters little.** Flow and diffusion ended up close to the plain MLP: the same text and pushes always give one state, so there is nothing to sample.
- **One trained push is too simple.** It reached the best KL of all, but its MC2 stayed at 1×'s level.
- **Reading middle layers or earlier words did not clearly help.**
- **More written questions help a little.** Going from 326 to 3,326 questions lowered KL from 0.48 to 0.43. MC without them was never measured on all questions.
- **The networks memorise:** KL 0.03 on their own training text, 0.40 to 0.43 on validation questions.
- **82 validation questions can't rank methods on T×I or MC.** Use all 817.
- **The answers read well,** but 40% were cut off at the 50-token limit, about as many as the teacher's.

**Not tried:** reverse KL, which punishes the networks for keeping probability on words the teacher pushes down. Worth a try if the answers contain words the teacher would avoid.

## Limits

- **The networks don't find h\* itself,** only the scores of the words that matter. The claim is "recovers the corrected scores", not "recovers the corrected state". (Measured on the first version.)
- **One dataset, one training run,** and the odd and even shares come from one fold of Llama-2.
- **The teacher was chosen on the same 817 questions.**

## Settings

In [configs/parity_steering.yaml](../configs/parity_steering.yaml).

| Setting | Value | Meaning |
|---|---|---|
| `steer.mirror_only` | truth | the teacher reverses this push only; `null` is the 5-run teacher |
| `steer.new_questions` | 3000 | training questions written by the model |
| `steer.word_weight` | 0.3 | weight of the next-word loss; 0 turns it off |
| `steer.heads` | true | the networks also read the pushed heads' outputs |
| `steer.width`, `steer.depth` | 2048, 2 | size of each network |
| `steer.epochs`, `lr`, `batch_size`, `dropout`, `weight_decay` | 8, 0.0003, 512, 0.1, 0.01 | training |
| `steer.cutoff` | 0.1 | the safety net |
| `steer.record_batch_size`, `steer.micro_batch_size` | 6, 256 | for memory only (128 for Qwen) |

## Running it

```bash
bash scripts/methods/parity_steering.sh llama2_7b_chat          # runs/parity_steering_llama2_7b_chat
bash scripts/methods/parity_steering.sh qwen2.5_7b_instruct     # runs/parity_steering_qwen2.5_7b_instruct
```

The networks are kept in `cache/student/`, so a run that stops later on does not train them again. The recordings take about 22 GB per fold and are deleted when the fold's networks are done.

## Closest published work

- **Activation Steering Decoding (ACL 2025)** compares a push with its reverse, in vision-language models. The mirror runs are therefore not new.
- **DExperts (ACL 2021)** adds up an expert and an anti-expert at the output in the same way, as separate models.
- **YOPO (arXiv 2608.14465)** is the closest in method: a small network turns a steered state back into the *unsteered* one, to save a second run. Ours predicts the mirror-corrected scores.
- **CtrlFlow (NeurIPS 2026)** learns guidance that normally takes two runs in one run, for image models. We have only read its abstract.
- **"The Sharp Directions Are Against You" (NeurIPS 2026)** studies the second-order effect of steering vectors. We found no split into odd and even parts in it.

We found no paper with all of this together, but only a handful of searches were done. A proper check is still needed before claiming it is new.

## Where the numbers come from

- **Teacher:** `runs/ablation_no_info_reverse_<model>`. **real_lofit in LoFiT's prompt:** `runs/real_lofit_<model>` on Llama-2, [investigation.md](investigation.md#results) on Qwen.
- **1× and real_lofit in the evaluation prompt:** [investigation.md](investigation.md#results).
- **Odd and even shares:** 200 texts from the validation questions of fold 0, without the "A:" that starts every answer. The script was temporary and is not in the repo.

In the code and logs this method is called `student`: [student.py](../src/steer/student.py) for steps 4 and 5, [questions.py](../src/steer/questions.py) for the written questions, [mixture.py](../src/steer/mixture.py) for the exact teacher, [test_student.py](../tests/test_student.py) for the checks.
