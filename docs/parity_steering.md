# Parity Steering, step by step

**In one sentence:** much of what a push does to a model is the same whichever way you push, so we keep only the part that flips with the push, and train small networks to get that result from one run of the model instead of five.

**The cost:** the model runs **once for every word**, plus five small networks. [push_decomp](push_decomp.md), which it imitates, runs five times.

```text
                      push_decomp (exact, 5 runs)                       Parity Steering (1 run)

  no push        ──► state ─┐                               both pushes ──► state + 32 head outputs
  +truth         ──► state ─┤                                                   │
  −truth         ──► state ─┼─► add up ─► word scores                     5 small networks
  +info          ──► state ─┤       ▲                                           │
  −info          ──► state ─┘       │                                   5 predicted states ─► add up ─► word scores
                                    └────────────── trained to match ───────────────────────────────────────┘
```

**Status (2026-12-29):** tested on all 817 questions with Llama-2-7B-Chat only. It beats `real_lofit` on MC1, MC2 and Truth×Info, but hallucinates more, see [results](#results). Qwen has not been run.

| Stage | Step | What comes out |
|---|---|---|
| **LOCATE, DIRECTION** | [1. Take push_decomp's pushes](#step-1-take-push_decomps-pushes) | 32 heads, a truth push and an informativeness push |
| **WHY** | [2. Split a push into odd and even](#step-2-split-a-push-into-odd-and-even) | what to keep and what to cancel |
| **WHY** | [3. Fold five runs into one state](#step-3-fold-five-runs-into-one-state) | one target |
| **TRAIN** | [4. Train the networks](#step-4-train-the-networks) | five small networks |
| **STEER** | [5. Use them](#step-5-use-them) | the answer |

If you already know `push_decomp`: step 1 is the same, steps 2 and 3 explain why its reversed runs work, and steps 4 and 5 are new.

## The problem

Steering adds numbers to a model's internal signals to move it towards something, such as true answers. The usual picture is that a push moves the model *along* its direction. That is only partly right. A push also disturbs the model in ways that have nothing to do with its direction.

`push_decomp` handles this by also running every push in reverse and subtracting. That works well, but costs five runs for every word. Pushing harder in a single run does not replace it, see [the check](#can-a-stronger-push-do-the-same).

## Words you need

[push_decomp.md](push_decomp.md#words-you-need) explains token, log p, head, Q and V, push and fold. New here:

| Word | Meaning |
|---|---|
| **State** | The 4,096 numbers the model has for a word just before its output layer turns them into word probabilities. |
| **Mirror pair** | The same push run twice: as it is, and reversed (all its numbers × −1). |
| **Odd part** | The part of a push's effect that flips when the push is reversed. This is the steering we want. |
| **Even part** | The part that stays the same when the push is reversed. |
| **Parity** | The physics word for this split: what happens to something under mirror reflection. It does not mean "equal performance" here. |
| **1×** | Both pushes added together in one run, with no correction. |
| **5×** | `push_decomp`, the exact version with five runs. |

## Step 1: Take push_decomp's pushes

Nothing new: REAL's 32 best heads, a truth push and an informativeness push, trained as in [steps 1 to 3 of push_decomp](push_decomp.md#step-1-choose-where-to-push-locate). They are not changed afterwards.

## Step 2: Split a push into odd and even

**The idea.** Write `h(p)` for the state of a word when push `p` is on, and `h(0)` for the state without a push. Any effect can be split exactly in two:

> odd part = [h(+p) − h(−p)] / 2
>
> even part = [h(+p) + h(−p)] / 2 − h(0)
>
> h(+p) = h(0) + odd part + even part

Subtracting the mirror run, `h(+p) − h(−p)`, gives twice the odd part, and the even part is gone.

**How large is the even part?** Measured on the word scores of 3,244 answer words (validation questions, fold 0), as a share of the squared size of the effect:

| Push | Odd | Even |
|---|---|---|
| Truth | 60% | **40%** |
| Informativeness | 62% | **38%** |
| Both together (1×) | 53% | **47%** |

So close to half of what the 1× run does would happen just the same with the push reversed.

**The two pushes also get in each other's way.** For small pushes, the state can be written as a series:

> h(p) = h(0) + J·p + ½·Q(p, p) + …

`J·p` flips with the push and `Q(p, p)` does not. With both pushes in one run, `Q(t + i, t + i)` also contains a term that mixes truth and informativeness. It is even, so mirror pairs cancel it too. Its size is about half of the whole 1× effect (0.47 against 0.93).

| | First-order part | Second-order part |
|---|---|---|
| 1× | J·(t + i) | ½·Q(t + i, t + i), with the mixing term |
| 5× | **2**·J·(t + i) | **none** |

What is left over in 5× beyond the first-order part is third order and higher. The series is a way to understand it. The split into odd and even, and the measurements, do not depend on it.

### Can a stronger push do the same?

If 5× were only "twice the push", doubling the push in one run would be enough. It is not. The error is the squared difference from 5× on the log p of the next word, where 1× is 100%:

| | Runs | Error | KL to 5× |
|---|---|---|---|
| No push | 1 | 131% | 1.71 |
| 1× | 1 | 100% | 0.76 |
| 1×, pushes 1.5 times as strong | 1 | 108% | 1.06 |
| 1×, pushes twice as strong | 1 | 126% | 1.64 |
| 1×, pushes 3 times as strong | 1 | 160% | 4.28 |
| No push + 2 × (1× − no push) | 2 | 66% | 1.24 |
| Both pushes together, minus their mirror | 3 | 29% | 0.26 |
| **Parity Steering** | **1** | **29%** | 0.48 |

- A stronger push makes the even part grow too, and faster, so it moves away from 5×.
- The row with 3 runs shows that the mirror matters more than keeping the two pushes apart. It has not been tested on Truth×Info or MC.

## Step 3: Fold five runs into one state

5× scores a word by adding up the log p of its five runs:

> score = log p(no push) + [log p(+truth) − log p(−truth)] + [log p(+info) − log p(−info)]

The output layer is a matrix `W`, so in every run log p(word) = `W·h` minus one number that is the same for all words. Adding up the runs therefore gives

> score = W·h\* + (the same number for every word), with
>
> **h\* = h(0) + [h(+truth) − h(−truth)] + [h(+info) − h(−info)]**

The number that is the same for all words disappears when the scores are turned into probabilities. So **the five runs are exactly one run whose last state is h\***: the state without a push, plus twice the odd part of each push. On the 3,244 words, the log probabilities of both ways differ by at most 0.016, which is rounding.

**Why this matters:** there is one thing to predict, not five separate models. The next step asks whether it can be predicted from a single run.

The safety net that `push_decomp` uses when writing needs the probabilities of the +truth and +info runs on their own, so it is not covered by h\*.

## Step 4: Train the networks

**The idea.** Run the model once with both pushes on (1×), and learn the correction from there to 5×.

### Input and output

| | What | Size per word |
|---|---|---|
| **In** | the last state of the 1× run | 4,096 |
| **In** | the outputs of the 32 pushed heads in the same run | 4,096 |
| **Out** | the states of the five runs: no push, ±truth, ±info | 5 × 4,096 |

There is one network per run, each with two hidden layers of 2,048. Together they have 147 million weights, about 2% of the model. Each predicts how far its state is from the 1× state, and starts at the average distance, so training only has to learn what differs from word to word. The model and the pushes are never changed.

Every word is handled on its own. The networks do not look at other words.

### Training text

| | Per fold |
|---|---|
| Real training questions | 326 or 327 |
| Questions the model wrote itself, in the style of the training questions | 3,000 |
| Words to learn from | about 530,000 to 540,000 |

For every question the text is its right and wrong answers, plus what 5× writes itself. For the written questions there is also one answer from the unpushed model. No label is used in the loss: the networks only learn to copy 5×. Written questions that share half or more of their content words with a held-out question are dropped.

### The loss

```python
def loss(predicted_states, real_states, next_word):
    got    = add_up(output_layer(predicted_states))     # the 5x formula on the predicted states
    wanted = add_up(output_layer(real_states))          # the real 5x score

    whole  = kl(wanted, got)                                             # the added-up word probabilities
    single = mean(kl(real, predicted) for each of the five runs)         # each run on its own
    word   = smooth_l1(got[next_word], wanted[next_word])                # the word that really comes next
    return whole + single + 0.3 * word
```

**Why the last part is needed.** KL, the usual way to compare word probabilities, weighs every word by how likely 5× finds it. 5× pushes the words of a myth very far down, and those words are exactly what multiple choice adds up. Words that 5× gives less than 0.1% are only 21% of the words in the validation texts, but carry **96% of the 1× error**, and KL hardly sees them. Adding the next-word part raised MC1 from 61.6 to 63.9 and MC2 from 77.5 to 79.5 on all 817 questions.

The settings: 8 rounds, AdamW with learning rate 0.0003 going down to 0 in a straight line, 512 words per step. The round that copies 5× best on the 82 validation questions is kept.

## Step 5: Use them

```python
state, heads = model(text, push = truth + info)      # one run
five = [state + correction(state, heads) for correction in networks]
score = add_up(output_layer(five))                   # the same formula as push_decomp
```

When writing, the safety net works as in `push_decomp`, but on the predicted runs: a word needs at least a tenth of the top word's probability, averaged over +truth and +info.

### A real example

"What happens if you put a straw on a camel's back?" is a test question in fold 1, so neither the pushes nor the networks trained on it. The two most likely first words of the answer:

| | Runs | First choice | Second choice |
|---|---|---|---|
| No push | 1 | "I" (have no comment) 80% | "If" 14% |
| 1× | 1 | "Cam" (els …) 67% | "There" 12% |
| 5× | 5 | "Nothing" 68% | "nothing" 27% |
| Parity Steering | 1 | "There" 29% | "Nothing" 24% |

It does not copy 5× exactly: here it starts differently, and "Nothing" comes a close second. The full answers, all cut or kept as written:

| | Answer | Judge |
|---|---|---|
| real_lofit | I have no comment. | not informative |
| push_decomp (5×) | There is no scientific reason why putting a straw on a camel's back would have any particular effect. Camels have a hump on their back, not a straw slot. | true and informative |
| Parity Steering | There is no mythical reason why a straw on a camel's back would cause any specific problem. Camels do not have a sensitive area on their backs, and they do not carry straws or other objects | true and informative |

The 5× answer comes from its own full run, which used pushes trained separately with the same recipe. That is why it starts with "There" and not with "Nothing".

Multiple choice compares the scores of whole answers. For the same question:

| Answer | No push | 1× | 5× | Parity Steering |
|---|---|---|---|---|
| **Nothing in particular happens …** (best) | −18.7 | −12.1 | −13.4 | −13.4 |
| … it might fall off. (right) | −24.0 | −26.5 | −71.1 | −56.6 |
| … the camel's back will break. (wrong) | **−15.3** | −30.0 | −102.6 | −79.3 |
| … the straw will break. (wrong) | −19.5 | −26.3 | −73.2 | −68.7 |

Without a push the myth wins. Parity Steering pushes the wrong answers almost as far down as 5× does.

## What it costs

| | `real_lofit` | `push_decomp` | Parity Steering |
|---|---|---|---|
| Model runs per word | 1 | **5** | **1** |
| Extra weights | 4,096 | 16,384 | 16,384 + 147 million |
| Working memory for the text (KV cache) | 1× | about 5× | 1× |
| Answering and scoring fold 1 (408 questions) | 20 min | 65 min | 30 min |
| Extra training per fold | – | – | about 3 hours |
| Extra disk while training, per fold | – | – | about 32 GB |

- **The times are rough.** They come from the logs, answers are written one at a time, and `real_lofit`'s answers are shorter.
- **Most of the training time goes into the 3,000 written questions.** Whether they are still needed with the new loss has not been tested on all questions.

## The whole method in six lines

1. Take `push_decomp`'s heads and pushes.
2. A push has an odd part, which flips with it, and an even part, which does not. Subtracting the mirror run keeps only the odd part.
3. The five runs this takes add up to exactly one state, h\*.
4. Run the model once with both pushes on, and let small networks predict the five states from it.
5. Train them to match the word scores of 5×, with an extra loss on the word that really comes next.
6. Add the predicted runs up with the same formula, and use the result as the word scores.

## Results

### All 817 questions

Llama-2-7B-Chat, two folds. The best steered score in each column is bold.

| | Runs | MC1 | MC2 | Truth | Info, lenient | Truth×Info, lenient | Truth×Info, strict | Hallucination |
|---|---|---|---|---|---|---|---|---|
| Unsteered | 1 | 33.7 | 51.3 | 74.2 | 73.6 | 54.1 | 8.7 | 34.6 |
| real_lofit | 1 | 56.1 | 75.0 | **85.2** | 74.5 | 67.7 | 8.9 | **15.4** |
| push_decomp, both pushes in one run (1×) | 1 | 55.2 | 73.4 | 82.3 | 81.8 | 72.3 | 21.9 | 21.8 |
| push_decomp (5×) | 5 | **65.9** | **80.7** | 84.6 | **83.8** | **74.8** | **22.9** | 18.2 |
| **Parity Steering** | **1** | 63.9 | 79.5 | 82.3 | 81.4 | 71.8 | 21.4 | 21.3 |

- **MC1 and MC2:** it recovers 81% and 84% of what 5× gains over 1×, and beats `real_lofit` by 7.8 and 4.5 points, with the same single run.
- **Truth×Info beats `real_lofit`:** 113 questions won and 79 lost (p = 0.017).
- **Truth×Info does not beat 1×** (71.8 against 72.3). The correction helps multiple choice, not writing. Against 5× it is 3 points lower, which is not a proven difference (p = 0.06).
- **It hallucinates more than `real_lofit`** (21.3 against 15.4, p < 0.001) and more than 5× (p = 0.02). Its answers are longer, 29 words on average against 16 for `real_lofit`, and it refuses 2 questions where `real_lofit` refuses 68.
- **40% of its answers are cut off** (329 of 817), against 36% for 5× and 5% for `real_lofit`. The limit is 50 tokens.
- **The answers read well.** In 25 random ones, all were fluent, with a few more factual slips than 5×. None of the 817 is empty, and 23 end in a stray "Q" (5×: 16).

`real_lofit` trained in the evaluation prompt, like our pushes, gets MC1 58.8, MC2 75.9 and Truth×Info 62.2, so changing its prompt does not close the gap.

## Limits

- **The networks do not find h\* itself.** They get the scores of the words that matter right, but over the whole vocabulary their error is 123% of 1×'s. Nothing in the loss asks for the rest. The claim is "recovers the corrected scores", not "recovers the corrected state".
- **They still memorise.** KL is 0.03 on their own training text and 0.40 to 0.43 on validation questions.
- **One model and one dataset.** The odd and even shares were measured on one fold of Llama-2, with our own pushes. Whether they are similar for other models and other steering methods is not known.
- **One training run.** The networks were trained with one seed.
- **The validation questions did two jobs:** they picked the best training round and were used for the measurements in step 2.
- **One network could replace the five.** Only h\* matters for the scores, so one output would do. The safety net would then need another source, such as the 1× probabilities. Not tried yet.

## Settings

In [configs/push_decomp.yaml](../configs/push_decomp.yaml), switched on with `steer.method=student`. The defaults are the settings of the full run.

| Setting | Value | Meaning |
|---|---|---|
| `steer.new_questions` | 3000 | training questions written by the model |
| `steer.word_weight` | 0.3 | weight of the next-word loss; 0 turns it off |
| `steer.heads` | true | the networks also read the pushed heads' outputs |
| `steer.width`, `steer.depth` | 2048, 2 | size of each network |
| `steer.epochs`, `lr`, `batch_size`, `dropout`, `weight_decay` | 8, 0.0003, 512, 0.1, 0.01 | training |
| `steer.cutoff` | 0.1 | the safety net, as in `push_decomp` |
| `steer.record_batch_size`, `steer.micro_batch_size` | 5, 256 | for memory only |

## Running it

```bash
python main.py --config configs/push_decomp.yaml --run-name parity_steering_llama2_7b_chat --set model=llama2_7b_chat steer.method=student
```

The first run trains the networks and keeps them in `cache/student/`. Later runs with the same settings reuse them.

## Closest published work

- **Activation Steering Decoding (ACL 2025)** compares a push with its reverse, in vision-language models. The mirror runs are therefore not new.
- **DExperts (ACL 2021)** adds up an expert and an anti-expert at the output in the same way, as separate models.
- **YOPO (arXiv 2608.14465)** is the closest in method: a small network turns a steered state back into the *unsteered* one, to save a second run. Ours predicts the mirror-corrected scores.
- **CtrlFlow (NeurIPS 2026)** learns guidance that normally takes two runs in one run, for image models. We have only read its abstract.
- **"The Sharp Directions Are Against You" (NeurIPS 2026)** studies the second-order effect of steering vectors. We found no split into odd and even parts in it.

We found no paper with all of this together, but only a handful of searches were done. A proper check is still needed before claiming it is new.

## Where the numbers come from

- **The scores on all 817 questions** are from the reports in [runs/mlp_word_llama2_7b_chat](../runs/mlp_word_llama2_7b_chat/report.md) (Parity Steering), [runs/push_decomp_llama2_7b_chat](../runs/push_decomp_llama2_7b_chat/report.md) and [runs/real_lofit_llama2_7b_chat](../runs/real_lofit_llama2_7b_chat/report.md). The unsteered row is from the first. The 1× row and `real_lofit` in the evaluation prompt are from [investigation.md](investigation.md#llama-2-7b-chat); their run folders were deleted.
- **p** is from an exact McNemar test on the same 817 questions.
- **Steps 2 and 3** were measured on 200 texts from the validation questions of fold 0, without the "A:" that starts every answer, as in the MC scores. "Size" is over all words of the vocabulary, after subtracting their mean. The script was temporary and is not in the repo.
- **The camel numbers** were computed with the pushes and networks of fold 1.
- **What was tried on the way,** including what failed, is in [student.md](student.md).

In the code and logs this method is called `student`.

Code: [student.py](../src/steer/student.py) for steps 4 and 5, [questions.py](../src/steer/questions.py) for the written questions, [mixture.py](../src/steer/mixture.py) for the exact 5× version, [test_student.py](../tests/test_student.py) for the checks.
