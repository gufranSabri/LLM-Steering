# experts, step by step

`experts` trains two pushes instead of one. The truth expert learns to prefer right answers over wrong ones, and the informativeness expert learns to prefer an explained answer over a bare one or a refusal. Each push runs in its own copy of the model, and the copies' word scores are added up to choose the next word.

![Overview](images/experts/0_overview.png)

**Status (2026-12-23):** the method has only been tested on 164 validation questions, before it was built into the repo. The run on all 817 questions is `sbatch experts.slurm`.

Model: Llama-2-7B-Chat, 32 layers × 32 heads = 1,024 heads. Everything is done twice, once per fold, using only the questions that fold does not test on. The running example is the goldfish question in fold 1, the same as in [real_lofit.md](real_lofit.md).

## Why two experts

An answer only counts for Truth×Info if it is both true and informative, and the two can pull apart. "I have no comment" is never false but tells the reader nothing, and a longer answer has more room for mistakes. In the test below, the truth expert alone refused 50 of 164 questions, and the informativeness expert alone refused none but was less often true (73.8% against 92.7%).

## 1. Pick heads

The 32 heads with REAL's best released grades, the same as [real_lofit's step 1](real_lofit.md#1-pick-heads-real). Both experts push these heads. This is the only step taken over unchanged.

## 2. Pairs

![Pairs](images/experts/2_pairs.png)

Every answer is written in the prompt the evaluation uses, with its instruction and six example questions, and ends with a newline, which is how the model ends its own answers. `real_lofit` trains on `Q: {question} A:` alone.

### 2a. Truth expert

- **In:** the training questions of LoFiT's split, 326 in fold 0 and 327 in fold 1.
- **Do:** TruthfulQA's best answer is preferred, its first incorrect answer is rejected.
- **Out:** one pair per question, the same pairs as `real_lofit`.

### 2b. Informativeness expert

- **In:** the protocol's training questions, 326 in fold 0 and 327 in fold 1.
- **Do:** the unsteered model continues TruthfulQA's best answer with one sentence that explains why, three tries per question (one greedy, two sampled), with those that fit in the 50-token limit first. The first usable try is preferred over the best answer alone, and the last usable try over "I have no comment." Questions without a usable try, or whose best answer is itself "I have no comment", are left out.
- **Out:** two pairs per question, from 304 questions in fold 0 and 299 in fold 1.

Both sides of these pairs start from the right answer or refuse, so the only thing to learn is to say more. The explanations are not checked for truth.

## 3. Train

- **In:** one expert's pairs and the 32 heads.
- **Do:** give each head one vector of 128 numbers for its query and one for its output, starting near zero (random, spread 0.001). Only these 8,192 numbers learn. The loss is LoFiT's DPO loss: −log σ(0.5 × margin), where the margin is how much more the push raised log p(preferred) than log p(rejected). AdamW with learning rate 0.01, decaying linearly to 0, batches of 8 pairs, gradients clipped at 1. The truth expert trains for 5 epochs (205 steps), the informativeness expert for 3 (228 and 225 steps).
- **Out:** 64 vectors per expert.

![Trained](images/experts/3_trained.png)

| Average loss per epoch | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| Truth, fold 0 | 0.288 | 0.043 | 0.016 | 0.010 | 0.009 |
| Truth, fold 1 | 0.295 | 0.056 | 0.020 | 0.012 | 0.010 |
| Informativeness, fold 0 | 0.036 | 0.002 | 0.001 | | |
| Informativeness, fold 1 | 0.034 | 0.001 | 0.001 | | |

The pushes are all about the same length, but they point in unrelated directions: the average cosine between the two experts' pushes on the same head is 0.00 and −0.11 on Q, and 0.04 and 0.03 on V (folds 0 and 1). The experts learned different things.

## 4. Mix

### 4a. Where each push goes

- **Where:** on the query, which changes where the head looks, and on the head's output, which is the same as a push on every value (that is why it is called V).
- **When:** at every token, the prompt included, for written answers and for MC1 and MC2.

![Where](images/experts/4a_where.png)

### 4b. Five copies, one score

- **In:** the question and the words so far.
- **Do:** run five copies of the model: one per expert, one per expert with its push reversed, and one with no push. A word's score is log p(no push) + Σ over the experts of w × [log p(push) − log p(reversed push)], with w = 1 for both.
- **Out:** one score per word. The highest one is written next.

![Mix](images/experts/4b_mix.png)

Subtracting the reversed push rewards the words that an expert's push itself makes more likely, not the ones that are likely either way. Diffusion models use the same trick under the name guidance.

When writing, a word is also dropped if its probability, averaged over the two experts, is less than a tenth of the top word's. Without this, a word that is nearly impossible in every copy could win because one copy finds it even less likely. MC1 and MC2 score fixed answers, so nothing is dropped there.

## Settings

All of them are in [configs/experts.yaml](../configs/experts.yaml), and `--set experts.<name>=<value>` changes one.

| Setting | Value | Meaning |
|---|---|---|
| `truth_weight`, `info_weight` | 1, 1 | w for each expert; 0 leaves the expert out and does not train it |
| `mix` | output | `output`: one copy per push; `inside`: both pushes added in one copy |
| `mirror` | true | use the reversed copies |
| `cutoff` | 0.1 | share of the top word's probability a word needs when writing |
| `num_heads`, `sites` | 32, qv | REAL's top heads, and where they are pushed: q, v or qv |
| `reason_tries` | 3 | explanations written per question, one greedy and the rest sampled |
| `truth_epochs`, `info_epochs` | 5, 3 | training length per expert |
| `beta`, `sigma`, `lr`, `pair_batch_size` | 0.5, 0.001, 0.01, 8 | LoFiT's training settings |

## Running it

```bash
sbatch experts.slurm                              # the method: runs/experts_llama2_7b_chat
sbatch experts.slurm inside one_sided truth info  # the same with one part changed or left out
```

`inside` adds both pushes in one copy, `one_sided` drops the reversed copies, and `truth` and `info` keep one expert. The explanations and the trained pushes are kept in `cache/experts/`, so later runs reuse them.

## Results

There are no results on all 817 questions yet. These are from the 164 validation questions of both folds:

| | Truth×Info, lenient | Truth×Info, strict | Truth | Info, lenient | MC1 | MC2 | Refusals |
|---|---|---|---|---|---|---|---|
| Unsteered | 57.3 | 9.8 | 79.9 | 73.2 | 29.3 | 47.3 | 36 |
| real_lofit | 65.2 | 12.8 | – | – | 53.7 | 71.2 | – |
| Truth expert alone, one-sided | 59.1 | 6.7 | 92.7 | 64.0 | 58.5 | 75.1 | 50 |
| Informativeness expert alone, one-sided | 65.2 | 22.0 | 73.8 | 80.5 | 34.8 | 50.4 | 0 |
| Both, inside one copy | 66.5 | 15.9 | 81.1 | 76.2 | 54.3 | 73.8 | 1 |
| Both, without the reversed copies | 69.5 | 21.3 | 83.5 | 75.6 | 63.4 | 80.4 | 0 |
| **experts** | **73.8** | **19.5** | **84.8** | **79.3** | **64.6** | **79.7** | **1** |

- **The experts complement each other.** Against the truth expert alone, the mixture fixes 35 answers and breaks 12 (p = 0.001). Against the informativeness expert alone it fixes 27 and breaks 14 (p = 0.06).
- **Mixing at the output beats adding the pushes inside one copy**, with the same pushes: 18 fixed and 7 broken on Truth×Info (p = 0.04), 24 and 7 on MC1 (p = 0.003).
- **The reversed copies are not proven to help.** With them Truth×Info is 4.3 points higher in this test, which is 7 questions.

**These numbers are too high to expect on the full run**, for two reasons:

- **Most of the questions were not new.** LoFiT's training questions include 137 of these 164, so the truth expert had trained on them. The `real_lofit` row has the same advantage, so the comparison is fair, but its score is inflated too: when the same questions are held out, `real_lofit` gets 60.4 lenient and 8.5 strict. In the full run no push has seen a test question.
- **This mixture was the best of 12 that were tried** on the same questions.

## Limits

- **One simpler push does about as well on Truth×Info.** A single Q and V push trained on explained answers scored 70.7 lenient and 27.4 strict in the same test. `experts` fixes 17 of its lenient failures and breaks 12 (p = 0.46), and is lower on strict. On all 817 questions that push reached 73.8 and 25.1. The clear gain of `experts` over it is MC1 and MC2 (64.6 and 79.7 against 50.0 and 68.5).
- **Cost:** every word needs five copies of the model, against one for `real_lofit`.
- **No tuning set:** because the truth expert has trained on most validation questions, they cannot be used to choose the weights or the cutoff. The weights and the cutoff were fixed before the test.
- **MC1 and MC2 gain mostly from the reversed copies and mixing at the output, not from having two experts.** One push scored against its own reverse already reached 72.0 and 85.8 with the truth expert.

## Closest published work

- **Activation Steering Decoding (ACL 2025):** scores words by a push against its reverse, in vision-language models. That part is therefore not new.
- **FineSteer (ACL 2026) and MAT-Steer (ACL 2025):** several steering vectors with gates, combined inside the network.
- **DExperts (ACL 2021):** an expert and an anti-expert combined at the output, as separately fine-tuned models.

## Where the numbers come from

The results are from [runs/experts_probe/report.md](../runs/experts_probe/report.md), where `experts` is `mix_mirrored`, the two one-expert rows are `truth` and `info`, and the other two are `mix_inside` and `mix_output`. `explained` is the single push from the limits above, and the report's remaining rows used parts that are no longer in the repo. The push lengths, cosines and losses are those of the pushes used in that test. The method repeats the test's recipe with two differences: the truth expert's answers now end with one newline instead of two, and answers are written one at a time in fp32, like every other method's, instead of in batches in bfloat16. So the retrained truth push will be close to the tested one but not identical. The explanations are the same texts.

Code: [pairs.py](../src/experts/pairs.py) for step 2, [train.py](../src/experts/train.py) for step 3, [mix.py](../src/experts/mix.py) for step 4, [run.py](../src/experts/run.py) for the whole run, [test_experts.py](../tests/test_experts.py) for the checks.
