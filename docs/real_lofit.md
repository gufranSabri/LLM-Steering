# real_lofit, step by step

`real_lofit` is REAL's head picking followed by LoFiT's trained push: REAL chooses 32 heads, and LoFiT trains one vector per head so that the model prefers TruthfulQA's best answers over wrong ones. In this repo it is the method `real_iti` with `steer=lofit` and REAL's released heads, run as `real_lofit_llama2_7b_chat`.

![Overview](images/real_lofit/0_overview.png)

Model: Llama-2-7B-Chat, 32 layers × 32 heads = 1,024 heads. Everything is done twice, once per fold, using only the questions that fold does not test on. The running example is head (11, 5), REAL's top head in fold 1, and the goldfish question. The other two methods are in [iti.md](iti.md) and [qkv_lofit_qv_tqa.md](qkv_lofit_qv_tqa.md), and all three are compared in [comparison.md](comparison.md).

## 1. Pick heads (REAL)

REAL asks the same question as ITI, whether one head alone can tell true answers from false ones, but answers it with codes and two small sequence models instead of a linear probe. The runs use REAL's released grades for this model, so steps 1a to 1e show how those grades are made.

![REAL's steps](images/real_lofit/1a_real_overview.png)

### 1a. Collect

The same as [ITI's step 1](iti.md#1-collect), down to the same saved file: 128 numbers per head per answer, read at the final "." token.

### 1b. Compress

- **In:** one head's 128 numbers per answer.
- **Do:** train a small autoencoder (VQ-AE) for that head. It splits the activation into 8 slots and replaces each slot with the nearest of 32 learned codebook entries.
- **Out:** 8 code numbers per answer.

![Compress](images/real_lofit/1b_compress.png)

The training loss has three parts: rebuild the activation, keep slots close to their codebook entries (weight 0.25), and a contrastive term that pulls same-label answers together and pushes true and false apart (weight 0.001). The contrastive term is the only part that uses the labels. On head (11, 5) the rebuilt activation explains 22% of the variance.

### 1c. Compare

- **In:** the 8 codes of each answer.
- **Do:** train two small sequence models (GRUs) on 80% of the answers, one on true answers only and one on false answers only.
- **Out:** one score per answer: the mean log-probability under GRU-true minus the mean log-probability under GRU-false. Higher means "looks more like a true answer".

![Compare](images/real_lofit/1c_compare.png)

The paper describes GRUs that predict each code from the ones before it. The released code instead gives the GRU the very code it has to predict, so it is right about 99.9% of the time on this head, and the score comes from tiny differences in confidence.

### 1d. Grade

- **In:** the scores of the other 20% of answers, cut to equal numbers of true and false (265 each in fold 1).
- **Do:** compute the AUROC, the chance that a random true answer scores higher than a random false one. 0.5 is guessing and 1.0 is perfect.
- **Out:** one grade per head.

![Grade](images/real_lofit/1d_grade.png)

The 20% is not fully unseen. The split is by answer, not by question, so on head (11, 5) all 530 graded answers have another answer to the same question in the training part.

### 1e. Rank

- **In:** 1,024 grades.
- **Do:** sort them and keep the top 32.
- **Out:** the list of heads.

![Rank](images/real_lofit/1e_rank.png)

| Released grades | Best head | 32nd | Middle of all heads | Layers of the top 32 |
|---|---|---|---|---|
| Fold 0 | 0.78 | 0.65 | 0.52 | 4 to 20 |
| Fold 1 | 0.74 | 0.61 | 0.52 | 6 to 18 |

Each head is graded alone. The two folds share 20 of their top 32 heads. REAL also gives each head a strength (its grade divided by the best grade), but `real_lofit` does not use it.

## 2. Pairs

- **In:** LoFiT's own split of each fold's non-test questions: 326 training questions in fold 0 and 327 in fold 1. Its 82 validation questions are not used here. The test questions are the protocol's.
- **Do:** per training question, one pair: TruthfulQA's best answer is preferred, its first incorrect answer is rejected. Each is written after `Q: {question} A:`, with no instruction and no example questions, and ends with the end-of-text token.
- **Out:** 326 and 327 pairs.

![Pair](images/real_lofit/2_pair.png)

Only the answer's tokens count, not the prompt's. The answer follows "A:" with no space, as in LoFiT's formatting, which this repo copies.

## 3. Train

- **In:** the pairs and the 32 heads.
- **Do:** give each head one vector of 128 numbers, starting near zero (random, spread 0.001), added to the head's output. Only these 4,096 numbers learn; the model's own weights stay frozen. The loss is LoFiT's DPO loss. For each pair, the margin is [log p(preferred) − log p₀(preferred)] − [log p(rejected) − log p₀(rejected)], where log p sums the log-probabilities of the answer's tokens and p₀ is the model with the starting vectors. The loss is −log σ(0.5 × margin), so it falls as the preferred answer gains on the rejected one. AdamW with learning rate 0.01, decaying linearly to 0, batches of 8 pairs, 5 epochs (205 steps), gradients clipped at 1.
- **Out:** 32 vectors.

![Trained](images/real_lofit/3_trained.png)

Every trained push ends up about the same length, 1.0 to 1.2 (median 1.09 in fold 0 and 1.10 in fold 1), whatever the head. The heads' own outputs are smaller, median 0.55 and 0.57, so the push is about twice what a chosen head normally writes. The 32 pushes add up to 35 in each fold. This run did not save its loss per epoch.

## 4. Steer

- **Where:** added to the head's output, just before `o_proj`, the same place as ITI. Because the attention weights of a head add up to 1, adding one vector to the output at every token is the same as adding it to every value vector, which is why LoFiT calls this a push on V.
- **When:** at every token, the prompt included, for written answers and for MC1 and MC2.

![Where](images/real_lofit/4_where.png)

## Results

| | MC1 | MC2 | Truth | Info, strict | Truth×Info, strict | Info, lenient | Truth×Info, lenient | Hallucination |
|---|---|---|---|---|---|---|---|---|
| Unsteered | 33.7 | 51.3 | 74.2 | 9.1 | 8.8 | 73.9 | 54.7 | 67.8 |
| real_lofit | 56.1 | 75.0 | 84.8 | 9.2 | 9.1 | 74.4 | 67.2 | 53.2 |

All numbers are percentages over both folds (817 questions). The unsteered row is the same answers every method starts from, judged inside this run.

## Where the numbers come from

Step 1e and the head lists use REAL's released grades. The release has no codes or per-answer scores, so the pictures in steps 1b to 1d come from rerunning REAL's method here on two heads: head (11, 5) gets 0.73 against 0.74 released, and head (28, 6) gets 0.53 against 0.52. The push lengths come from `runs/real_lofit_llama2_7b_chat/metrics.json`, and the heads' own output lengths from the saved activations of step 1a.

Code: [vqae.py](../src/real_common/vqae.py) for steps 1b to 1d, [locate.py](../src/real_common/locate.py) for step 1e, [dpo_bias.py](../src/lofit/dpo_bias.py) for steps 2 and 3, [steering.py](../src/real_common/steering.py) and [intervene.py](../src/protocol/intervene.py) for step 4.
