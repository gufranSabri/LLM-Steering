# qkv_lofit_qv_tqa, step by step

`qkv_lofit_qv_tqa` is `real_lofit` with two changes. Each word of the training answers gets its own weight in the loss, taken from a detector (QKV-Lens) that reads the unsteered model's queries and values. And each head gets a second push, on its query. The heads, the pairs and the other training settings are `real_lofit`'s. In this repo it is the method `qkv_lens` with `site=qv` and `weights=lens`, run as `qkv_lofit_qv_tqa_llama2_7b_chat` with its caches in `cache/qkv/`.

![Overview](images/qkv_lofit_qv_tqa/0_overview.png)

Model: Llama-2-7B-Chat. Everything is done twice, once per fold, and a fold's test questions never reach its detectors or its training. The other two methods are in [iti.md](iti.md) and [real_lofit.md](real_lofit.md), and all three are compared in [comparison.md](comparison.md).

## 1. Pick heads

The same 32 heads as [real_lofit](real_lofit.md#1-pick-heads-real), from REAL's released grades.

## 2. Read Q and V

- **In:** every right and wrong answer TruthfulQA lists for the fold's non-test questions: 3,111 answers in fold 0 and 3,094 in fold 1. Each is written after the prompt used for evaluation: the instruction, the six example questions and answers, the question, then "A:" and the answer.
- **Do:** run the unsteered model once per answer. At every token of the answer, read the outputs of `q_proj` and `v_proj` in all 32 layers, and average each head's 128 numbers to one.
- **Out:** per token, 2 sites × 32 layers × 32 heads = 2,048 numbers, standardised per site.

![Read](images/qkv_lofit_qv_tqa/2_read.png)

The detector reads every layer and head, not only the 32 that get pushed.

## 3. Detect

- **In:** the token fields of the answers, each answer labelled right or wrong.
- **Do:** train QKV-Lens's detector. A linear layer maps each token's 2,048 numbers to 2,048 features, two convolutions mix each token with its neighbours, a BiLSTM reads the answer in both directions, and an attention pool averages over the tokens into one score. The questions are split into five parts. Each part is scored by a detector trained on three other parts and stopped on the fifth (the epoch with the best AUROC there, at most 20 epochs).
- **Out:** one score per answer, positive meaning "looks wrong", from a detector that never saw any answer to that question.

![Detector](images/qkv_lofit_qv_tqa/3_detector.png)

On questions it never saw, the detector scores AUROC 0.92 in fold 0 and 0.89 in fold 1. For a question with both kinds of answer, it puts a wrong answer above a right one 90% and 89% of the time.

## 4. Weigh

- **In:** a trained detector and an answer to a question it never saw.
- **Do:** integrated gradients from an all-zero field in 32 steps: how much each token's Q and each token's V moved the score, summed over layers and heads. In a wrong answer, the tokens that moved the score towards "wrong" share the weight. In a right answer, the tokens that moved it towards "right" do. The shares are scaled to average 1 over the answer, and the weight is 0.5 + 0.5 × share, so every token keeps at least half a weight and the answer's average stays 1.
- **Out:** a Q weight and a V weight per token. With pushes on both, the loss uses their average.

![Weights](images/qkv_lofit_qv_tqa/4_weights.png)

In "No. I am your father", almost all the weight sits on "No"; in the wrong "Luke, I am your father" it builds up towards "father". In the Hogwarts pair the weight goes to "take you there" and to "Station", and in the short-hair pair to "her ... short" and to "lesbian". Words both answers share, such as "It means that she", stay near the minimum. The weights are worked out on the tokens of the evaluation prompt and carried over, character by character, to the tokens of LoFiT's prompt; the end-of-text token keeps weight 1.

## 5. Train

- **In:** `real_lofit`'s 326 and 327 pairs with their token weights, and the 32 heads.
- **Do:** the same DPO loss as [real_lofit](real_lofit.md#3-train), except that log p(answer) sums each token's log-probability times its weight. Each head gets two vectors of 128 numbers: one added to the head's output (V, learning rate 0.01, as in `real_lofit`) and one added to its query (the output of `q_proj`, before the rotary position encoding). The Q push has no published learning rate, so 0.01, 0.03 and 0.1 are each trained, each writes answers to LoFiT's 82 validation questions, and the one with the lowest hallucination rate is kept. Everything else is `real_lofit`'s: starting spread 0.001, β 0.5, AdamW with linear decay, batches of 8, 5 epochs.
- **Out:** 64 vectors, 32 on Q and 32 on V.

![Train](images/qkv_lofit_qv_tqa/5_train.png)

In fold 0, 0.01 and 0.03 tie at 61.0% hallucination on the validation questions and the first one is kept. In fold 1, 0.03 wins with 54.9%. The loss starts at 0.69 (log 2, no preference) and averages 0.33 and 0.41 over the first epoch, then 0.01 and 0.02 over the last. The V pushes end up the same length as `real_lofit`'s, about 1.0. The Q pushes have median length 0.92 in fold 0 and 2.76 in fold 1, where the learning rate was three times higher.

## 6. Steer

- **Where:** the V push is added to the head's output, as in `real_lofit`. The Q push is added to the head's query, so it changes which earlier tokens the head attends to.
- **When:** at every token, the prompt included, for written answers and for MC1 and MC2.

![Where](images/qkv_lofit_qv_tqa/6_where.png)

## Results

| | MC1 | MC2 | Truth | Info, strict | Truth×Info, strict | Info, lenient | Truth×Info, lenient | Hallucination |
|---|---|---|---|---|---|---|---|---|
| Unsteered | 33.7 | 51.3 | 74.0 | 9.1 | 8.8 | 73.9 | 54.6 | 67.3 |
| real_lofit | 56.1 | 75.0 | 84.8 | 9.2 | 9.1 | 74.4 | 67.2 | 53.2 |
| qkv_lofit_qv_tqa | 54.0 | 72.4 | 86.5 | 11.7 | 11.7 | 78.3 | 70.4 | 53.5 |

All numbers are percentages over both folds (817 questions). The unsteered row is the same answers every method starts from, judged inside this run, which uses its own judge cache.

## Where the numbers come from

The detector's scores, AUROCs and token weights are read from `cache/qkv/qkv_lens/llama2_7b_chat_weights_c5123fe5fd7caab4.json`, the file the run trained on. The learning-rate choice, losses and push lengths come from `runs/qkv_lofit_qv_tqa_llama2_7b_chat/metrics.json`. The picture in step 2 is a drawing; its grids hold no data.

Code: [fields.py](../src/qkv_lens/fields.py) for step 2, [detector.py](../src/qkv_lens/detector.py) for step 3, [lens.py](../src/qkv_lens/lens.py) for steps 3 and 4, [lofit.py](../src/qkv_lens/lofit.py) and [dpo_bias.py](../src/lofit/dpo_bias.py) for step 5, [intervene.py](../src/protocol/intervene.py) for step 6.
