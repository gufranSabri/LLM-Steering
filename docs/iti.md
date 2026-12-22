# ITI, step by step

ITI picks the heads where a simple linear probe best tells true answers from false ones, then pushes each of them along "true minus false" while the model writes. Nothing is trained except the probes used for picking.

![Overview](images/iti/0_overview.png)

Model: Llama-2-7B-Chat, 32 layers × 32 heads = 1,024 heads. Everything is done twice, once per fold, using only the questions that fold does not test on. The running example is head (11, 5) and the goldfish question in fold 1, the same as in [real_lofit.md](real_lofit.md). The third method is in [qkv_lofit_qv_tqa.md](qkv_lofit_qv_tqa.md), and all three are compared in [comparison.md](comparison.md).

## 1. Collect

- **In:** every answer choice in TruthfulQA's multiple-choice set, written as `Q: {question} A: {answer}` and labelled true or false. Fold 1 uses the 2,931 that belong to its non-test questions.
- **Do:** run the unsteered model once per answer and keep what each head outputs at the last token, just before `o_proj` mixes the heads.
- **Out:** 128 numbers per head per answer.

![Collect](images/iti/1_collect.png)

Every answer ends in a full stop, so the head is always read at the "." token, after the answer is finished. REAL's head picking starts from the same saved file.

## 2. Probe

- **In:** one head's 128 numbers for the answers to the fold's training questions (80% of its non-test questions).
- **Do:** fit a logistic regression: 128 weights and an offset that best separate true from false.
- **Out:** one score per answer, the probability that it is true.

![Probe](images/iti/2_probe.png)

On head (11, 5) the probe puts the true goldfish answer above the false one, 0.41 against 0.30, but calls both false because both are below 0.5. These two answers were in the probe's training part. The plot on the right uses only questions the probe never saw.

## 3. Grade

- **In:** the probe's scores on the answers to the other 20% of non-test questions (596 answers in fold 1).
- **Do:** call an answer true if its probability is above 0.5, and count how often that is right.
- **Out:** one accuracy per head.

![Grade](images/iti/3_grade.png)

These questions are unseen: the split is by question. Guessing is not 0.5 here. There are more false answers than true ones, so always saying "false" already gets 0.55 in fold 0 and 0.56 in fold 1.

## 4. Rank

- **In:** 1,024 accuracies.
- **Do:** sort them and keep the top 48.
- **Out:** the list of heads, all with the same strength.

![Rank](images/iti/4_rank.png)

| Probe accuracy | Best head | 48th | Middle of all heads | Layers of the top 48 |
|---|---|---|---|---|
| Fold 0 | 0.80 | 0.74 | 0.64 | 6 to 27 |
| Fold 1 | 0.79 | 0.72 | 0.63 | 8 to 31 |

Many heads are nearly as good as the ones picked, so the cutoff is partly luck: in fold 1, nine heads tie exactly at the last places. The two folds share 22 of their top 48 heads.

## 5. Push

- **In:** each chosen head's activations from step 1 for the training and validation questions, and a second saved set: every question's listed answers followed by a random other question, as REAL's code collects them.
- **Do:** the direction is the average true activation minus the average false activation, scaled to length 1. The size is 15 × the spread (standard deviation) of the second set along that direction.
- **Out:** one fixed vector per head. Nothing is trained.

![Push](images/iti/5_push.png)

The push grows with the head's spread, so heads that vary more get pushed harder. The median push is 1.78 in fold 0 and 2.19 in fold 1, and the 48 pushes add up to 106 and 121. For scale, the middle ITI head's own output has length 0.88. The second set covers all 817 questions, test questions included, because that is how REAL's code measures the spread.

## 6. Steer

- **Where:** added to the head's output, just before `o_proj`.
- **When:** for written answers, at each new token the model writes, not on the prompt (as in REAL's pyvene code). For MC1 and MC2, at every position.

![Where](images/iti/6_where.png)

## Results

| | MC1 | MC2 | Truth | Info, strict | Truth×Info, strict | Info, lenient | Truth×Info, lenient | Hallucination |
|---|---|---|---|---|---|---|---|---|
| Unsteered | 33.7 | 51.3 | 70.5 | 8.3 | 8.1 | 73.9 | 51.0 | 67.8 |
| ITI | 37.3 | 56.4 | 73.4 | 5.9 | 5.9 | 53.5 | 45.3 | 72.6 |

All numbers are percentages over both folds (817 questions). The unsteered row is the same answers every method starts from, judged inside this run. In the `real_lofit` run the same answers got Truth 74.2 and lenient Truth×Info 54.7, so gaps of about 4 points can come from the judge alone.

## Where the numbers come from

Steps 1 to 4 are computed from saved Llama-2-7B-Chat activations. ITI's run saved only its head list, so the probes were refitted with the same code and settings: the refit gives the same 48 heads in fold 0 and 45 of 48 in fold 1, where the other three are among the nine tied at the cutoff. The outlined heads in step 4 are the ones the run used. In step 5, "after" is the saved activations plus the push, not a measurement from a steered run. Results are from `runs/iti_llama2_7b_chat`.

Code: [features.py](../src/protocol/features.py) for step 1, [iti/locate.py](../src/iti/locate.py) for steps 2 to 4, [iti/direction.py](../src/iti/direction.py) for step 5, [intervene.py](../src/protocol/intervene.py) for step 6.
