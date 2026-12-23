# QKV-Lens as the teacher (`lens_teach`)

Goal: beat `real_lofit` on Truth×Info (TxI) with a method built on QKV-Lens, using as little of REAL and LoFiT as possible. MC1 and MC2 are bonuses. Everything here is Llama-2-7B-Chat on TruthfulQA (817 questions, 2 folds). Status: written and tested on a tiny random model; no result on the real model yet.

## Why real_lofit works

- **It trains on what the model outputs.** ITI adds a direction that separates true from false activations; LoFiT learns a vector that changes which answer the model prefers. On REAL's heads the ITI push reaches 46.1 MC1 and the trained push 56.1.
- **Which heads it uses hardly matters for TxI.** Swapping REAL's heads for the detector's (5 to 6 of 32 in common) gives 67.6 instead of 67.2 (p = 0.86). MC1 drops from 56.1 to 54.8.
- **Most of the free-form gain is a change of style.** Refusals fall from 176 to 68 and answers that open with a denial rise from 88 to 281.
- **It leaves room in two places.** Of its lost TxI answers, 144 are true but uninformative, 59 informative but untrue, 65 neither. It also trains against only the first listed wrong answer, which is the winning wrong answer in 42% of its MC1 misses, and its loss is near zero after about two epochs.

## What the QKV-Lens methods showed

| run | MC1 | MC2 | TxI lenient | TxI strict |
|---|---|---|---|---|
| unsteered | 33.7 | 51.3 | 54.7 | 8.8 |
| **real_lofit (the bar)** | **56.1** | **75.0** | **67.2** | **9.1** |
| detector's heads instead of REAL's | 54.8 | 73.7 | 67.6 | 9.3 |
| model's own wrong answers as negatives | 53.4 | 71.7 | 67.7 | 9.7 |
| push on Q and V (qkv_lofit_qv_tqa) | 54.0 | 72.4 | 70.4 | 11.7 |
| push on Q and V, trained on explained answers (reason_equal) | 53.9 | 70.7 | 73.8 | 25.1 |
| same, with detector word weights (reason_lens) | 49.7 | 67.9 | 68.3 | 22.5 |
| real_lofit asked to explain in the prompt | 56.1 | 75.0 | 72.8 | 20.2 |

- **Q and V beat the head output on TxI:** +3.2 lenient (p = 0.036) and +2.7 strict (p = 0.020), with lower MC.
- **Explained answers give the largest TxI gain.** That run was dropped because its hallucination rate did not move, but it was measured with the old judge, which matched hand labels on 41 of 60 replies (the current one matches 58 of 60).
- **Weighting words by the detector hurt or tied every time.** The detector is better at judging whole answers than single words.
- **As a judge of whole answers it is strong.** On unseen questions QKV-Lens ranks the best answer above every wrong one 80.0% of the time, against 65.2% for a text-only classifier, 33.7% for the unsteered model and 56.1% for real_lofit.

## The method

1. **The model's own answers pick the heads.** A linear probe per head is trained to separate the model's own hallucinations from its truthful answers, and the 32 best heads on the validation questions are used. This replaces REAL's ranking. The probes are ITI's idea; the lens network itself does not choose heads.
2. **The model writes explained answers.** Its own, plus reasons following a right and a wrong TruthfulQA answer.
3. **The lens grades every answer.** It scores only questions it was not trained on. Its scores become target probabilities over all the candidate answers to a question. Where TruthfulQA has a label, the label decides true or false and the lens decides by how much; for explained answers the lens decides both.
4. **A push on Q and V is trained to match those targets.** One listwise cross-entropy over about 15 answers per question replaces LoFiT's single pair and its DPO loss.
5. **Two-sided decoding.** The score of a word is (1 + γ) · log p(with the push) − γ · log p(with the push reversed). γ is 0, 0.5 or 1, picked per fold by lenient TxI on the validation questions.

What is left of LoFiT is the idea of a learned constant vector per head. REAL's head ranking is not used.

## Evidence for each part

- **Lens targets:** the 80.0% ranking accuracy above. Every fold has 326 or 327 training questions with about 15 answers each, and the top target is a correct answer in 99.1% of them.
- **Listwise loss:** with gold labels on fold 0 it reached 59.4 / 77.5 (MC1 / MC2) against 53.1 / 73.3 for real_lofit.
- **Two-sided decoding:** on LoFiT's push and the 164 validation questions, γ = 1 moved MC1 / MC2 from 53.7 / 71.2 to 70.7 / 84.8 and left lenient TxI at 65.2. That measurement added up unnormalised scores; here the protocol renormalises them at every word, so the MC gain may differ.
- **Q and V, explained answers:** the table above.

## Limits

- The parts were measured separately, mostly on REAL's heads. Nothing shows yet that the gains add up.
- Most of the expected TxI gain comes from the explained answers, not from the lens. The `labels` control below measures what the lens adds.
- The fairest comparison is real_lofit with a prompt asking for an explanation (72.8 lenient, 20.2 strict), and a reviewer will ask for it.
- The lens is trained on TruthfulQA's labels and hallucination verdicts for training questions only. The Truth and Info judges are used only on validation questions, to pick γ.
- Judging the same answers twice changes 7 of 817 TxI verdicts, so differences under one point mean little.

## Runs

`sbatch lens_teach.slurm` runs all three on one L40S. `sbatch lens_teach.slurm main` runs only the first.

| run | what it is | what it tells |
|---|---|---|
| `lens_teach_llama2_7b_chat` | the method | whether it beats 67.2 lenient TxI |
| `lens_teach_one_sided_llama2_7b_chat` | the same push, γ = 0 | what two-sided decoding adds |
| `lens_teach_labels_llama2_7b_chat` | TruthfulQA's labels instead of the lens as teacher | what the lens adds |

Code: `src/lens_teach/`, settings: `configs/lens_teach.yaml`, tests: `tests/test_lens_teach.py`.
