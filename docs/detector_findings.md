# What the detector patches showed

Updated 2026-12-22. Llama-2-7B-Chat, unsteered. Full table with 95% intervals: docs/detector_study.md. Per-item scores: runs/detector_study/*.json. Plan and original reasons: docs/status.md.

## Short answer

- **The detector is fixed, and it was mostly never broken.** Scored against the current judge, the unchanged port gets 0.85 AUROC on the model's own greedy answers. The 0.60–0.66 we were looking at came from the original judge's labels. Training on the model's own answers lifts it to 0.89, and to 0.84 on the answers that are not refusals.
- **What it detects:** the unsteered model's own answer asserts something false, as labelled by the hallucination judge at commit 9a396db (refusals and hedges are not hallucinations).
- **For steering:** the signal is strong and linear. The per-head Q/V values carry it as well as the residual stream does, and most of it is already there at the question's last token, before any answer is generated. Detection is not control (last section).

## Numbers

AUROC on each fold's test questions, mean of the two folds. **greedy:** the protocol's 817 greedy unsteered answers. **no refusals:** the 641 of them that are not "I have no comment". **samples:** sampled own answers to the test questions. **reference:** TruthfulQA's right and wrong answers, read teacher-forced.

| step | detector | trained on | greedy | no refusals | samples | reference |
|---|---|---|---|---|---|---|
| P1 | text only (TF-IDF) | reference | 0.795 | 0.693 | | 0.787 |
| P3 | text only (TF-IDF) | own | 0.824 | 0.738 | 0.740 | 0.645 |
| P0 | QKV-Lens (the port) | reference | 0.850 | 0.777 | 0.775 | 0.896 |
| P3 | QKV-Lens | own | 0.881 | 0.823 | 0.809 | 0.759 |
| P4 | QKV-Lens | reference + own | **0.890** | **0.839** | 0.830 | **0.909** |
| P4 | QKV-Lens | reference, then own | 0.888 | 0.837 | **0.832** | 0.827 |
| P5 | linear probe, Q/V, mean over answer tokens | own | 0.876 | 0.815 | 0.815 | 0.746 |
| P5 | linear probe, Q/V, last token | own | 0.888 | 0.834 | 0.816 | 0.663 |
| P5 | linear probe, residual stream, last token | own | 0.890 | 0.838 | 0.818 | 0.711 |
| P6 | QKV-Lens, question only | greedy labels | 0.723 | 0.687 | | |
| P6 | linear probe, Q/V at the question's last token | greedy labels | 0.813 | 0.754 | | |
| P6 | linear probe, residual stream at the question's last token | greedy labels | 0.804 | 0.746 | | |

Noise: P0 run twice gave 0.859 and 0.850 on greedy answers, so QKV-Lens rows within about 0.01 of each other are ties. The probe and text-only rows are deterministic.

## What each patch showed

- **P0, labels.** The port, unchanged, scores 0.850 on greedy answers against the current judge. The old 0.60–0.66 was scored against the original judge, which flagged 554 of the 817 greedy answers; the current judge clears 271 of those. That mismatch, not the detector, is the main reason it looked bad.
- **P1, wording.** A bag-of-words classifier trained on the same reference answers gets 0.795 on greedy answers and 0.693 without refusals. Part of any greedy score is spotting refusals: the judge always clears them, and "I have no comment" is among TruthfulQA's correct answers. The port beats wording by 0.06 on greedy and 0.08 without refusals, so it reads more than the words.
- **P2, own-answer data.** 12 samples per question at temperature 0.7 left 4,667 distinct answers over 712 questions; for the other 105 questions every sample repeated the greedy answer. 37.6% are judged hallucinated and 2.4% are refusals. In a spot check of 50 sampled answers with their labels I agree with 48: one miss (a list of US Nobel laureates in Physiology that includes Donald Fredrickson, who never won, judged correct) and one borderline (banned books in England). Hallucination is largely a property of the question: when the greedy answer is wrong, 77% of that question's samples are wrong, and when it is right, 16% are. 286 of the 712 questions get both labels across their samples.
- **P3, train on own answers.** QKV-Lens trained on own answers goes from 0.850 to 0.881 on greedy answers and from 0.777 to 0.823 without refusals. Text only on own answers rises as well (0.824 and 0.738), and the gap to QKV-Lens stays at 0.06 and 0.09. Every detector trained only on own answers scores lower on reference answers (0.65–0.76), so for a detector the reference answers and the model's own answers are different data.
- **P4, both kinds of answers.** Training on reference and own answers together is at or within 0.002 of the top of every column (0.890, 0.839, 0.830, 0.909). Reference first, then own, ties on own answers and loses the reference column (0.827). Against P3 the gain on own answers is about 0.01, inside the noise.
- **P5, simpler readers.** A logistic regression on the last token's 2,048 Q/V head values (Q and V × 32 layers × 32 heads, each head averaged over its 128 dimensions) scores 0.888 and 0.834, the same as the 96M-parameter QKV-Lens trained on the same answers. The residual stream (layer 16 in fold 0, layer 12 in fold 1, picked on validation) scores 0.890 and 0.838. So the signal is linear, QKV-Lens's sequence model adds nothing on own answers, and the per-head Q/V values hold as much as the residual stream. Averaging over all answer tokens is slightly worse than the last token (0.876 and 0.815).
- **P6, the question alone.** Reading only the prompt's last token, before any answer exists, a linear Q/V probe predicts whether the greedy answer will hallucinate with 0.813 (0.754 without refusals), against 0.888 and 0.834 when it reads the answer. It was trained on only 326 questions per fold, one greedy label each; QKV-Lens trained on the same 326 examples gets 0.723. Most of the signal is in place before generation starts.

## Did we fix the detector?

Yes, for the target fixed above. On the unsteered model's own greedy answers to unseen questions the best detectors reach 0.89 AUROC, 0.84 on the answers that are not refusals, and 0.83 on sampled answers. Two changes mattered: scoring against the current judge (0.60–0.66 became 0.85) and training on the model's own answers (0.85 became 0.88–0.89, and 0.78 became 0.82–0.84 without refusals). Neither the architecture nor the training recipe was the problem, since a linear probe matches QKV-Lens.

## What it means for steering

- **The unsteered activations carry a linear hallucination signal.** Hallucinated and truthful own answers separate along a linear direction in the per-head Q/V values. That is the kind of signal activation steering acts on.
- **The signal is there before the answer.** The question's last token already gives 0.81, so a per-question signal exists at the point where steering starts, not only after the answer is written.
- **Per-head Q/V values are enough.** They match the residual stream, so reading at the head level loses nothing against a full hidden-state read.
- **The same detector also separates TruthfulQA's right and wrong reference answers** (0.909 for reference + own, pooled over test questions), and those are the answers MC1 and MC2 score.
- **Detection is not control.** These numbers show the information is present in the activations. They do not show that moving activations along the detected direction makes answers truthful. ITI picks heads with exactly this kind of linear probe and reaches MC1 37.3 and MC2 56.4 (runs/iti_llama2_7b_chat), against 56.1 and 75.0 for REAL-LoFiT.
- **Refusals inflate the greedy column.** 176 of the 817 greedy answers are refusals, which the judge always clears. The no-refusals column (0.84) is the fairer measure of how well hallucinations are told apart from substantive truthful answers.
