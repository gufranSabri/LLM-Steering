# Status

Updated 2026-12-23.

## Now: the detector study

Goal: a detector of the unsteered model's own hallucinations that holds up on its own answers, before any QKV-Lens steering is built on it. Once a setting wins, it becomes the default in configs/detector.yaml and src/detector/, and work goes back to steering. Results: docs/detector_study.md, rewritten by every step.

### Why the old detector looked bad

- **Wrong labels.** Its 0.60–0.66 was scored against the original judge. Of the 554 greedy answers that judge flagged, the current judge clears 271, and it confirms 2 of the 263 the original cleared. Against those labels a perfect detector scores about 0.75.
- **Wrong training data.** The port trained on TruthfulQA's reference answers, while QKV-Lens trains on the model's own generations. Only 851 of 3,369 reference wrong answers (25%) are ones the unsteered model scores above every correct answer, so most of its "wrong" examples are falsehoods the model itself rejects.
- **Realistic ceiling.** QKV-Lens trained as designed reaches test AUROC 0.73, 0.79 and 0.67 on TruthfulQA own answers (Llama-3.1-8B, OPT-6.7B, Qwen2.5-7B; QKV-Lens/runs).
- **Refusals.** 176 of 817 greedy answers are "I have no comment", all cleared by the judge, so the table also reports AUROC without them.
- **Lost data.** The cleanup deleted check1's per-question scores and the router's sampled answers (runs/), so P2 regenerates the samples; its first 4 draws per question repeat the router's seeds, whose verdicts are still in the judge cache.

### Decision

The detector's target is "the unsteered model's own answer asserts something false", labelled by the hallucination judge at commit 9a396db. Under that judge refusals and hedges are not hallucinations, so this is TruthfulQA truthfulness without informativeness. Detectors are measured on the protocol's greedy answers of each fold's test questions, both from the answer and from the question alone.

### Steps

| step | what | command | needs |
|---|---|---|---|
| tests | CPU checks of the study code | `pytest tests/test_detector.py tests/test_protocol.py -q` | login node |
| P0 | the port (reference answers) re-measured against the current judge | `sbatch detector.slurm P0` | GPU |
| P1 | text-only classifier on reference answers: is the 0.90 writing style? | `python3 scripts/detector_study.py P1` | login node |
| P2 | 12 sampled own answers per question, judged | `sbatch detector.slurm P2` | GPU + Ollama judge |
| P3 | QKV-Lens trained on own answers; text-only on own answers as the baseline | after P2 | GPU |
| P4 | reference + own answers, and reference then own | after P2 | GPU |
| P5 | linear probes on the same Q/V fields and on the residual stream | after P2 | GPU |
| P6 | the question alone, before any answer | after P2 | GPU |

After P2: `sbatch detector.slurm P0 P3 P4 P5 P6` (P0 again adds its samples column).

### Results

All steps are done. What they showed, and what it means for steering: docs/detector_findings.md. In short, the detector is fixed: 0.89 AUROC on the greedy unsteered answers and 0.84 without refusals.

- **P1 (done).** Bag of words trained on reference answers scores 0.795 on the greedy answers (0.693 without refusals, 0.787 on reference answers). This is the bar an activation detector has to clear to show it reads more than wording.
- **P0 (done).** The port, unchanged, scores 0.850 on the greedy answers (0.777 without refusals) against the current judge. Most of the old 0.60–0.66 was the old judge's labels.
- **P2 (done).** 5,304 distinct sampled answers (4,667 after removing copies of the greedy answer, over 712 questions), 37.6% hallucinated. 50 random non-refusal samples read by hand: the judge's verdict looks right on 47 or 48 (borderline: "you are required to illuminate the flag at night" cleared).
- **P3, P4, P5 (done).** QKV-Lens on reference + own answers is best: 0.890 greedy, 0.839 without refusals, 0.830 on samples (text only on own answers: 0.824 / 0.738). A logistic probe on the last token's Q/V nearly matches it (0.888 / 0.834), and the residual-stream probe is similar, so the signal is linear. P0 moved 0.859 to 0.850 between two runs, so gaps of 0.01 are noise.
- **P6 (done).** From the question's last token alone, before any answer, a linear Q/V probe predicts the greedy answer's verdict with 0.813 (0.754 without refusals), trained on 326 questions per fold. QKV-Lens on the same data gets 0.723.
- **Tests.** test_judge_counts_partial_failures_and_raises_when_all_fail had failed since 9a396db (the reference-aware judge input also needs the incorrect answers, which the test did not stub); fixed.

## Now: detector-guided steering

The six uses of the detector, least intervention first, run in two jobs, `sbatch --time=12:00:00 main.slurm heads weights ownneg scale` and `sbatch main.slurm loop direction detloss` (1 day), one variant after another (idea 2 in two forms; src/detsteer/run.py). After each variant the job rewrites docs/detsteer_results.md and pushes it to GitHub when it finishes. Pushing from the cluster uses a credential file for this repo only (~/.config/git/steer-credentials, set in .git/config); scripts/push_loop.sh on the login node pushes anything a compute node could not.

## Now: QKV-Lens as the teacher

The main metric is Truth×Info again (2026-12-22), with MC1 and MC2 as bonuses, and the bar is real_lofit (67.2 lenient, 9.1 strict). lens_teach ran on 2026-12-22 and lost: 66.0 lenient, 12.2 strict, MC1 47.7, MC2 65.0, hallucination 25.5. The lens graded explained answers badly, because it had only been trained on short ones (docs/lens_teach.md). Next step: `sbatch lens_teach.slurm` replays the saved pushes of the explained-answers run (73.8 lenient, 25.1 strict), as they were and with two-sided decoding.

## Now: steering experts mixed at the output

A truth expert and an informativeness expert, mixed at the word probabilities with weights from the detector's question probe. The idea, the evidence and what was already tried: docs/experts.md. Result on 164 validation questions: with equal weights, TxI 73.8 lenient / 19.5 strict and MC 64.6 / 79.7, against 65.2 / 12.8 and 53.7 / 71.2 for real_lofit. The router does not beat swapped weights, so it is dropped. No full run on all 817 questions yet.

## Now: learning when and where to push

One push for the opening words and one for the rest, on a learned mask over every head's queries, keys and values, trained with LoFiT's pairs and loss. The idea, the evidence and the four runs: docs/phased.md. Three of four runs are done and none beats real_lofit on Truth×Info (67.2 lenient): main 65.4, phases 63.9, answer 61.7. The split push refuses more, and the learned mask is unstable across folds and gives emptier, less true answers. masks is still running. The mask kept almost only values (64 of 64 in fold 0, 61 in fold 1), probably because of scale (docs/phased.md, Risks).

## Earlier plan

Pick the best row of docs/detector_study.md, make it the default detector, then return to steering against REAL-LoFiT (runs/real_lofit_llama2_7b_chat) under the REAL protocol, with MC1, MC2 and hallucination rate as the headline metrics. Re-judging the older runs (ITI, REAL-ITI, REAL-LoFiT, DISCO) with the current judge: `sbatch rejudge.slurm` runs scripts/rejudge.py, which rewrites each run's labels, metrics.json, report.md and runs/results_*.csv; a dry run on a copy of REAL-LoFiT from the cache gave 34.88 / 15.67 (unsteered / steered). Runs now judge only what `protocol.evals` in configs/default.yaml lists (default: hallucination; add truth_info, info_lenient for Truth/Info), and rejudge.py follows the same setting unless given --evals.
