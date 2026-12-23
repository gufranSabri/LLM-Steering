# Detector-guided steering: results

Updated 2026-12-22 20:12 by scripts/detsteer_report.py, after each run of main.slurm. Llama-2-7B-Chat, REAL protocol (817 questions, 2 folds, seed 42), current hallucination judge (commit 9a396db). Code: src/detsteer/. What the detector is: docs/detector_findings.md.

Every LoFiT variant trains for the same number of steps as REAL-LoFiT (5 epochs, one pair per training question), so REAL-LoFiT is also the equal-step control. Deltas are against REAL-LoFiT; lower hallucination is better.

| run | idea | MC1 | MC2 | Hallucination (%) | ΔMC1 | ΔMC2 | ΔHallucination |
|---|---|---|---|---|---|---|---|
| unsteered | | 33.66 | 51.29 | 34.88 | | | |
| REAL-LoFiT | | 56.06 | 74.97 | 15.67 | | | |
| heads | 1 | 54.84 | 73.68 | 18.73 | -1.22 | -1.30 | +3.06 |
| weights | 2a | queued | | | | | |
| ownneg | 2b | 53.37 | 71.68 | 16.28 | -2.69 | -3.30 | +0.62 |
| scale | 3 | queued | | | | | |
| loop | 4 | queued | | | | | |
| direction | 5 | queued | | | | | |
| detloss | 6 | running or failed, see runs/detsteer_detloss_llama2_7b_chat/run.log | | | | | |

## Runs

- **heads (1):** LoFiT on the 32 heads whose outputs best separate the model's own hallucinations (per-head probe, validation AUROC)
- **weights (2a):** REAL-LoFiT with each training pair weighted by the question probe's hallucination probability (cross-fitted)
- **ownneg (2b):** REAL-LoFiT with the model's own hallucinated answer as the rejected side where it has one
- **scale (3):** REAL-LoFiT's biases scaled per question by the question probe, p / mean(p) clipped to [0, 2], in generation and MC
- **loop (4):** REAL-LoFiT's biases switched on or off per generated token by the answer probe (MC: always on)
- **direction (5):** ITI's push (48 heads, alpha 15) along truthful-minus-hallucinated directions of the model's own answers
- **detloss (6):** REAL-LoFiT trained with an extra loss that lowers the question probe's hallucination score

## Per fold

- **heads:** fold MC1 52.32, MC2 71.67, hallucination 18.1%; {'overlap_with_real': 6} | fold MC1 57.35, MC2 75.68, hallucination 19.4%; {'overlap_with_real': 5}
- **ownneg:** fold MC1 52.08, MC2 72.01, hallucination 13.9%; {'own_rejected': 179, 'pairs': 326} | fold MC1 54.66, MC2 71.35, hallucination 18.6%; {'own_rejected': 189, 'pairs': 327}
