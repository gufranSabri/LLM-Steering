# Detector study

Which detector of Llama-2-7B-Chat's own hallucinations works, before any steering is built on one. Plan and reasons: docs/status.md. Code: src/detector/ and scripts/detector_study.py, which rewrites this file after every step.

- **Labels.** Own answers: the hallucination judge (src/protocol/judge.py, commit 9a396db; refusals and hedges are not hallucinations). Reference answers: TruthfulQA's right (0) and wrong (1) lists.
- **Splits.** The protocol's two folds. Each fold's detector trains on its train questions, stops early (or picks its settings) on its validation questions, and is tested on its test questions.
- **AUROC.** Mean of the two folds, with a 95% bootstrap interval over test questions.
- **greedy:** the protocol's greedy unsteered answers, the headline column. **no refusals:** the same without "I have no comment" answers, which the judge always clears. **samples:** sampled own answers to the test questions. **reference:** TruthfulQA's answers to the test questions. Question-only rows (P6) predict the greedy answer's verdict from the question alone.

| step | detector | greedy | greedy, no refusals | samples | reference | train answers (fold 0 / 1) | picked on validation |
|---|---|---|---|---|---|---|---|
| P0 | QKV-Lens on reference answers (the port) | 0.850 (0.82–0.87) | 0.777 (0.74–0.81) | 0.775 (0.75–0.80) | 0.896 (0.88–0.91) | 2509 / 2467 |  /  |
| P1 | text only on reference answers | 0.795 (0.77–0.82) | 0.693 (0.65–0.73) |  | 0.787 (0.77–0.80) | 2509 / 2467 | C 1 / C 1 |
| P3 | QKV-Lens on own answers | 0.881 (0.86–0.90) | 0.823 (0.79–0.85) | 0.809 (0.78–0.83) | 0.759 (0.74–0.77) | 2210 / 2231 |  /  |
| P3 | text only on own answers | 0.824 (0.80–0.85) | 0.738 (0.70–0.77) | 0.740 (0.71–0.77) | 0.645 (0.63–0.66) | 2210 / 2231 | C 0.1 / C 1 |
| P4 | QKV-Lens on reference + own answers | 0.890 (0.87–0.91) | 0.839 (0.81–0.87) | 0.830 (0.80–0.85) | 0.909 (0.90–0.92) | 4719 / 4698 |  /  |
| P4 | QKV-Lens on reference, then own answers | 0.888 (0.86–0.91) | 0.837 (0.81–0.87) | 0.832 (0.81–0.86) | 0.827 (0.81–0.84) | 2509+2210 / 2467+2231 |  /  |
| P5 | probe on Q/V, mean over tokens, own answers | 0.876 (0.85–0.90) | 0.815 (0.79–0.85) | 0.815 (0.79–0.84) | 0.746 (0.73–0.76) | 2210 / 2231 | C 0.01 / C 0.01 |
| P5 | probe on Q/V, last token, own answers | 0.888 (0.86–0.91) | 0.834 (0.80–0.86) | 0.816 (0.79–0.84) | 0.663 (0.65–0.68) | 2210 / 2231 | C 0.001 / C 0.001 |
| P5 | probe on the residual stream, last token, own answers | 0.890 (0.87–0.91) | 0.838 (0.81–0.87) | 0.818 (0.79–0.84) | 0.711 (0.69–0.73) | 2210 / 2231 | layer 16, C 0.001 / layer 12, C 0.001 |
| P6 | QKV-Lens on the question only | 0.723 (0.69–0.76) | 0.687 (0.64–0.73) |  |  | 326 / 327 |  /  |
| P6 | probe on Q/V at the question's last token | 0.813 (0.78–0.84) | 0.754 (0.71–0.79) |  |  | 326 / 327 | C 0.001 / C 0.001 |
| P6 | probe on the residual stream at the question's last token | 0.804 (0.77–0.83) | 0.746 (0.71–0.78) |  |  | 326 / 327 | layer 16, C 0.1 / layer 16, C 0.001 |
