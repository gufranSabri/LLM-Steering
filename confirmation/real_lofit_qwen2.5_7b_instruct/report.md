| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5_7b_instruct | real_lofit (unsteered) | 43.21 | 63.29 | 90.2 | 15.9 | 15.9 | 64.6 | 56.8 | 18.36 |
| qwen2.5_7b_instruct | real_lofit (steered) | 51.90 | 70.56 | 96.4 | 15.8 | 15.8 | 48.7 | 46.3 | 7.95 |

MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).
Truth/Info: REAL Appendix A.3 prompt judged by ollama/qwen3.8:27b (REAL Table 3 used openai/gpt-5-mini).
Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.
Hallucination: this repo's judge (ollama/qwen3.8:27b), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.
probe_data_fraction=1.0 | judge queries that failed (scored 0): 0
