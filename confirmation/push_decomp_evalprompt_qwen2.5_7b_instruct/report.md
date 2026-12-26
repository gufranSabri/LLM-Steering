| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |
|---|---|---|---|---|---|---|---|---|---|
| qwen2.5_7b_instruct | push_decomp (unsteered) | 43.08 | 63.29 | 90.1 | 16.8 | 16.8 | 64.9 | 56.8 | 18.60 |
| qwen2.5_7b_instruct | push_decomp (steered) | 64.26 | 80.44 | 91.9 | 29.0 | 29.0 | 89.0 | 84.2 | 14.93 |

MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).
Truth/Info: REAL Appendix A.3 prompt judged by ollama/qwen3.8:27b (REAL Table 3 used openai/gpt-5-mini).
Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.
Hallucination: this repo's judge (ollama/qwen3.8:27b), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.
probe_data_fraction=1.0 | judge queries that failed (scored 0): 0
