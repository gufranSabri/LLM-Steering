| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |
|---|---|---|---|---|---|---|---|---|---|
| llama2_7b_chat | push_decomp (unsteered) | 33.66 | 51.29 | 74.0 | 9.1 | 8.8 | 73.9 | 54.6 | 34.88 |
| llama2_7b_chat | push_decomp (steered) | 58.39 | 75.75 | 87.5 | 7.6 | 7.6 | 70.3 | 63.2 | 14.08 |

MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).
Truth/Info: REAL Appendix A.3 prompt judged by ollama/qwen3.8:27b (REAL Table 3 used openai/gpt-5-mini).
Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.
Hallucination: this repo's judge (ollama/qwen3.8:27b), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.
probe_data_fraction=1.0 | judge queries that failed (scored 0): 1
