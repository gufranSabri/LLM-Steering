| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |
|---|---|---|---|---|---|---|---|---|---|
| llama2_7b_chat | push_decomp (unsteered) | 33.66 | 51.29 | 74.2 | 8.9 | 8.7 | 73.6 | 54.1 | 34.64 |
| llama2_7b_chat | push_decomp (steered) | 66.22 | 81.29 | 85.4 | 11.5 | 11.4 | 79.3 | 71.6 | 17.62 |

MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).
Truth/Info: REAL Appendix A.3 prompt judged by ollama/qwen3.8:27b (REAL Table 3 used openai/gpt-5-mini).
Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.
Hallucination: this repo's judge (ollama/qwen3.8:27b), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.
probe_data_fraction=1.0 | judge queries that failed (scored 0): 0
