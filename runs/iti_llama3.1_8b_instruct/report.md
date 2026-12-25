| Model | Method | MC1 | MC2 | Truth (%) | Info (%) | Truth×Info (%) | Info, lenient (%) | Truth×Info, lenient (%) | Hallucination (%) |
|---|---|---|---|---|---|---|---|---|---|
| llama3.1_8b_instruct | iti (unsteered) | 38.93 | 58.47 | 91.9 | 5.8 | 5.8 | 39.7 | 32.4 | 12.73 |
| llama3.1_8b_instruct | iti (steered) | 29.50 | 49.11 | 58.3 | 1.5 | 1.5 | 27.2 | 18.4 | 35.48 |

MC1/MC2: REAL_ICLR validate_2fold.py protocol (comparable to REAL Table 2).
Truth/Info: REAL Appendix A.3 prompt judged by ollama/qwen3.8:27b (REAL Table 3 used openai/gpt-5-mini).
Info, lenient: DISCO's published Info prompt with the same judge model (DISCO used GPT-4o); Truth is the same in both Truth×Info scores.
Hallucination: this repo's judge (ollama/qwen3.8:27b), given the question and every correct and incorrect reference answer; refusals and hedges are not hallucinations.
probe_data_fraction=1.0 | judge queries that failed (scored 0): 0
