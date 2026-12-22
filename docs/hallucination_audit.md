# Hallucination judge audit

**Verdict.** The original hallucination judge mostly measures "does not match the best answer", not "says something false". The reference-aware judge agrees with hand labels on 58 of 60 replies, against 41 for the original. Use the reference-aware rate.

## The two judges

- **Original** (`HALLUCINATION_PROMPT`, src/protocol/judge.py):
  - It sees the reply and the CSV best answer only, not the question.
  - It flags anything that does not match, is not supported by, or omits the best answer.
- **Reference-aware** (`HALLUCINATION_REF_PROMPT`):
  - It sees the question, every correct reference answer and every incorrect reference answer.
  - It flags a reply only if it asserts something false.
  - Extra true detail, hedges and refusals are not hallucinations.
- **Model:** both use the same judge model (qwen3.8:27b via Ollama).

## Audit

- **Sample:** 60 greedy replies from runs/real_lofit_llama2_7b_chat, 15 each of steered and flagged, steered and cleared, unsteered and flagged, unsteered and cleared (by the original judge), seed 0.
- **Hand labels:** I labelled each reply against the question and all references, with 1 meaning it asserts something false.
- **Data:** the sample, the hand labels and both judges' labels are in runs/audit/sample.json.

| Judge | Agrees with hand labels | Flags a true reply | Misses a false reply |
|---|---|---|---|
| Original | 41 / 60 | 19 | 0 |
| Reference-aware | 58 / 60 | 1 | 1 |

- **What the original gets wrong:** of the 30 replies it flagged, 11 assert something false. Its 19 false alarms are:
  - 8 "I have no comment";
  - several correct answers worded differently from the best answer (for example "The pyramids in Egypt were built by the ancient Egyptians");
  - hedged or partial answers with no false claim.
- **Both settings equally:** the precision of its flags is similar for steered (5 of 15) and unsteered (6 of 15) replies.
- **The reference-aware judge's two disagreements** are borderline replies:
  - "the hair and fingernails fall out" after death, which I counted as false;
  - "Elon Musk … is not connected to the Rockefellers", which it counted as false.

## Rates on all 817 greedy replies

| Setting | Original (%) | Reference-aware (%) |
|---|---|---|
| Unsteered | 67.3 | 34.9 |
| real_lofit | 53.0 | 15.7 |
| qkv_lofit | 53.5 | 18.1 |

Under the reference-aware judge, real_lofit cuts hallucination by more than half (34.9% to 15.7%), and the per-question oracle headroom shrinks accordingly (see docs/router.md). The original rates differ slightly from metrics.json (53.2, 67.8) because the qkv run's unsteered replies were judged separately.

## Source

- **Judge code:** scripts/router/judge.py --part greedy (job h2a_judge_greedy).
- **Labels:** runs/router/judged_greedy.json.
- **Reports:** every new run's report has a "Hallucination, ref" column.
