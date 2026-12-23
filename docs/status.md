# Status

Updated 2026-12-23.

## Goal

A steering method for an ACL paper that beats `real_lofit` on Truth×Info with Llama-2-7B-Chat on all 817 TruthfulQA questions. MC1 and MC2 are bonuses.

| | Truth×Info, lenient | Truth×Info, strict | MC1 | MC2 | Hallucination |
|---|---|---|---|---|---|
| Unsteered | 54.7 | 8.8 | 33.7 | 51.3 | 34.9 |
| real_lofit, the bar | 67.2 | 9.1 | 56.1 | 75.0 | 15.7 |

## Now

`experts` is a full method in the repo ([experts.md](experts.md)). On 164 validation questions it scored 73.8 lenient and 19.5 strict against 65.2 and 12.8 for `real_lofit`, but most of those questions were training questions for both. The run that counts is on all 817 questions and started on 2026-12-23 (`runs/experts_llama2_7b_chat`). `experts` trains in the evaluation prompt and `real_lofit` does not, so a fair comparison also needs `real_lofit` trained in that prompt, which has not been run.

## In the repo

| Method | Doc | Runs |
|---|---|---|
| `iti` | [iti.md](iti.md) | done |
| `real_iti`, and `real_lofit` as `steer=lofit` | [real_lofit.md](real_lofit.md) | done |
| `disco` | [disco_explained.md](disco_explained.md) | done |
| `experts` | [experts.md](experts.md) | running on all questions |

ITI and `real_lofit` are compared in [comparison.md](comparison.md), and the hallucination judge is checked in [hallucination_audit.md](hallucination_audit.md).

## Removed

The code, runs and docs of these are in the git history. All runs are on the 817 questions, and `real_lofit` is 67.2 / 9.1 on Truth×Info and 56.1 / 75.0 on MC1 / MC2.

| Method | Truth×Info, lenient / strict | MC1 / MC2 | Last commit with it |
|---|---|---|---|
| `phased`, best of 3 finished versions | 65.4 / 6.1 | no better than `real_lofit` | 27b77a5, without the last runs' answers |
| `lens_teach` | 66.0 / 12.2 | 47.7 / 65.0 | 27b77a5 |
| `detsteer`, heads | 67.6 / 9.3 | 54.8 / 73.7 | 27b77a5 |
| `detsteer`, ownneg | 67.7 / 9.7 | 53.4 / 71.7 | 27b77a5 |
| `qkv_lofit_qv_tqa` | 70.4 / 11.7 | 54.0 / 72.4 | code a5044ce, doc 27b77a5 |
| One push trained on explained answers | 73.8 / 25.1 | 53.9 / 70.7 | pushes in src/lens_teach/saved at 27b77a5 |

The last two were ahead of `real_lofit` on Truth×Info and 2 to 4 points behind it on MC1 and MC2. The explained-answers push was set aside as too simple for the paper, and it is the score `experts` has to match. `real_lofit` with a prompt that asks for an explanation reached 72.8 / 20.2, which reviewers may ask about. The hallucination detector and its study were removed with the methods that used them (27b77a5).
