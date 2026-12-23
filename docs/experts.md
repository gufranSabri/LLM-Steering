# Steering experts mixed at the output

Status (2026-12-23): tested on 164 validation questions. The two experts with equal weights look good; the detector as router does not help. No full run on all 817 questions yet.

## The idea

One steering vector has to fix two opposite failures: saying something false, and saying nothing useful. This method trains one expert per failure and lets the QKV-Lens router decide how much each one counts.

1. **Two experts.** Each is a push on the queries and values of the same 32 heads. The truth expert learns right over wrong answers. The informativeness expert learns an explained true answer over the same answer without the explanation, and over "I have no comment".
2. **A router.** The detector's question probe reads Q and V at the end of the question and gives p, the risk that the model will say something false. The truth expert gets weight 2p and the informativeness expert 2(1 − p).
3. **Mixing at the output.** Each expert runs as its own copy of the model, once with its push and once with the push reversed. A word's score is log p(plain) + Σ w · [log p(expert) − log p(reversed expert)]. This is the guidance used in diffusion models, with one guidance term per expert.

## Result (2026-12-23, 164 validation questions)

Mixing the two experts works, the router does not. real_lofit on the same questions: TxI 65.2 lenient, 12.8 strict, MC1 53.7, MC2 71.2.

| mixture | TxI lenient | TxI strict | MC1 | MC2 | refusals |
|---|---|---|---|---|---|
| truth expert alone | 59.1 | 6.7 | 58.5 | 75.1 | 50 |
| informativeness expert alone | 65.2 | 22.0 | 34.8 | 50.4 | 0 |
| explained-answers push | 70.7 | 27.4 | 50.0 | 68.5 | 7 |
| explained-answers push, guided | 67.7 | 25.6 | 66.5 | 79.5 | 5 |
| both experts, added inside the network | 66.5 | 15.9 | 54.3 | 73.8 | 1 |
| **both experts, guided, equal weights (mix_mirrored)** | **73.8** | **19.5** | **64.6** | **79.7** | **1** |
| both experts, guided, router weights | 68.3 | 21.3 | 63.4 | 81.6 | 4 |
| both experts, guided, router weights swapped | 67.7 | 19.5 | 64.0 | 76.8 | 9 |

- **The experts complement each other.** Together they fix 35 and break 12 questions against the truth expert (p = 0.001), and fix 27 and break 14 against the informativeness expert (p = 0.06).
- **Output beats inside at equal strength.** mix_mirrored against mix_inside: TxI 18 fixed, 7 broken (p = 0.04); MC1 24 to 7 (p = 0.003). Without the reversed pushes (mix_output) only MC improves clearly.
- **The router adds nothing to TxI or MC1.** Against swapped weights: TxI 16 to 15, MC1 12 to 13. MC2 is 4.8 points higher (standard error 2.2). Equal weights are at least as good, so the router is dropped.
- **The MC gain comes from the guidance, not from having two experts.** One guided push already reaches 66.5 / 79.5.
- **It is not better than the explained-answers push on TxI.** 17 fixed, 12 broken (p = 0.46), and strict TxI is lower (p = 0.04). Its advantage is MC, by 14.6 and 11.2 points.
- **Caution.** mix_mirrored is the best of 12 mixtures on 164 questions. Its 8.6-point lead over real_lofit is 14 questions (unpaired p about 0.1), so it may shrink on all 817.

## Evidence before the test

- **Mixing at the output beats mixing inside.** The same two pushes, on all 817 questions: averaged inside the network 56.3 / 74.1 (MC1 / MC2), multiplied at the output 66.8 / 83.0, real_lofit alone 56.1 / 75.0. TxI stayed at 67.2. Part of the gap is strength, because averaging halves each push; the test compares them at equal strength.
- **The router can tell the failures apart.** Among failed answers, the question probe separates untrue from uninformative with AUROC 0.83 on the unsteered model, 0.68 on real_lofit and 0.75 on lens_teach. Part of this is built in, because the detector counts refusals as safe.
- **The experts differ.** The truth push and the explained-answers push have cosine 0.27 and 0.25 on Q, 0.39 and 0.33 on V (folds 0 and 1).
- **Guidance does not cost TxI.** With γ = 1 on the 164 validation questions, LoFiT's push stays at 65.2 while MC1 / MC2 go from 53.7 / 71.2 to 70.7 / 84.8. lens_teach's push goes from 65.2 to 68.9, which is about 6 questions and could be noise.

## What was already tried here and lost

| idea | result |
|---|---|
| mixture of 4 experts inside the network | MC1 53.4 to 54.1, TxI 63.5 to 64.1 |
| low-rank, question-dependent push | MC1 57.9, TxI 64.0 |
| diffusion denoiser on Q and V, added to LoFiT | TxI 48.2 to 59.8 on validation, against 65.9 |
| steering only the questions the detector flags | TxI 58.0 for the riskiest half, against 67.2 |

Flow matching on activations is published (TruthFlow, ICML 2025; UniSteer, 2026), and ODESteer (ICLR 2026) covers the ODE view.

## Closest published work

- **Activation Steering Decoding (ACL 2025):** contrasts a push with its reverse, for vision-language models. The reversed push alone is therefore not new.
- **FineSteer (ACL 2026) and MAT-Steer (ACL 2025):** several steering vectors with gates, mixed inside the network.
- **DExperts (ACL 2021):** expert and anti-expert models combined at the output, using separate fine-tuned models.
- A few web searches found no paper that routes steering vectors at the output. That is not a full literature check.

## The test

`sbatch experts.slurm`, about 1 hour. It trains the informativeness expert, then scores 12 mixtures on the 164 validation questions, which no push was trained on. The result goes to runs/experts_probe/report.md.

| comparison | question |
|---|---|
| mix_output against mix_inside | does mixing at the output help at equal strength? |
| mix_routed against mix_mirrored and mix_routed_swapped | does the detector's router help, or does any weighting do? |
| mix_routed against explained | does it beat the best single push? |
| explained_guided against explained_x3 | is guidance better than steering three times harder? |

With 164 questions, TxI differences under about 7 points are not reliable. The MC differences seen so far are larger than that.

Every word needs up to 5 copies of the model, so generation is slower than with a single push.

Code: src/lens_teach/experts.py, scripts/experts_probe.py, tests/test_experts.py.
