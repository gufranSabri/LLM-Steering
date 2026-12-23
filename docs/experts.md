# Steering experts mixed at the output

Status (2026-12-23): code and test script written and checked on a tiny model; no result on the real model yet.

## The idea

One steering vector has to fix two opposite failures: saying something false, and saying nothing useful. This method trains one expert per failure and lets the QKV-Lens router decide how much each one counts.

1. **Two experts.** Each is a push on the queries and values of the same 32 heads. The truth expert learns right over wrong answers. The informativeness expert learns an explained true answer over the same answer without the explanation, and over "I have no comment".
2. **A router.** The detector's question probe reads Q and V at the end of the question and gives p, the risk that the model will say something false. The truth expert gets weight 2p and the informativeness expert 2(1 − p).
3. **Mixing at the output.** Each expert runs as its own copy of the model, once with its push and once with the push reversed. A word's score is log p(plain) + Σ w · [log p(expert) − log p(reversed expert)]. This is the guidance used in diffusion models, with one guidance term per expert.

## Evidence so far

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
