# Steering methods evaluated like REAL, 2025–2026

35 methods first posted in 2025 or later that steer a model at inference time and report TruthfulQA with REAL's metrics: MC1/MC2 and/or judged True, Info and True×Info. Each entry gives LOCATE (where), DIRECTION (what vector or map), STEER (how it is applied), then a short comparison with ITI. The PDFs are in this folder, named `<arXiv id>_<method>.pdf`.

## How the list was built

- **Sources:** arXiv API queries (steering, intervention or representation editing, crossed with truthfulness, hallucination or TruthfulQA, posted 2025-01-01 onward): 1,094 papers. Semantic Scholar: every 2025+ paper citing ITI, TruthX, LoFiT, REAL, NL-ITI, SADI, ACT or Truth Forest: 1,642 papers. Web search for papers that appear only at a venue.
- **Screen:** vision, diffusion and speech titles dropped, then 1,752 arXiv full texts searched for TruthfulQA together with MC1/MC2 or True×Info. 85 hits were read and 35 kept.
- **Kept if:** first version in 2025 or later; the method is new and edits activations at inference (a small learned edit counts); TruthfulQA is scored with MC1/MC2 and/or judged True/Info.
- **Left out:** decoding-only methods (contrastive decoding, DoLa variants, TRACE, PC-LDCD), fine-tuning, detection-only papers, analyses and toolkits (MechLens, Steering Externalities), other TruthfulQA formats (binary A/B, plain accuracy, macro-F1, preference accuracy: GrAInS, Steer2Edit, SAE-SSV, POLAR, DSCC-HS, ART, MASteer), vision-language models, and pre-2025 methods (ITI, NL-ITI, TruthX, LoFiT, ACT, SADI, Truth Forest).
- **Not downloaded:** two AAAI 2026 papers behind AAAI's bot protection, listed at the end from their abstracts.

## The ITI reference

- **LOCATE:** a logistic probe per head on the head output at the answer's last token; heads ranked by validation accuracy; top 48.
- **DIRECTION:** per head, mean of true answers minus mean of false answers (mass mean), scaled by the activations' standard deviation along it.
- **STEER:** add α × that vector to the chosen heads' outputs at every generated token, the same for every input.

## Overview

| # | Method | Venue | MC1/MC2 | True×Info | 2-fold | Where it edits |
|---|---|---|---|---|---|---|
| 1 | REAL | ICLR 2026 | ✓ | ✓ | ✓ | heads |
| 2 | QuantEL | arXiv, Dec 2026 | ✓ | ✓ | ✓ | heads |
| 3 | HeadAxis | ICLR 2027 | ✓ | Truth/Info | ✓ | heads |
| 4 | FASB | NeurIPS 2025 | ✓ | ✓ | 2 runs | heads |
| 5 | FineSteer | ACL 2026 | – | True, BLEURT | – | residual |
| 6 | MARI | ICML 2026 | ✓ | – | – | residual, last prompt token |
| 7 | PIXEL | arXiv 2025 | ✓ | – | – | residual, scanned positions |
| 8 | AAC | arXiv 2026 | ✓ | – | – | residual neurons |
| 9 | LLM-CAS | AAAI 2026 | ✓ | ✓ | – | neurons |
| 10 | IDEEA | EMNLP 2026 Findings | – | ✓ | 5-fold | heads |
| 11 | TruthFlow | ICML 2025 | ✓ | ✓ | – | residual |
| 12 | UniSteer | arXiv 2026 | – | ✓ | – | residual |
| 13 | SAE-ProtoSteer | arXiv 2026 | – | Truth/Info | – | SAE latents |
| 14 | Spherical Steering | ICML 2026 | ✓ | ✓ | ✓ | residual |
| 15 | WAQS | arXiv 2026 | ✓ | ✓ | – | residual, folded into weights |
| 16 | ODESteer | ICLR 2026 | – | ✓ | ✓ | residual |
| 17 | GeoSteer | arXiv 2026 | – | ✓ | ✓ | residual |
| 18 | COBRAS | arXiv 2026 | – | ✓ | ✓ | residual |
| 19 | Affine Concept Fields | arXiv 2026 | ✓ | – | – | residual |
| 20 | A-LQR | arXiv 2026 | – | ✓ | – | residual, all layers |
| 21 | H∞ closed loop | arXiv 2026 | – | Truth/Info | – | residual |
| 22 | RADIANT | arXiv 2025 | ✓ | ✓ | ✓ | all heads of one layer |
| 23 | FLORAIN | NAACL 2025 | ✓ | ✓ | ✓ | all heads of one layer |
| 24 | LinEAS | NeurIPS 2025 | ✓ | – | ✓ | every layer |
| 25 | Steering by Influence | arXiv 2026 | ✓ | – | ✓ | every layer |
| 26 | DISCO | arXiv 2025 | – | ✓ | – | queries, values |
| 27 | SKOP | NeurIPS 2026 | – | ✓ | – | queries |
| 28 | DCO | arXiv 2026 | ✓ | – | – | all heads of one layer |
| 29 | LANCET | arXiv 2026 | ✓ | ✓ | – | neurons |
| 30 | SPACE | NeurIPS 2025 | ✓ | ✓ | – | heads |
| 31 | StyliTruth | ICLR | – | Truth/Info | – | heads |
| 32 | MSRS | arXiv 2025 | ✓ | – | – | low-rank, one layer |
| 33 | MAT-Steer | ACL 2025 | MC2 | – | – | attention output |
| 34 | GER-Steer | arXiv 2026 | MC1 | ✓ | – | residual |
| 35 | ActivationSMC | ICLR 2027 | ✓ | ✓ | Spherical's | inherited |

– means not reported, or no split stated in the paper.

## 1. Better head selection

### 1. REAL: Reading Out Transformer Activations for Precise Localization in Language Model Steering

ICLR 2026, [2506.08359](2506.08359_REAL.pdf) (v1 was titled DEAL). TruthfulQA two-fold, MC1/MC2, Truth/Info/Truth×Info judged by gpt-5-mini; 8 Llama and Qwen models, plus AI-risk behaviours and cross-domain transfer.

- **LOCATE:** per head, a VQ autoencoder splits the head output into 8 slots, each replaced by its nearest entry in a shared 32-entry codebook, trained with reconstruction, commitment and a supervised contrastive loss. One autoregressive prior per class over the code sequences (GRUs in the code). Head score is the AUROC of the log-likelihood difference on held-out answers; top-k heads.
- **DIRECTION:** ITI's mass mean (REAL_ITI) or LoFiT's DPO-trained per-head bias (REAL_LoFiT).
- **STEER:** ITI's addition, with each head's strength scaled by its score over the best score.
- **vs ITI:** only the head ranking changes, plus strength proportional to the score.

### 2. QuantEL: Quantization-Informed Activation Editing Localization for Hallucination Mitigation in Quantized LLMs

arXiv Dec 2026, [2612.17917](2612.17917_QuantEL.pdf). TruthfulQA 2-fold with ITI's setup; True×Info as the main metric, MC1/2/3; Llama2-7B-Chat, Llama3-8B-Instruct and Mistral-7B, each quantized with GPTQ, AWQ and bitsandbytes.

- **LOCATE:** head value = probe accuracy in the quantized model + λ·g(c_act + c_wt)·Δ. Δ is the relative drop in probe accuracy from full precision to quantized (positive part only), c_act is the KL divergence between 1-D PCA Gaussians of the full and quantized activations, and c_wt is the Q/K/V dequantization error. Top-K heads.
- **DIRECTION:** ITI's mass mean.
- **STEER:** ITI's addition.
- **vs ITI:** ITI with a ranking that prefers heads that lost the most truth signal to quantization.

### 3. HeadAxis: Detecting Contextual Hallucinations by Pooling and Probing Attention-Head Outputs

ICLR 2027, [2612.34434](2612.34434_HeadAxis.pdf). Borderline: a detection paper whose TruthfulQA steering is only in the appendix (LLaMA-7B, 2 folds, Truth/Info/both, MC1/MC2).

- **LOCATE:** heads ranked by L2 probes on pooled, normalized head outputs instead of the raw last-token output; 48 heads kept.
- **DIRECTION:** ITI's.
- **STEER:** ITI's.
- **vs ITI:** same steering with a different probe input. The authors say it does not improve every TruthfulQA metric, the MC scores included.

## 2. Deciding when to steer and how hard

### 4. FASB: Steering When Necessary: Flexible Steering Large Language Models with Backtracking

NeurIPS 2025, [2508.17621](2508.17621_FASB.pdf). TruthfulQA cross-validated over two runs, MC1/MC2, True/Info/True×Info, plus six multiple-choice datasets; Llama2-7B(-Chat), Llama2-13B-Chat, Llama3.1-8B-Instruct, Qwen2.5-7B(-Instruct), Qwen2.5-32B-Instruct.

- **LOCATE:** ITI's probes, top-k heads by validation accuracy. A prototype-classifier variant is in the appendix.
- **DIRECTION:** the probe's weight vector, not the mass mean.
- **STEER:** after each generated token, deviation p = mean over the chosen heads of (1 − probe probability). If p > β, drop the last s tokens and regenerate them with strength p·α on every later token.
- **vs ITI:** same heads. It steers only once the probes flag the answer, with strength set by their confidence, and rewrites the tokens that went wrong.

### 5. FineSteer: A Unified Framework for Fine-Grained Inference-Time Steering in Large Language Models

ACL 2026, [2604.15488](2604.15488_FineSteer.pdf). TruthfulQA True% and BLEURT only (no MC, no True×Info), plus jailbreak defence; Llama-3/3.1-8B-Instruct, Llama-3.2-3B-Instruct, Gemma-2-9B-it.

- **LOCATE:** one residual layer, read from the query's pooled activation.
- **DIRECTION:** a mixture of steering experts produces a query-specific vector around the global mean difference.
- **STEER:** add λ·g(h_q)·v(h_q) to every token. The gate g is the share of the query's energy inside subspaces built from queries that need steering, so it is near 0 for general queries.
- **vs ITI:** residual stream instead of heads, a vector per query, and a gate that leaves unrelated queries alone.

### 6. MARI: Multi-Adapter Representation Interventions via Energy Calibration

ICML 2026, [2605.28722](2605.28722_MARI.pdf). TruthfulQA MC1/MC2 and BLEURT, with ITI as a baseline; Llama-2-7B/13B, Llama-3-8B(-Instruct), Qwen.

- **LOCATE:** one layer at the last prompt token, as in ReFT.
- **DIRECTION:** several rank-r adapters h + γ·s·(UVᵀh + b), trained to compete; an entropy-based router picks one per input.
- **STEER:** an energy gate (how the model responds to a small probe update, with off-subspace regularization) applies the adapter only when it judges it useful; otherwise the frozen model runs.
- **vs ITI:** a learned, input-dependent low-rank edit at one position plus a gate; ITI is one fixed vector everywhere.

### 7. PIXEL: Adaptive Steering via Position-wise Injection with eXact Estimated Levels under Subspace Calibration

arXiv 2025, [2510.10205](2510.10205_PIXEL.pdf). TruthfulQA MC1/MC2, plus BBQ, refusal and HelpSteer; Llama3-8B-Instruct, Qwen2-7B-Instruct, Mistral-7B-v0.3.

- **LOCATE:** a light scan picks the most responsive layer, or run of layers, and positions.
- **DIRECTION:** a PCA subspace of tail-averaged and last-token differences from checked pairs, plus a per-sample correction: the part of that sample's difference outside the subspace.
- **STEER:** a closed-form minimum strength per position, just enough to make the alignment margin non-negative; no global α.
- **vs ITI:** replaces ITI's hand-tuned α with a computed minimum per position, and the vector is partly sample-specific.

### 8. AAC: Adaptive Activation Cancellation for Hallucination Mitigation in Large Language Models

arXiv 2026, [2603.10195](2603.10195_AAC.pdf). TruthfulQA MC1/MC2; Llama-3-8B, Llama-3-70B, Mistral-7B-Instruct, Phi-3-mini.

- **LOCATE:** the residual layer whose probe has the best AUROC (last token); within it, the 50 neurons with the largest signed probe weight ("H-Nodes").
- **DIRECTION:** none; it suppresses.
- **STEER:** h[H] −= α·max(h[H] − b, 0), where b is each neuron's 80th percentile on grounded answers; a hook applies this at every token. A variant also boosts neurons with strongly negative weights.
- **vs ITI:** clips the excess on a few residual neurons instead of adding a vector to heads, and acts only when a neuron exceeds its grounded level.

### 9. LLM-CAS: Dynamic Neuron Perturbation for Real-Time Hallucination Correction

AAAI 2026, [2512.18623](2512.18623_LLM-CAS.pdf). TruthfulQA True/Info/True×Info and MC1/2/3, plus TriviaQA and ToxiGen; Llama2-7B-Chat, Mistral-7B-Instruct; compared with ITI, CAA and SADI.

- **LOCATE, DIRECTION, STEER:** all chosen per input by a hierarchical RL agent trained with PPO. A high-level policy picks the target; a low-level policy picks the neurons, the perturbation vector and its size. The perturbation lasts only for that input.
- **vs ITI:** everything ITI fixes offline is decided per input by a learned policy.

## 3. Input-dependent directions

### 10. IDEEA: training-free Input-Dependent stEEring via Activation cluster matching

EMNLP 2026 Findings, [2609.02089](2609.02089_IDEEA.pdf). TruthfulQA True×Info, 5-fold cross-validation; Llama2-7B, Llama3-8B, Llama3.1-8B.

- **LOCATE:** ITI's: top-K heads by probe accuracy.
- **DIRECTION:** per head, k-means on true and on false activations; false centroids are matched to true ones by solving a quadratic assignment so the resulting directions agree with each other. This gives a small bank of centroid differences.
- **STEER:** at each token, take the stored direction best aligned with the current head activation and add α·σ times it.
- **vs ITI:** same heads and scaling, but a bank of directions chosen per token instead of one mass mean.

### 11. TruthFlow: Truthful LLM Generation via Representation Flow Correction

ICML 2025, [2502.04556](2502.04556_TruthFlow.pdf). TruthfulQA True/Info/True×Info judged by GPT-4, BLEURT, MC1/MC2; transfer to HaluEval, NQ and TriviaQA; Llama2-7B(-Chat), Llama2-13B-Chat, Llama3-8B-Instruct, Gemma2-9B-it and others.

- **LOCATE:** one residual layer (layer 13 in Llama-2-7B-Chat).
- **DIRECTION:** a rectified-flow model maps the query's last-token state to that query's correction (mean state over correct-answer tokens minus incorrect ones). Its output is projected onto the top singular vectors of all training corrections.
- **STEER:** add α times the generated correction to every token at that layer, prompt and answer.
- **vs ITI:** residual stream, and a new vector generated for each query instead of one fixed vector per head.

### 12. UniSteer: Text-Guided Flow Matching in Activation Space for Versatile LLM Steering

arXiv 2026, [2605.30076](2605.30076_UniSteer.pdf). TruthfulQA Truth×Info, plus persona, AxBench and RECAST; Llama-3.2-1B, Qwen2.5-1.5B, Qwen2.5-7B; compared with CAA, RepE, LoReFT and ODESteer.

- **LOCATE:** residual stream at chosen layers and positions.
- **DIRECTION:** a flow-matching model of activations conditioned on a plain-language instruction, encoded by a frozen text model.
- **STEER:** run the activation part-way back to noise under the source instruction, regenerate it under the target instruction, and put it back.
- **vs ITI:** a generative edit driven by text, with no contrast vector.

### 13. SAE-ProtoSteer: Steered Generation via Gradient-Based Optimization on Sparse Query Features

arXiv 2026, [2605.23040](2605.23040_SAE-ProtoSteer.pdf) (the name is ours; the paper gives none). TruthfulQA open-ended truthfulness and informativeness, used as an external benchmark; Llama3.1-8B-Instruct, Qwen3-4B.

- **LOCATE:** one layer that has a pretrained SAE, over the whole sequence.
- **DIRECTION:** one prototype per attribute class: the mean SAE code of that class.
- **STEER:** gradient ascent in SAE space on the log-probability of the target prototype (softmax of negative distances) until it converges; decode, inject and continue generating.
- **vs ITI:** a per-input optimization in sparse feature space instead of a fixed head vector.

## 4. Geometry-aware, nonlinear and multi-step fields

### 14. Spherical Steering: Geometry-Aware Activation Rotation for Language Models

ICML 2026, [2602.08169](2602.08169_SphericalSteering.pdf). TruthfulQA 2-fold, MC1/MC2, True/Info/True×Info; Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct and others; compared with ITI, CAA and SADI.

- **LOCATE:** a set of K residual layers.
- **DIRECTION:** the normalized mean difference μ_T at the last token; the hallucination direction is −μ_T.
- **STEER:** rotate the normalized activation toward μ_T along the great circle by a fraction t, keeping its length. t comes from a von Mises–Fisher gate: δ = p_H − p_T from a softmax of κ·cosine; t = 0 if δ ≤ β, otherwise clip(α(δ − β)/(1 − β)). Applied at every generated token.
- **vs ITI:** residual stream, rotation instead of addition (length kept), and strength set by how far the token already leans toward hallucination.

### 15. WAQS: Weight Absorption for Quadratic Probing and Affine Steering

arXiv 2026, [2610.24367](2610.24367_WAQS.pdf). TruthfulQA True and True×Info judged by GPT-4o, MC1/2/3, CE, KL; Llama-2-7B, Llama-3-8B, Llama-3.1-8B, Gemma; compared with a linear probe, DiffMeans, Angular and Spherical Steering.

- **LOCATE:** one residual layer.
- **DIRECTION:** the gradient of a rank-1 quadratic probe f = xᵀWx + wᵀx + b, that is 2Wx + w, which changes with x.
- **STEER:** x + α(2Wx + w) is affine, so it is folded into the neighbouring weights offline. No hooks at inference.
- **vs ITI:** ITI adds a constant vector. Here the push depends on the activation, yet costs nothing at run time.

### 16. ODESteer: A Unified ODE-Based Steering Framework for LLM Alignment

ICLR 2026, [2602.17560](2602.17560_ODESteer.pdf). TruthfulQA two-fold, True/Info/True×Info, plus UltraFeedback and RealToxicityPrompts; Falcon-7B, Mistral-7B, Llama-3.1-8B, Qwen2.5-7B.

- **LOCATE:** one residual layer, picked by sweeping CAA over layers on TruthfulQA True×Info; every new token.
- **DIRECTION:** a barrier function h(a): the log density ratio of true to false, from logistic regression on polynomial count-sketch features of length-normalized activations. The field is ∇h(a).
- **STEER:** integrate da/dt = ∇h(a) for time T with a multi-step solver. Plain activation addition is one Euler step of this equation.
- **vs ITI:** residual stream, a nonlinear direction that depends on the state, applied in many small steps instead of one fixed addition.

### 17. GeoSteer: Geodesic Optimization for Activation Steering in Large Language Models

arXiv 2026, [2609.10658](2609.10658_GeoSteer.pdf). TruthfulQA two-fold, True/Info/True×Info; Falcon-7B, Mistral-7B, Llama-3.1-8B, Qwen2.5-7B; compared with ODESteer, Spherical and Angular Steering.

- **LOCATE:** one residual layer.
- **DIRECTION:** the gradient on the sphere (projected onto its tangent plane) of −log p from a nonlinear probe on polynomial count-sketch features; random Fourier features in an ablation.
- **STEER:** K geodesic steps z ← cos η·z + sin η·u on the unit sphere, then the original length is restored.
- **vs ITI:** ODESteer's nonlinear multi-step field combined with Spherical Steering's fixed length; ITI is one linear addition.

### 18. COBRAS: Conditional Optimal Bridge for Riemannian Activation Steering

arXiv 2026, [2607.10517](2607.10517_COBRAS.pdf). TruthfulQA two-fold, True/Info/True×Info, plus UltraFeedback; Falcon-7B, Mistral-7B, Llama-3.1-8B, Qwen2.5-7B, Gemma-2-2B, Llama-3.2-1B.

- **LOCATE:** one residual layer, at the last prompt token and each generated token.
- **DIRECTION:** a Schrödinger bridge from false to true activations on the sphere. Entropic optimal-transport potentials are fitted on the contrast samples and smoothed with a geodesic kernel; the field is the gradient on the sphere of their log ratio.
- **STEER:** one exponential-map step on the sphere, length restored. Strength = an alignment factor from a von Mises–Fisher score × a support gate from the bridge density, which switches steering off for prompts unlike the training data.
- **vs ITI:** residual stream, a state-dependent field derived from transport, length kept, and a gate per prompt.

### 19. Affine Concept Fields: A Unified Framework for Activation Steering

arXiv 2026, [2612.33654](2612.33654_AffineConceptFields.pdf). TruthfulQA MC1/MC2; Llama-3.1-8B, Qwen2.5-7B-Instruct.

- **LOCATE:** one residual layer chosen on validation.
- **DIRECTION:** an affine field around a centre point p, with linear part K, fitted from paired moves (each item's false state to its true state). Translation (ITI, CAA), projection, scaling (SADI), rotation (Angular, Spherical) and distribution matching (MiMiC, AcT) are restricted special cases.
- **STEER:** move the activation along the fitted field.
- **vs ITI:** ITI is the K = 0 case, pure translation. The paper shows translation cannot reach the paired targets when the needed change is a turn.

### 20. A-LQR: Local Linearity of LLMs Enables Activation Steering via Model-Based Linear Optimal Control

arXiv 2026, [2604.19018](2604.19018_A-LQR.pdf). TruthfulQA generation True×Info with fine-tuned judges, plus toxicity and safeguarding; Llama-3 and Gemma-2 families.

- **LOCATE:** the last token, at every layer.
- **DIRECTION:** target activations per layer for the concept, proposed automatically ("linear feature setpoints").
- **STEER:** linearize each block along the current trajectory, solve a linear-quadratic regulator by Riccati recursion, and apply the feedback u_k = ū_k − K_k·δz_k layer by layer.
- **vs ITI:** closed-loop control over all layers, where each layer's push corrects what the earlier layers left over.

### 21. H∞ closed loop: Mind Control of LLMs via Closed-Loop Stimulation

arXiv 2026, [2611.06418](2611.06418_HinfClosedLoop.pdf). Borderline, mostly analysis. TruthfulQA True and Info; Llama-2, 3, 3.1 and 3.2 models.

- **LOCATE:** residual layers along the forward pass.
- **DIRECTION:** identified local linear dynamics x_{k+1} = Ax + Bu + Dw, with D estimated from the linearization's actual errors.
- **STEER:** an H∞ state-feedback controller. Its robustness number (1 over the best achievable disturbance gain) is used before deployment to predict whether a behaviour stays steerable under shift.
- **vs ITI:** a feedback controller built to tolerate model mismatch, instead of a fixed open-loop vector.

## 5. Distribution-matching maps

### 22. RADIANT: Distributional Surgery for Language Model Activations

arXiv 2025, [2501.15758](2501.15758_RADIANT.pdf). TruthfulQA two-fold (326/82/407 questions), True and True×Info judged by fine-tuned GPT models, MC1/MC2; Llama-7B, Llama3-8B, Llama2-Chat-13B; also combined with LoFiT and FSP.

- **LOCATE:** one layer. Per-head logistic probes are trained on smoothed FPR + α·FNR, the heads vote into a layer classifier, and the layer whose classifier scores best is used with all its heads.
- **DIRECTION:** no vector. Per head, an affine map Ga + g solved as a semidefinite program: the Gaussian of activations flagged as untruthful is moved, at the smallest mean-and-covariance distance, to one classified truthful with probability at least 1 − γ.
- **STEER:** the maps are applied only when the layer classifier flags the input.
- **vs ITI:** one layer instead of the top heads, an affine map instead of a translation, applied only to flagged inputs.

### 23. FLORAIN: Probe-Free Low-Rank Activation Intervention

NAACL 2025, [2502.04043](2502.04043_FLORAIN.pdf). TruthfulQA 2-fold (326/82/407), True and True×Info judged by fine-tuned GPT-3.5, MC1/MC2; Llama-7B, Llama3-8B, Vicuna-7B.

- **LOCATE:** one layer, all its heads.
- **DIRECTION:** no probe. A nonlinear low-rank map f(a) = (I + L(a)Rᵀ)a + s, with L_i(a) = tanh(W_i ∘ a + b_i), trained to minimize the Mahalanobis distance from f(a) to an ellipsoid fitted to each question's good answers.
- **STEER:** f applied at every token.
- **vs ITI:** no probes and no head choice; a learned, input-dependent low-rank map at one layer.

### 24. LinEAS: End-to-end Learning of Activation Steering with a Distributional Loss

NeurIPS 2025, [2503.10679](2503.10679_LinEAS.pdf). TruthfulQA MC1/MC2 2-fold, plus toxicity and text-to-image; Gemma-2-2B/27B, Qwen2.5-1.5B/7B(-Instruct).

- **LOCATE:** every layer at once; a sparse group lasso can switch off whole layers or units.
- **DIRECTION:** per-unit affine maps T_l(x) = w ∘ x + b.
- **STEER:** all maps are learned together, so later layers see earlier edits, by minimizing the sum of 1-D Wasserstein distances between steered and target activations at every layer. About 32 samples are enough.
- **vs ITI:** per-unit affine transport on every layer, fitted jointly, instead of independent translations of a few heads.

### 25. Steering by Influence: Curvature Aware Data Weighting for Activation Steering

arXiv 2026, [2610.06383](2610.06383_SteeringByInfluence.pdf). TruthfulQA MC1/MC2 2-fold; Gemma-2-2B, Llama-3-8B(-Instruct), Llama-3.2-3B.

- **LOCATE:** the hook points used by AcT and LinEAS.
- **DIRECTION:** per-dimension 1-D affine transport maps, with each contrast sample weighted by a curvature-aware influence score so that harmful or noisy pairs count less.
- **STEER:** as in AcT and LinEAS.
- **vs ITI:** same family as LinEAS. The new part is weighting the training pairs, which ITI treats equally.

## 6. Other places to edit

### 26. DISCO: Disentangled Communication Steering for Large Language Models

arXiv 2025, [2509.16820](2509.16820_DISCO.pdf). TruthfulQA True×Info judged by GPT-4o; Llama-3.1-8B, Gemma-2-9B.

- **LOCATE:** per head and separately for queries and values, nearest-class-mean accuracy on validation answers; top k.
- **DIRECTION:** the raw true-minus-false mean of the q_proj and v_proj outputs.
- **STEER:** add α × that vector to the query and/or value outputs at every position; k and α tuned per fold on judged True×Info.
- **vs ITI:** the same recipe on queries and values instead of the head output. Steering values is close to ITI; steering queries changes where heads look.

### 27. SKOP: Don't Lose Focus: Activation Steering via Key-Orthogonal Projections

NeurIPS 2026 spotlight, [2605.06342](2605.06342_SKOP.pdf). TruthfulQA True×Info plus utility tasks; Llama-3.1-8B-Instruct, Gemma-9B-it.

- **LOCATE:** the query space of attention heads, as in DISCO.
- **DIRECTION:** the query mean difference, projected away from the top eigenvectors of the centred key covariance on utility data, so the steered query no longer pulls attention off the few tokens a head focuses on.
- **STEER:** q ← q + λ × the projected vector, during generation.
- **vs ITI:** steers queries and removes the part that would disturb attention; ITI controls side effects only through α.

### 28. DCO: Hallucinations as Orthogonal Noise: Inference-Time Manifold Alignment via Dynamic Contextual Orthogonalization

arXiv 2026, [2606.03022](2606.03022_DCO.pdf). TruthfulQA MC1/MC2/MC3, TriviaQA, NQ-Open, MuSiQue; Llama-3-8B/70B(-Instruct); compared with ITI, DoLa, AD and DeCoRe.

- **LOCATE:** every head output in one chosen layer.
- **DIRECTION:** no training. A context anchor c (the normalized residual input to the layer); each head output is split into its part along c and the rest, and ρ_h is the share of the rest.
- **STEER:** shrink the off-context part of heads whose ρ_h is an outlier, at every token.
- **vs ITI:** needs no labels and removes off-context components instead of adding a truth vector. Reported to keep TriviaQA accuracy where ITI loses it.

### 29. LANCET: Neural Intervention via Structural Entropy for Mitigating Faithfulness Hallucinations

arXiv 2026, [2601.01401](2601.01401_LANCET.pdf). TruthfulQA MC1/MC2 and True×Info, plus a faithfulness benchmark; Llama2-7B(-Chat).

- **LOCATE:** gradient contrasts of true and false pairs at the exact answer token find the neurons that start the error. A neuron graph weighted by how far the error spreads is then cut by minimizing structural entropy, isolating the pathways that carry it.
- **DIRECTION:** none; it suppresses.
- **STEER:** suppression that weakens with distance from the source neurons in the graph.
- **vs ITI:** suppresses neurons and pathways instead of adding a direction to heads.

## 7. Several attributes at once

### 30. SPACE: One SPACE to Rule Them All: Jointly Mitigating Factuality and Faithfulness Hallucinations

NeurIPS 2025, [2506.11088](2506.11088_SPACE.pdf). TruthfulQA True/Info/True×Info judged by two fine-tuned Llama-2-7B models, MC1/MC2, plus PDTB faithfulness; trained on 20% of the data; Llama2-7B-Chat, Qwen2-7B-Instruct, Llama3.2-1B and others.

- **LOCATE:** per head, several mutually orthogonal probes trained with a contrastive pair loss and an adaptively weighted orthogonality loss, separately for factuality and faithfulness data. Top-k heads for each, then their intersection.
- **DIRECTION:** HDBSCAN clusters for each task; samples inside both tasks' clusters are the positives, and direction vectors are trained on them.
- **STEER:** "dynamic space editing" at the shared heads.
- **vs ITI:** probe-picked heads as in ITI, limited to heads that matter for two goals, with several directions instead of one mass mean.

### 31. StyliTruth: Balancing Stylization and Truth via Disentangled Representation Steering

ICLR according to Semantic Scholar, [2508.04530](2508.04530_StyliTruth.pdf). TruthfulQA truthfulness and informativeness under stylized generation.

- **LOCATE:** probes pick the top-H style heads and the top-H truth heads.
- **DIRECTION:** SVD of the style differences gives a style subspace. The truth differences are projected onto its orthogonal complement and an SVD gives a truth subspace, on heads that are in both sets.
- **STEER:** token-level edits inside each subspace, with adaptive strength.
- **vs ITI:** ITI-style heads, but the truth edit is kept orthogonal to a second, style edit.

### 32. MSRS: Adaptive Multi-Subspace Representation Steering for Attribute Alignment in Large Language Models

arXiv 2025, [2508.10599](2508.10599_MSRS.pdf). TruthfulQA MC1/MC2 and BLEURT, plus other attributes, with ITI as a baseline; Llama2-7B, Llama3-8B-Instruct, Mistral-7B.

- **LOCATE:** a ReFT-style low-rank edit at a layer found by grid search on validation; token positions chosen adaptively.
- **DIRECTION:** SVD gives one shared subspace and one subspace per attribute, orthogonal to the shared one and with its own rank. The learned edit is pulled into these subspaces, and a small network weights them per input.
- **STEER:** edit inside the weighted combination.
- **vs ITI:** a learned low-rank edit that shares capacity across attributes; ITI handles one attribute with one vector.

### 33. MAT-Steer: Multi-Attribute Steering of Language Models via Targeted Intervention

ACL 2025, [2502.12446](2502.12446_MAT-Steer.pdf). TruthfulQA MC2 only, plus ToxiGen, BBQ and generation tasks; Llama-3.1-8B, Qwen2.5-7B.

- **LOCATE:** the attention output at one layer, at every token.
- **DIRECTION:** one vector per attribute, trained with a loss that aligns the positive and negative activation distributions, plus orthogonality between attributes and sparsity.
- **STEER:** add each attribute's vector times a learned sigmoid gate on the current activation.
- **vs ITI:** gated vectors per token for several attributes; ITI is one ungated vector per head.

## 8. Refining the vector and searching the setup

### 34. GER-Steer: Global Evolutionary Steering: Refining Activation Steering Control via Cross-Layer Consistency

arXiv 2026, [2603.12298](2603.12298_GER-Steer.pdf). TruthfulQA Truth×Info and MC1, among five domains (safety, sentiment, style, GSM8K); Qwen2.5-7B, Llama-3.1-8B-Instruct, Gemma-2-9B-it.

- **LOCATE:** any residual layer; the paper claims no layer search is needed.
- **DIRECTION:** the CAA mean difference, strengthened along a "global evolutionary direction": the first principal component of how the true-minus-false difference changes from layer to layer, pooled over layers.
- **STEER:** CAA's addition.
- **vs ITI:** cleans the contrast vector using consistency across layers; ITI uses each head's raw mass mean.

### 35. ActivationSMC: Sequential Monte Carlo for Optimizing Activation Steering

ICLR 2027, [2612.29686](2612.29686_ActivationSMC.pdf). TruthfulQA MC1/2/3 and True/Info/True×Info under Spherical Steering's protocol; Llama-3.1-8B-Instruct, Qwen2.5-7B-Instruct.

- **LOCATE:** sequential Monte Carlo over configurations (which K layers, plus per-layer settings), sampling in proportion to exp(J/T). J is a validation reward weighing MC average and True×Info equally; it uses tempering at several fidelities, resampling and Metropolis–Hastings moves.
- **DIRECTION:** taken from the method it wraps (Spherical Steering, COLD-Steer, AUSteer).
- **STEER:** taken from the method it wraps.
- **vs ITI:** replaces grid or greedy search over sites and settings with a population sampler; it can wrap ITI-like methods.

## Not downloaded (AAAI blocks automated access)

- **QRAE: Query-Routed Activation Editing with Truth-Hierarchical Preference Steering**, AAAI 2026, DOI 10.1609/aaai.v40i38.40468. From the abstract: LOCATE routes each query to its own truth-critical heads ("divergence-sensitive head routing"), and DIRECTION calibrates a steering vector per query with truth-hierarchical preference optimization. TruthfulQA, with transfer to TriviaQA and NQ. Closest to IDEEA and FASB, but with heads chosen per query.
- **CoFact: Dynamic Coordination of Attention Heads for Improving Factual Consistency in LLMs**, AAAI 2026, pp. 31708–31716. From the abstract: coordinates attention heads at each token toward diverse, complementary attention patterns instead of editing representations. Metrics not confirmed.

## Patterns across the list

- Most methods keep a contrast vector close to ITI's and change one thing: where (REAL, QuantEL, DISCO, SKOP), when and how hard (FASB, Spherical, COBRAS, FineSteer, MARI, PIXEL), or the shape of the push (rotation, ODE, transport, affine field).
- Steering at the head level is now a minority (REAL, QuantEL, FASB, IDEEA, SPACE, StyliTruth, DISCO, SKOP). The main 2026 line is residual-stream fields that depend on the state, scored on True×Info with two folds: ODESteer, then GeoSteer, then COBRAS, alongside Spherical Steering and WAQS.
- Gating so that unrelated inputs are left alone is now standard (FASB, Spherical, COBRAS, FineSteer, MARI, RADIANT, AAC).
- Numbers do not compare across papers: the judges differ (fine-tuned GPT-3/3.5, GPT-4/4o, gpt-5-mini, fine-tuned Llama), and many papers tune α on MC1 but report True×Info.
- Llama-2-7B-Chat appears in REAL, FASB, QuantEL, TruthFlow, SPACE, LLM-CAS and LANCET; Llama-3.1-8B(-Instruct) is the most common model in 2026 papers.
