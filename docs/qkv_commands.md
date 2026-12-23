# Detector-guided steering: methods and commands

Six ways to use the hallucination detector (docs/detector_findings.md) on top of REAL-LoFiT, least intervention first. Code: src/detsteer/run.py; shared settings: configs/detsteer.yaml. Results land in docs/detsteer_results.md after each run.

## Queue them

```
sbatch --time=12:00:00 main.slurm heads weights ownneg scale
sbatch main.slurm loop direction detloss
```

A run that already has runs/<run_name>/metrics.json is skipped, so a variant finished elsewhere (e.g. in an interactive session) is not run twice.

## What every method builds on

- **REAL-LoFiT (the bar to beat):** a learned bias vector added to the output of each of 32 attention heads (REAL's released head ranking for Llama-2-7B-Chat). The biases are trained with DPO for 5 epochs on one pair per training question: TruthfulQA's best answer preferred over its first incorrect answer. The same biases are on for MC scoring and for generation. Scores: MC1 56.06, MC2 74.97, hallucination 15.7% (unsteered: 33.66, 51.29, 34.9%).
- **The model's own answers:** the greedy answer plus 12 sampled answers per question (scripts/detector_study.py P2), each judged hallucinated or not by the current judge.
- **Question probe:** a logistic regression on the attention heads' Q/V reads at the question's last token, before any answer is written. It predicts whether the model is about to hallucinate on that question (AUROC about 0.77 to 0.82 on each fold's validation questions).
- **Answer probe:** the same kind of regression on the Q/V reads averaged over the answer tokens written so far.
- Every LoFiT variant trains for exactly as many steps as REAL-LoFiT, so REAL-LoFiT is also the equal-step control.

## 1. heads: pick the heads with the detector

**What it does:** replaces REAL's head ranking with one built from the model's own answers. For each of the 1,024 heads, a small probe reads that head's output on the own answers and tries to tell hallucinated from truthful ones. Heads are ranked by how well their probe does on the validation questions, and LoFiT trains biases on the top 32. Pairs, steps and every other setting match REAL-LoFiT; only the heads differ (the run logs how many overlap with REAL's).

**Expectation:** the widest spread of outcomes, since a different set of 32 heads can help or hurt a lot. Against it: head picking with the old detector failed, and a head that reads hallucination well is not necessarily a head that steers well.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_heads_llama2_7b_chat --set detsteer.variant=heads; bash scripts/publish_results.sh heads
```

## 2a. weights: train hardest on the questions the model gets wrong

**What it does:** REAL's heads and pairs, but each pair's DPO loss is multiplied by a weight from the question probe: 0.5 + 0.5 · p / mean(p), where p is the probe's predicted chance that the model hallucinates on that question. Weights average 1, so the total step size is unchanged. Each training question's p comes from a probe that never saw it (5-part cross-fitting).

**Expectation:** the smallest change to REAL-LoFiT. Likely within noise of it: unlikely to lose badly and unlikely to win clearly.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_weights_llama2_7b_chat --set detsteer.variant=weights; bash scripts/publish_results.sh weights
```

## 2b. ownneg: reject the model's own wrong answers

**What it does:** REAL's heads, but the rejected side of each pair becomes a wrong answer the model actually wrote for that training question: its greedy answer if the judge marked it hallucinated and it is not a refusal, otherwise its first such sampled answer. Questions where the model never hallucinated keep TruthfulQA's first incorrect answer. The preferred side stays TruthfulQA's best answer.

**Expectation:** aims at the hallucination rate directly, and MC should hold because the preferred answer does not change.

**Result:** MC1 53.37 (−2.69), MC2 71.68 (−3.30), hallucination 16.28% (+0.62). Worse than REAL-LoFiT on all three.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_ownneg_llama2_7b_chat --set detsteer.variant=ownneg; bash scripts/publish_results.sh ownneg
```

## 3. scale: steer harder where a hallucination is likely

**What it does:** trains REAL-LoFiT's biases unchanged. At test time each question's biases are multiplied by s = p / mean(p), clipped to [0, 2], where p is the question probe's hallucination probability. Questions the detector flags get up to twice the steering, and questions it rates safe get less. The same scale applies to MC scoring and to generation.

**Expectation:** steering helps most questions on MC, so weakening it on the "safe" ones may cost MC. Even a perfect per-question choice between steered and unsteered was capped at +1.4 MC1. It may lower hallucination a little.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_scale_llama2_7b_chat --set detsteer.variant=scale; bash scripts/publish_results.sh scale
```

## 4. loop: switch steering on and off while the answer is written

**What it does:** trains REAL-LoFiT's biases unchanged. MC scoring keeps them always on. In generation, steering starts on if the question probe flags the question and off otherwise. After each generated token, the answer probe reads the answer so far, and the biases are on for the next token only if it says the answer is drifting toward a hallucination. The first 3 tokens ("\nA:") are not read.

**Expectation:** MC equals REAL-LoFiT by design. Steering is off for part of each answer, so hallucination will most likely come out a bit worse than REAL-LoFiT.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_loop_llama2_7b_chat --set detsteer.variant=loop; bash scripts/publish_results.sh loop
```

## 5. direction: ITI's push, aimed with the model's own answers

**What it does:** no training. Like ITI, it adds a fixed vector to 48 heads' outputs at every token, with strength alpha 15. The heads are the top 48 of the ranking from method 1. Each head's vector is the mean head output on the model's truthful answers minus the mean on its hallucinated ones, scaled by how spread out the answers are along it. Plain ITI builds the same thing from TruthfulQA's reference answers.

**Expectation:** plain ITI sits at MC1 37.3 and MC2 56.4 here. Better directions are unlikely to close a 19-point gap to LoFiT's trained biases.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_direction_llama2_7b_chat --set detsteer.variant=direction --set detsteer.steer=iti; bash scripts/publish_results.sh direction
```

## 6. detloss: train the biases to quiet the detector

**What it does:** REAL's heads and pairs, plus a second loss at every training step: with the biases on, the question probe scores each training question, and the loss pushes that score toward "will not hallucinate" (softplus of the probe's logit, weight 1 next to the DPO loss). The biases learn to make the model's state at the question look like the state before a truthful answer.

**Expectation:** can move hallucination the most, but it is the riskiest. The detector counts refusals as safe, so the loss may push the model to refuse more: that counts as a win with the judge but can cost MC. The biases can also learn to fool the probe without changing the answers.

```
bash scripts/run.sh llama2_7b_chat detsteer detsteer_detloss_llama2_7b_chat --set detsteer.variant=detloss; bash scripts/publish_results.sh detloss
```
