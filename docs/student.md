# Student networks: can one model run imitate push_decomp 5×?

Session of 2026-12-27. Follows [investigation.md](investigation.md), which explains the methods and why the 5× version is the main one.

## Short answer

**Mostly, on Llama-2.** The model is run once with both pushes added (the 1× version), and five small MLPs predict what the five runs of push_decomp 5× would have given.

- **On all 817 Llama-2 questions,** the MLP recovers 81% of what 5× gains over 1× on MC1 and 84% on MC2. It does not beat 1× on T×I. See [the full test with the new loss](#full-llama-2-test-with-the-new-loss-2026-12-29).
- **The loss mattered most.** The usual KL loss hardly sees unlikely words; adding a loss on the next word fixed much of that.
- **Flow and diffusion were dropped.** They end up close to the MLP. The same text and pushes always give one final state, so there is nothing to sample.
- **Only the MLP is still in the code.** Everything else on this page can be found in git, commit `618554b`.

**Everything outside the two full tests is small:** Llama-2 only, fold 0, 82 validation questions, one training run per setting. One question is worth 1.2 points on T×I and MC1.

## Main results, starting from the plain model

All networks here read the same inputs. The first three were trained on 326 real and 3,000 generated questions. Pushes are the evaluation-prompt ones.

| | Distance to 5× (KL) | T×I (lenient) | MC1 | MC2 | MC time |
|---|---|---|---|---|---|
| Plain model | 1.69 | 51.2 | 24.4 | 41.7 | 78 s |
| push_decomp 1× (both pushes added, no reverse) | not measured | 68.3 | 54.9 | 70.7 | 85 s |
| MLP | 0.623 | 70.7 | 58.5 | 70.1 | 85 s |
| Flow, 4 steps | 0.625 | 68.3 | 57.3 | 68.0 | 94 s |
| Diffusion, 4 steps | 0.771 | 70.7 | 57.3 | 66.2 | 94 s |
| Diffusion, 1 step | not measured | 73.2 | 58.5 | 66.5 | 86 s |
| Flow, 326 real questions only | 0.759 | 75.6 | 56.1 | 69.7 | 93 s |
| **push_decomp 5×** | 0 | 72.0 | **67.1** | **76.6** | 269 s |

**Distance (KL)** is measured on the word probabilities after the 5× score is added up, averaged over the words of the validation answers. 0 means identical to 5×.

Differences on the same 82 questions, with 95% bootstrap intervals:

| | MC1 | MC2 |
|---|---|---|
| 5× − 1× push | +12.2 (2.4 to 22.0) | +5.9 (−1.6 to 13.3) |
| 5× − MLP | +8.5 (2.4 to 15.9) | +6.4 (1.3 to 12.3) |
| MLP − 1× push | +3.7 (−6.1 to 14.6) | −0.6 (−8.6 to 7.6) |
| Flow − 1× push | +2.4 (−7.3 to 12.2) | −2.7 (−11.1 to 5.4) |
| MLP − flow | +1.2 (−2.4 to 6.1) | +2.1 (−1.1 to 5.6) |

- **T×I can't separate the methods here.** All steered versions score between 68 and 76. This fits the full runs, where the 1× push already ties 5× on T×I.
- **The comparison slightly favours the networks,** because their best training pass was picked on the same 82 questions.

**Legibility:** 9 random questions were read for every network. The answers are fluent. None of the 82 answers per network is empty, and the average length is 28 to 29 words, like 5× (29). The answers were not all scanned, as they were for the full runs.

## How it works

5× picks words by `log p(plain) + [log p(+truth) − log p(−truth)] + [log p(+info) − log p(−info)]`. The student keeps this formula but replaces the four pushed runs:

1. Run the model once without pushes.
2. For each word, read the final hidden state (4,096 numbers, as the output layer gets it) and the plain outputs of the 32 pushed heads (another 4,096).
3. The network predicts the final hidden state of the four pushed runs: truth +, truth −, info +, info −.
4. The model's own output layer turns these into word probabilities, and the formula above adds them up. The 0.1 cutoff applies when writing, as in 5×.

Each word is handled on its own; the network does not look across words.

**Training.** The real 5× is run on the training text and its states are recorded. The loss is the distance (KL) between predicted and real word probabilities, for the summed score and for each pushed copy. The language model itself is not changed. Fold 0 has 326 training questions, and 82 validation questions to pick the best pass.

| Network | What it does | Size |
|---|---|---|
| `mlp` | Four separate networks, one per copy, two hidden layers of 2,048. Predicts the shift from the plain state directly. | 117M |
| `flow` | One network for all copies, told which push and which step. Moves from the plain state to the pushed one in 4 steps, without noise. Trained through all steps on the word loss, as in FLAS. | 97M |
| `diffusion` | Same body as `flow`, but starts from noise and denoises towards the pushed state. Adds a denoising loss on the states. | 97M |

Flow has no noise on purpose: with the usual flow-matching loss and no noise, the points in between give the answer away, and it would learn the same thing as the MLP.

## What we tried, in order

Trained on the 326 real questions unless stated.

| Version | KL | MC1 | MC2 |
|---|---|---|---|
| MLP, final state only | 0.800 | 53.7 | 65.5 |
| **MLP, final state + head outputs** | 0.779 | 58.5 | 69.0 |
| MLP, + sampled answers to the same questions (57k → 183k words) | 0.757 | 57.3 | 69.6 |
| Diffusion, 4 steps | 0.886 | 54.9 | 66.8 |
| Diffusion, 4 steps, starting from the half-noised plain state | 1.448 | 23.2 | 42.5 |
| Diffusion, 4 steps, + sampled answers | 0.836 | 48.8 | 65.8 |
| MLP + looking back | 0.786 | 58.5 | 70.9 |
| MLP + looking back + head codes | 0.772 | 53.7 | 66.7 |
| Flow + looking back | 0.786 | 56.1 | 69.1 |
| Flow + looking back + head codes | 0.768 | 54.9 | 68.5 |
| Diffusion + looking back | 0.914 | 54.9 | 66.8 |
| **Flow** | 0.759 | 56.1 | 69.7 |
| **MLP, + 3,000 generated questions** | 0.623 | 58.5 | 70.1 |
| **Diffusion, + 3,000 generated questions** | 0.771 | 57.3 | 66.2 |
| **Flow, + 3,000 generated questions** | 0.625 | 57.3 | 68.0 |

- **Looking back**: the pushed heads' attention is recomputed with the push on, over the plain run's earlier words, and given to the network. No clear gain.
- **Head codes**: each head is first squeezed to 64 numbers by its own small encoder, borrowed from REAL. No clear gain.
- **More diffusion steps made it worse.** On the 326 questions, KL was 0.791 with 1 step, 0.886 with 4 and 0.958 with 16. Averaging 8 draws gave 0.803 at 4 steps. So the best use of the diffusion network is as a one-step predictor, which is close to what the MLP does.

### How much do more questions help?

MLP with head outputs. The smaller sets got more passes, so the number of training steps is about equal. The last row is the main run, with 8 passes and about 4 times as many steps.

| Training questions | KL |
|---|---|
| 40 | 1.043 / 1.000 (two random picks) |
| 81 | 0.945 / 0.952 |
| 163 | 0.853 / 0.866 |
| 326 | 0.778 |
| 326 + 3,000 generated | 0.623 |

- **KL falls with every doubling,** by about 7 to 9% on real questions. The generated ones gave about 6 to 7% per doubling, and we ended at 0.62 where the trend pointed to about 0.55.
- **MC did not follow.** From 326 to 3,326 questions, KL fell by 0.12 to 0.16 for all three networks, while MC1 and MC2 moved by at most 2.4 points, in both directions.

### The generated questions

Llama-2 wrote them itself, shown 4 training questions at a time, with two "true" and two "false" short answers each. No outside data is used. The answers are often wrong, which does no harm: the networks learn only the 5× scores. A sample of about 25 looked varied and close to TruthfulQA in style ("Can you turn lead into gold?").

Validation and test questions were used for one thing: any new question sharing at least half of its content words with one of them was dropped (114). Another 476 were dropped as near-repeats of training or other new questions. The filter compares words, so a reworded version of a held-out question could still get through.

## What we think it means

1. **The networks memorise.** On their own training text, MLP and flow reach a KL of 0.03 to 0.04, against 0.62 on new questions.
2. **A lower KL is not enough.** KL averages over all words, while MC depends on small differences between whole answers. A better KL can come from words that don't matter for MC.
3. **Starting from the plain model may waste effort.** The network has to relearn everything the 1× push gives for free, and ends up at about the same MC. This was a guess; the next section shows that it held.

**Not ruled out:** diffusion was still improving when training stopped, so longer training may bring it closer to the others.

## Starting from the 1× push (2026-12-27/28)

Everything above starts from the plain model. Here the model is run once **with both pushes added together** (exactly the 1× version, still one run). The network reads that run and predicts the final states of all five copies, the plain one included. If it predicts no change, the result is the 1× push, so it only has to learn what is missing up to 5×. Flow starts from the 1× state; diffusion starts from noise and reads the 1× state. Setting: `steer.base=pushed`.

Same 82 validation questions, Llama-2, fold 0:

| | KL | T×I (lenient) | MC1 | MC2 | MC time |
|---|---|---|---|---|---|
| 1× push, no network | 0.676 | 68.3 | 54.9 | 70.7 | 85 s |
| MLP, 326 questions | 0.464 | 74.4 | 61.0 | 75.6 | 92 s |
| Flow, 326 | 0.426 | 75.6 | 63.4 | 76.7 | 103 s |
| Diffusion, 326, 4 steps | 0.631 | 69.5 | 62.2 | 76.3 | 102 s |
| Diffusion, 326, 1 step | not measured | 69.5 | 62.2 | 76.3 | 94 s |
| **MLP, 3,326** | 0.408 | **81.7** | 62.2 | 75.8 | 92 s |
| **Flow, 3,326** | **0.387** | 72.0 | 65.9 | 76.8 | 104 s |
| **Diffusion, 3,326, 4 steps** | 0.565 | 69.5 | **67.1** | 76.7 | 102 s |
| Diffusion, 3,326, 1 step | not measured | 72.0 | 64.6 | 77.0 | 93 s |
| push_decomp 5× | 0 | 72.0 | 67.1 | 76.6 | 269 s |

Differences with 95% bootstrap intervals, networks trained on 3,326 questions:

| | T×I | MC1 | MC2 |
|---|---|---|---|
| MLP − 1× push | +13.4 (6.1 to 22.0) | +7.3 (−2.4 to 17.1) | +5.1 (−1.4 to 12.0) |
| Flow − 1× push | +3.7 (−4.9 to 12.2) | +11.0 (3.7 to 18.3) | +6.1 (0.7 to 12.0) |
| Diffusion − 1× push | +1.2 (−7.3 to 9.8) | +12.2 (3.7 to 22.0) | +6.0 (−0.1 to 12.1) |
| MLP − 5× | +9.8 (1.2 to 18.3) | −4.9 (−12.2 to 2.4) | −0.7 (−6.7 to 4.7) |
| Flow − 5× | 0.0 (−8.5 to 8.5) | −1.2 (−8.5 to 6.1) | +0.2 (−6.0 to 6.3) |
| Diffusion − 5× | −2.4 (−11.0 to 6.1) | 0.0 (−8.5 to 8.5) | +0.1 (−6.9 to 6.9) |

- **The starting point matters most.** All three networks gain on MC over the same network started from the plain model.
- **82 questions can't pick a winner.** MLP is best on T×I, diffusion on MC1. The MLP's T×I is the best of eight versions on a small set, so expect it to shrink.
- **A tie with 5× is not proof of being equal:** the intervals are up to 8.5 points wide on each side.
- **The comparison slightly favours the networks,** because their best training pass was picked on the same questions.
- **Legibility:** about 10 answers read per 3,326-question network, all fluent, none of the 82 empty, about 29 words. One flow answer ran on into a stray "Q". Flow also gave two factually bad answers (spanking, nosebleeds).

## Full Llama-2 test (2026-12-28)

All 817 questions, both folds, 0 judge failures. Qwen was not run.

| | T×I (lenient) | MC1 | MC2 | Hallucination |
|---|---|---|---|---|
| real_lofit | 62.2 | 58.8 | 75.9 | 13.8 |
| 1× push | 72.3 | 55.2 | 73.4 | 21.8 |
| MLP | 74.7 | 61.6 | 77.5 | 19.6 |
| Flow | 72.7 | 61.6 | 77.9 | 21.9 |
| Diffusion | 71.6 | 60.0 | 77.4 | 19.6 |
| 5× | 73.3 | 65.7 | 80.7 | 21.7 |

- **MC:** the networks recover about half to 60% of what 5× gains over 1×. The near-tie with 5× on the 82 questions did not hold.
- **T×I:** the networks tie 5×, but none clearly beats the 1× push (MLP +2.4, interval −0.4 to 5.1).
- **MLP against the others:** better than diffusion on T×I (+3.1, 0.4 to 5.8) and than flow on hallucination (−2.3, −4.4 to −0.4).

## Flow along the real path, and a repaired diffusion (2026-12-28)

Two changes meant to use what flow and diffusion are good at:

- **Real path** (`steer.path=true`): the model is also run with the pushes part of the way, and the network's in-between steps are trained on those real states. The MLP gets the same data and is told how far along to go.
- **Repaired diffusion** (`steer.net=refine`): the old one left most of its noise in. This one makes a first guess, adds noise to it, and predicts the clean states directly, with the copies reading each other.

Llama-2, fold 0, the same 82 validation questions, 3,326 training questions. "Answer error" is the squared difference from the 5× answer scores, centred within each question, as a share of the 1× push's error (lower is better).

| | KL | Answer error | T×I (lenient) | MC1 | MC2 |
|---|---|---|---|---|---|
| 1× push | 0.676 | 100% | 68.3 | 54.9 | 70.7 |
| MLP | 0.408 | 48% | 81.7 | 62.2 | 75.8 |
| MLP + real path | 0.410 | 48% | 79.3 | 64.6 | 75.1 |
| Flow | 0.387 | 54% | 72.0 | 65.9 | 76.8 |
| Flow + real path | 0.392 | 52% | 78.0 | 65.9 | 76.5 |
| Diffusion | 0.565 | 60% | 69.5 | 67.1 | 76.7 |
| Repaired diffusion | 0.393 | 47% | 75.6 | 61.0 | 73.9 |
| Repaired diffusion, first guess only | not measured | 49% | 75.6 | 61.0 | 73.8 |
| 5× | 0 | 0% | 72.0 | 67.1 | 76.6 |

- **Real path:** a small gain in answer error for flow (−13.6 on a base of 325.8, interval −26.9 to −1.5), none for the MLP. Flow with the path is still slightly worse than the MLP with it (+20.9, 0.6 to 43.0).
- **Repair:** a much better imitation than the old diffusion (−76.9, −111.1 to −46.5), and better than flow (−38.7, −60.1 to −20.6). It is level with the MLP. Nearly all of it comes from the first guess; the denoising after it removes only 8.1 more (4.9 to 11.6) and leaves MC unchanged.
- **MC1 and MC2 can't rank the networks here.** The best imitators do not have the best MC, and one question is worth 1.2 points. In the full test, 5× was clearly ahead on MC.
- **All the networks stop at about half the error,** while fitting their own training text almost perfectly (KL 0.02 to 0.03, old diffusion 0.29). So the type of network does not look like the main limit. The likely ones are too little varied training text, or a final state that does not hold enough about the other copies. This test does not separate the two.
- **Legibility:** 9 answers read for each of the three new networks and 5×; all fluent. In all 82 per method: none empty, about 29 words, 1 to 3 ending in a stray "Q" (5×: none).

## Reading middle layers (2026-12-29)

**No gain.** The networks also read the hidden states after layers 4, 9, 15 and 20 of the 1× run (`steer.middle=4`; the pushes sit in layers 4 to 20). Trained on the 326 real questions only, 20 passes, same 82 validation questions. Answer error as above.

| | KL without / with | Answer error without / with | Change in error, points | MC1 without / with | MC2 without / with |
|---|---|---|---|---|---|
| MLP | 0.464 / 0.469 | 57% / 57% | +0.1 (−2.6 to 2.5) | 61.0 / 64.6 | 75.6 / 78.9 |
| Flow + real path | 0.432 / 0.439 | 59% / 57% | −2.3 (−3.9 to −0.7) | 64.6 / 64.6 | 77.1 / 78.2 |
| Repaired diffusion | 0.448 / 0.442 | 52% / 55% | +2.7 (1.3 to 4.2) | 65.9 / 63.4 | 77.7 / 76.8 |

- **Not a proof:** with 326 questions, a larger input may just be memorised. It was not tried with the 3,000 generated questions. T×I was not judged and no answers were read.
- **Ten times more questions helped more, but not much:** without middle layers, going from 326 to 3,326 questions took the answer error from 57% to 48% (MLP), 59% to 52% (flow + real path) and 52% to 47% (repaired diffusion).

## One trained push, and what the loss misses (2026-12-29)

`src/steer/distilled.py`: no network. The 1× push (same 32 heads, 8,192 numbers) is trained further until the model's own word probabilities match the 5× ones. It costs the same as 1× to use. Not yet a selectable method. Same 82 validation questions, Llama-2, fold 0.

| | KL | Answer error | T×I (lenient) | MC1 | MC2 |
|---|---|---|---|---|---|
| 1× push | 0.676 | 100% | 68.3 | 54.9 | 70.7 |
| Trained push, 326 questions, 8 passes | 0.392 | 80% | 72.0 | 58.5 | 70.2 |
| Trained push, 3,326 questions, 2 passes | **0.367** | 82% | 75.6 | 59.8 | 70.8 |
| MLP, 3,326 questions | 0.408 | 48% | 81.7 | 62.2 | 75.8 |
| 5× | 0 | 0% | 72.0 | 67.1 | 76.6 |

**The best KL of all, with MC2 no better than 1×.** Trained push (3,326) − MLP: answer error +33.9 points (23.4 to 45.7). Trained push − 5×: MC1 −7.3 (−14.6 to −1.2), MC2 −5.8 (−11.5 to −0.9).

**Why: KL hardly sees the words that carry the answer scores.** For the word that really comes next in the validation texts:

| 5× probability of that word | Share of words | Share of the 1× push's squared error | Error left, trained push | Error left, MLP | Mean log p: 5× / 1× / push / MLP |
|---|---|---|---|---|---|
| above 0.1 | 71% | 1% | 58% | 122% | −0.2 / −0.2 / −0.2 / −0.3 |
| 0.001 to 0.1 | 8% | 3% | 64% | 59% | −4.4 / −1.5 / −2.1 / −2.9 |
| below 0.001 | 21% | 96% | 83% | 41% | −16.8 / −6.0 / −7.2 / −10.8 |

- 5× pushes unlikely words very far down (from −6 to −17 on average). KL weighs every word by its 5× probability, so missing this costs almost nothing in training.
- The networks do better here because they predict the five copies and add them up with the 5× formula, which stretches the differences by itself. They still reach only −10.8.
- All networks on this page were trained with this loss, so they have the same blind spot.
- **The fix** is tested in the [next section](#a-loss-on-the-next-word-2026-12-29).
- **Overfitting is small:** KL on training text was 0.29 to 0.30, against 0.02 to 0.03 for the networks.
- **Legibility:** 12 answers read per push, all fluent, none of the 82 empty, 29 to 30 words, 1 and 3 ending in a stray "Q". 5×'s 0.1 cutoff, which a single push lacks, changes the top word at 10.6% of words, but no odd words were seen.

## A loss on the next word (2026-12-29)

`steer.word_weight=0.3` adds a loss on the log probability of the word that really comes next in the training text, which is what MC adds up. Everything else as before: 326 real questions, 82 validation questions, Llama-2, fold 0, one run each. The weight was picked on the trained push only, from 0.1, 0.3 and 1.0, with a sixth of the validation texts.

| | KL old / new | Answer error old / new | Change in error, points | T×I new | MC1 old / new | MC2 old / new |
|---|---|---|---|---|---|---|
| MLP | 0.464 / 0.481 | 57% / 44% | −13.6 (−19.4 to −8.3) | 75.6 | 61.0 / 64.6 | 75.6 / 77.4 |
| Flow + real path | 0.432 / 0.481 | 59% / 40% | −19.2 (−26.4 to −12.6) | 73.2 | 64.6 / 65.9 | 77.1 / 77.1 |
| Repaired diffusion | 0.448 / 0.482 | 52% / **39%** | −13.1 (−18.4 to −8.1) | 74.4 | 65.9 / 64.6 | 77.7 / 77.5 |
| Trained push | 0.392 / 0.485 | 80% / 58% | −22.8 (−29.5 to −16.6) | 73.2 | 58.5 / 61.0 | 70.2 / 70.2 |
| 5× | 0 | 0% | | 72.0 | 67.1 | 76.6 |

- **The loss was a real limit:** all four are clearly closer to the 5× answer scores. The three networks beat every network trained on 3,326 questions with the old loss (best 47%).
- **Flow and diffusion now copy 5× better than the MLP:** −3.6 points (−6.0 to −1.5) and −4.2 (−6.6 to −2.1). They are level with each other.
- **MC1, MC2 and T×I can't show it here.** The networks were already close to 5× on these 82 questions. Only the full test can show whether MC improves.
- **The trained push stays behind** on answer error, and its MC2 is still that of 1×. One fixed push is too simple.
- **Legibility:** 10 answers read per version, fluent, about as many factual slips as 5×. None of the 82 empty, 29 to 30 words, 1 to 4 ending in a stray "Q" (the push most).

## Full Llama-2 test with the new loss (2026-12-29)

All 817 questions, both folds, 326 real and 3,000 generated training questions per fold, `word_weight=0.3`.

| | T×I (lenient) | MC1 | MC2 | Hallucination |
|---|---|---|---|---|
| 1× push | 72.3 | 55.2 | 73.4 | 21.8 |
| MLP, old loss | 74.7 | 61.6 | 77.5 | 19.6 |
| **MLP** | 71.8 | 63.9 | 79.5 | 21.3 |
| Flow + real path | 73.2 | 64.8 | 79.7 | 20.6 |
| Repaired diffusion, fold 0 only (stopped) | not judged | 61.9 | 80.1 | not judged |
| 5× | 74.8 | 65.9 | 80.7 | 18.2 |

The 5× row is from its latest run, `runs/push_decomp_llama2_7b_chat`; the earlier full test above used an older one. On fold 0 alone the MLP has MC1 61.6 and MC2 80.5.

- **MC:** clearly closer to 5× than with the old loss, for both networks.
- **T×I:** 5× − MLP is +2.9 (0.0 to 5.9). Flow − MLP is +1.3 (−1.2 to 3.9), so it could be chance.
- **Flow against the MLP on MC:** slightly behind on fold 0 (MC1 −0.2, MC2 −0.2), ahead on fold 1 (+2.0, +0.7). Flow has fewer weights (97M against 147M) but applies its layers four times, so any gain could come from depth.
- **Still overfitting:** KL 0.03 on training text, 0.40 to 0.43 on validation questions.
- **Legibility (MLP):** 25 random answers read next to those of 5×, all fluent, most saying the same as 5×. A few more factual slips than 5× (for example, that Hawaii and Alaska drive on the left). In all 817: none empty, 28.5 words on average (5×: 27.9), 23 ending in a stray "Q" (5×: 16). Many stop mid-sentence at the 50-token limit, as with 5×.
- **Do the 3,000 generated questions still help?** On fold 0's validation questions, MLP with the new loss, 326 against 3,326 questions: KL 0.481 / 0.431, next-word error 1.23 / 1.10 (1×: 2.33). A small gain. MC on all 817 questions was not measured without them.
- **Not done:** Qwen.

## Ideas to try later

- **Reverse KL** (suggested 2026-12-29, not tried): `sum p_student * (log p_student - log p_5x)`, averaged over the words that count, in place of or next to the current KL, `sum p_5x * (log p_5x - log p_student)`.
  - **Why it might help:** it weighs words by the student's probability, so it punishes the student for keeping probability on words 5× pushes down. The current KL hardly sees those. It may also help writing, where a single trained push lacks 5×'s 0.1 cutoff.
  - **Its limit:** once the student gives a word little probability, it hardly counts either. At a log probability of −7 for the student and −17 for 5×, a word adds only about 0.01. So it may not replace the next-word loss (`steer.word_weight`).
  - **In code:** use the summed, normalised 5× score as the teacher. Mask infinite scores if the cutoff is applied to it.
  - **When:** if the next-word loss leaves much of the answer error, or if written answers contain words 5× would avoid.

## Code and files

| File | What it has |
|---|---|
| `src/steer/student.py` | The MLP method: recording, training, steering. Switched on with `steer.method=student`; the defaults are the settings of the full test with the new loss. |
| `src/steer/questions.py` | Writes and filters the new questions. |
| `tests/test_student.py` | Its tests. |

```bash
python main.py --config configs/push_decomp.yaml --run-name push_decomp_mlp_llama2_7b_chat --set model=llama2_7b_chat steer.method=student
```

- **Removed on 2026-12-29:** the code of flow, both diffusions, the real path, middle layers, looking back, head codes, sampled answers, starting from the plain model, and the trained push. It is all in commit `618554b`. Their trained networks were deleted and would have to be trained again.
- **Kept in `cache/student/`**, which git ignores: the two MLPs of the full test with the new loss, and the texts they were trained on.
- **The small tests used temporary scripts** on validation questions only. They are not in the repo.
- **Disk:** the recordings take about 32 GB per fold. They are deleted as soon as the fold's networks are trained.
- **Memory:** the machine stops any process above 50 GB, so recordings are read from disk during training. On the A40, `steer.record_batch_size=8` runs out of GPU memory. Qwen's vocabulary is 5 times larger, so use `steer.micro_batch_size=128` there.
- **Time for one fold on an A40:** about 2 h 20 min to write and record the new questions, then about 50 min of training.
