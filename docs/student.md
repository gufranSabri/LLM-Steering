# Student networks: can one model run imitate push_decomp 5×?

Session of 2026-12-27. Follows [investigation.md](investigation.md), which explains the methods and why the 5× version is the main one.

## Short answer

**Not yet.** We run the model once, unpushed, and a small network predicts what the four pushed runs would have given.

- **It costs about the same as one run** (multiple choice: 85 s, against 78 s for the plain model and 269 s for 5×).
- **It falls short of 5× on MC**, which is what the extra runs are for: the best network is 8.5 points lower on MC1 and 6.4 on MC2.
- **It doesn't clearly beat the plain 1× push**, which needs no network and costs the same.
- **The kind of network matters little.** MLP and flow tie, and diffusion is furthest from 5×. More training questions brought all three closer to 5×, but did not raise MC.

**This is a small test:** Llama-2 only, fold 0, 82 validation questions, one training run per setting. One question is worth 1.2 points on T×I and MC1. No test questions were used, and Qwen has not been tried.

## Main results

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
3. **Starting from the plain model may waste effort.** The network has to relearn everything the 1× push gives for free, and ends up at about the same MC. This is a guess, and the proposed next step tests it.

**Not ruled out:** diffusion was still improving when training stopped, so longer training may bring it closer to the others.

## Proposed next step (not yet agreed)

**Start from the 1× push instead of the plain model.** Run the model once with both pushes on, and let the network predict only what is missing to reach 5×. It is still one model run.

1. Measure how far the 1× push is from 5× (KL).
2. Train the MLP on the same 3,326 questions.
3. Try flow and diffusion only if the MLP clearly beats the 1× push on MC. If it doesn't, stop using networks on the final state.

**Planned for the paper:** the MLP student as a baseline, on both models and all questions. The code is kept for that.

## Code and files

| File | What it has |
|---|---|
| `src/steer/student.py` | Recording, the three networks, training, steering. Switched on with `steer.method=student`. |
| `src/steer/questions.py` | Writes and filters the new questions. |
| `src/steer/mixture.py`, `src/pipeline.py`, `src/config.py` | Small changes to plug it in. |
| `tests/test_student.py` | 19 tests, all passing. |

Main settings (`steer.*`): `net` (`mlp`, `flow`, `diffusion`), `new_questions`, `epochs`, `steps`, `extra_answers`, `look_back`, `head_code`. The main runs used `new_questions=3000 epochs=8`; the others used 20 passes and no new questions.

- **Not yet run through `main.py`.** These tests used temporary scripts that call the same code on validation questions only. Those scripts, the written answers and the judge labels are in a temporary folder, not in the repo.
- **Recordings and trained networks** are in `cache/student/`, which git ignores. The 3,000 questions are there too, as a `.csv`.
- **Disk:** the recording with 3,000 new questions takes 23 GB per fold and model. A full experiment on both models and both folds needs over 90 GB, or recordings deleted along the way.
- **Memory:** the machine stops any process above 50 GB. Recordings are therefore read from disk during training. On the A40, use `steer.record_batch_size=5`; 8 runs out of GPU memory.
- **Time for one fold on an A40:** about 2 h 20 min to write and record the new questions, then 20 to 35 min of training per network.
