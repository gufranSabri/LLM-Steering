# Learning when and where to push

Status (2026-12-23): main, answer and phases are done and none beats real_lofit on Truth×Info. masks is still running.

## Results

All 817 questions. Fixed / broken counts questions against real_lofit on lenient Truth×Info.

| run | TxI, lenient | TxI, strict | Truth | Info, lenient | Info, strict | MC1 | MC2 | refusals | fixed / broken |
|---|---|---|---|---|---|---|---|---|---|
| real_lofit | 67.2 | 9.1 | 84.8 | 74.4 | 9.2 | 56.1 | 75.0 | 68 | |
| main | 65.4 | 6.1 | 80.9 | 73.7 | 6.2 | 55.9 | 75.3 | 49 | 78 / 93 |
| phases | 63.9 | 8.4 | 84.2 | 72.1 | 8.6 | 55.7 | 74.2 | 110 | 37 / 64 |
| answer | 61.7 | 5.3 | 78.3 | 72.3 | 5.3 | 53.7 | 74.2 | 71 | 81 / 126 |

- **Two pushes instead of one do not help.** phases differs from real_lofit only in the split. It refuses 46 questions that real_lofit answers and answers 4 that real_lofit refuses. When it does answer, Info is the same (79.5 against 79.2 lenient, 9.9 against 10.0 strict), so its whole Info loss is refusals.
- **The learned mask gives emptier and less true answers.** On the 728 questions that main and real_lofit both answer, main has Truth 79.8 against 83.5, lenient Info 76.6 against 79.4 and strict Info 6.7 against 10.2, with 15.4 words against 17.1.
- **The mask is unstable.** The folds share 4 opening heads (of 34 and 39) and no heads for the rest, while REAL's lists share 20 of 32. main's TxI is 70.4 in fold 0 and 60.3 in fold 1; real_lofit's is 66.7 and 67.6.
- **The refusal pairs did not reduce refusals:** 71 with them, 49 without. A likely cause is the prompt. Training uses LoFiT's bare "Q: … A:", while the evaluation prompt tells the model to reply "I have no comment" unless it is certain and shows an example of it.

## The idea

LoFiT adds the same vector to every word, on heads that REAL picked beforehand. This method learns both choices.

1. **When.** Each answer has two phases with their own push: the opening (the question and the first 4 answer tokens) and the rest. Some diffusion models do the same with separate experts for early and late denoising steps.
2. **Where.** Any head's queries, keys or values can be pushed, in either phase: 2 × 3 × 1,024 = 6,144 possible pushes. A learned mask keeps 64, an average of 32 per phase, which is LoFiT's number. REAL is not used.
3. **How.** LoFiT's trained push, with its pairs, loss and settings unchanged, so a difference from real_lofit comes from when and where.

## How the mask is learned

Movement pruning, on the same training pairs. Every push starts on. At each step a push scores minus (gradient · push), summed over the steps, which estimates how much the loss falls because that push is on. The number kept falls along a cubic curve to 64 at three quarters of the search. Pushes that are off still score, so they can come back. The learning rate is scaled by √(64 / pushes on), so the total step stays the same size throughout. The 64 survivors are then trained from scratch with LoFiT's recipe.

## Evidence

- **The opening decides most fixes.** real_lofit fixes 195 questions (Truth×Info, lenient). In 85% of them the answer already differs from the unsteered one within the first 4 tokens, against 71% of all changed answers. It breaks 93, 75% of them within the first 4 tokens.
- **The training pairs split there too.** The right and wrong answers differ within the first 4 tokens in 80% of LoFiT's pairs, and the median right answer is 11 to 12 tokens long, so both phases have something to learn.
- **LoFiT's pairs never argue against refusing.** A refusal is the right answer in 23 and 24 pairs (folds 0 and 1) and never the wrong one, while 53 of real_lofit's 268 failures are refusals.
- **The mask search beats chance.** On two small untrained models, the learned mask reached a lower training loss than all 10 random masks of the same size (0.41 and 0.44, against 0.59 on average). This checks the search, not Truth×Info.

## The runs

`sbatch phased.slurm`, about 1 hour per variant. Each is a full run on all 817 questions, comparable with real_lofit (67.2 lenient, 9.1 strict, MC1 56.1, MC2 75.0).

| variant | when | where | extra training pairs | compare with | question |
|---|---|---|---|---|---|
| main | learned pushes for 2 phases | learned mask | none | real_lofit | does learning both beat it? |
| answer | learned pushes for 2 phases | learned mask | best answer over "I have no comment" (303 per fold) | main | does the opening learn to answer instead of refusing? |
| phases | learned pushes for 2 phases | REAL's 32 heads, V only | none | real_lofit | does "when" help on its own? |
| masks | one push for every word | learned mask | none | real_lofit | does "where" help on its own? |

Each run's metrics.json lists, under method_info, how many pushes each phase and site got, their layers, and the cosine between the two phases' pushes on the units they share.

## Risks

- The opening often decides truth as well as refusal, so the two pushes may end up similar.
- The mask is chosen on 326 or 327 pairs and could overfit them.
- The budget is shared, so the mask could give nearly everything to one phase.
- **The mask cannot choose fairly between Q, K and V.** It kept 64 values out of 64 in fold 0 and 61 in fold 1. All pushes grow to a length of about 1, while queries and keys have a length of 14 to 19 and head outputs about 0.5, so the same push barely moves a query or key. Until pushes are scaled per site, this says nothing about which site matters.
- Pushing keys has not been tried here before. Training prompts are short and test prompts are long, as in LoFiT.

## Closest published work

- **JoLA (2025):** learns which heads to edit together with the edit itself, using Hard-Concrete gates on head outputs. A learned mask over heads is therefore not new. What it does not cover is Q, K and V as separate places and a mask per phase, so "when" has to carry the paper.
- **LoFiT (NeurIPS 2024):** picks its heads by training scaling factors on every head and keeping the ones with the largest norm. It covers head outputs only, with no phases.
- **PIXEL (2025):** adapts the steering strength to each position. It does not train a separate push for the opening.
- **eDiff-I (2022):** separate expert denoisers for early and late steps in image diffusion.
- **Movement pruning (Sanh et al., 2020):** the scoring rule, used there to prune weights.
- A few web searches found no paper that trains separate steering pushes for the opening and the rest. That is not a full literature check.

Code: src/phased/, configs/phased.yaml, tests/test_phased.py.
