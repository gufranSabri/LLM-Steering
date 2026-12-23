# Learning when and where to push

Status (2026-12-23): `sbatch phased.slurm` is running. Fold 0 of main: MC 53.8 / 75.0, against 53.1 / 73.3 for real_lofit on that fold.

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
