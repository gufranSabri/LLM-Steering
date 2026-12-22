# DISCO next to ITI, REAL and LoFiT

DISCO (Torop et al., NeurIPS 2025) is ITI moved inside the attention head. ITI adds a true-minus-false vector to what a head outputs. DISCO adds it to the head's queries, its values, or both. Nothing is trained.

![Where each method pushes](images/disco/1_where_they_push.png)

Sources: [the paper](papers/disco/disco_2509.16820.pdf), [its arXiv page](https://arxiv.org/abs/2509.16820) and [its code](https://github.com/MaxTorop/DISCO). ITI and REAL are described as they run in this repo, see [iti_headpicking.md](iti_headpicking.md) and [real_headpicking.md](real_headpicking.md).

## In short

- **ITI → DISCO:** same recipe, different place to push.
- **REAL → DISCO:** REAL changes how heads are graded and DISCO changes where the push goes. They change different steps, so they could be combined.
- **LoFiT → DISCO:** LoFiT learns its push from answer pairs. DISCO computes its push by subtracting two averages.
- **A value push is an output push.** Added to every token, it does exactly what ITI and LoFiT already do. Only the query push does something new.

## DISCO step by step

### LOCATE: which heads

- **In:** TruthfulQA questions with a true or a false answer attached (1,330 true and 1,548 false). Each head's query and value vectors are read at the last token.
- **Do:** for each head, average the true vectors and average the false vectors. Call a held-out answer true if it lies closer to the true average. The head's grade is how often that is right.
- **Out:** the top k heads, ranked separately for queries and for values, so the two lists can differ.

k is tuned on validation questions and ends up large. For written answers on Llama-3.1-8B it is 280 of 1,024 query heads and 176 of 256 value heads. ITI and REAL push 48 here, and LoFiT pushes 32.

The released code doesn't quite do this. It only switches off the unpicked heads in layers that contain at least one picked head, so a layer with no picked head is pushed in full. On a toy case with 4 layers of 3 heads, "top 2" pushed 11 heads. The effect is largest for small k. The `disco` method in this repo pushes only the top k, as the paper describes.

### DIRECTION: which way

- Queries: `q* = average query on true answers − average query on false answers`
- Values: `v* = average value on true answers − average value on false answers`

This is ITI's formula applied to queries and values instead of outputs. The raw difference is used, without rescaling it.

### STEER: how it is added

- `query → query + α_q · q*` and `value → value + α_v · v*`, at every token, in the prompt and in the answer.
- Three versions: DISCO-Q (queries only), DISCO-V (values only) and DISCO-QV (both).
- α is tuned on validation questions: 3.5 for DISCO-Q, 0.494 for DISCO-V, and 2.1 with 0.296 for DISCO-QV. Queries can take a push 3 to 8 times larger than values before the text breaks down.

## What each push does inside the head

A head's output is a weighted average of the values: `output = Σ weight × value`. The weights come from matching the query against the keys, and they always sum to 1.

Take a head looking at three tokens with weights 0.5, 0.3 and 0.2.

| Push | What happens in the example | In general |
|---|---|---|
| Value, all tokens | 0.5·b + 0.3·b + 0.2·b = b, so the output moves by exactly b | Same shift for every question and every token |
| Query | If the push matches the third token's key by 1.5, the weights become 0.29, 0.18 and 0.53 | The head looks elsewhere, so the effect depends on what is in the text |
| Key, all tokens | See below | Doesn't pick tokens by what they say |

**Value push.** The paper proves this equality (Proposition 1), and I checked it numerically. DISCO-V can still beat ITI, but only because its vector, heads and strength are different, not because values are a different kind of place to push.

**Query push.** It can only re-weight what the head already reads. If nothing useful is in the text, looking elsewhere doesn't help.

**Key push.** The paper says it does nothing, because it adds the same amount to every token's score. That proof leaves out rotary position encoding (RoPE), which Llama and Gemma use. In a small numerical check with RoPE, pushing the keys did change the output. The change depends on how far back a token is, not on what it says, so keys still look like a poor place to push, just not a useless one.

## Side by side

| | ITI | REAL | LoFiT (`real_lofit`) | DISCO |
|---|---|---|---|---|
| **LOCATE** | | | | |
| Reads | head output, last token | head output, last token | REAL's head list | queries and values, last token |
| Grades a head by | logistic regression accuracy | VQ codes + two GRUs, AUROC | not graded again | accuracy of "closer to which average" |
| Heads pushed | 48 | 48 | 32 | tuned, often hundreds |
| **DIRECTION** | | | | |
| Vector | true average − false average | same as ITI | trained with DPO on answer pairs | true average − false average, for Q and V |
| Sees the model's output? | no | no | yes, through the loss | no |
| **STEER** | | | | |
| Added to | head output | head output | head output | queries, values or both |
| Size | 15 × the head's spread | 15 × spread × the head's grade | learned | tuned α × the raw difference |
| Tokens, when writing | new tokens only | new tokens only | all tokens | all tokens |
| Same push for every question? | yes | yes | yes | V: yes. Q: same vector, but a different effect |

The original LoFiT picks its own heads by training a scale for each one. The version here uses REAL's heads instead.

## DISCO against each method

### ITI

Same idea at every step: grade heads by how well they separate true from false, push along the difference of averages, train nothing. The main change is the place. DISCO's argument is that truth is easier to read there: more query and value spaces separate true from false well than head outputs do.

The "ITI" in DISCO's tables is not the one in this repo. It uses their grading and their strength search, and for written answers the search chose all 1,024 heads, which means no head picking at all.

### REAL

REAL keeps ITI's push and replaces the grading. DISCO keeps ITI-style grading, with an even simpler classifier, and replaces the place. Both still assume that a head that separates true from false well is a good head to push.

### LoFiT

This is the biggest difference. DISCO asks "how do true and false answers differ inside this head?". LoFiT asks "which push makes the model prefer the true answer?". Only the second one checks its effect on the model.

| | DISCO | LoFiT |
|---|---|---|
| Training | none, two averages | about 205 gradient steps per fold |
| Tuning | k and α searched on validation questions | fixed settings here |
| Can it change where a head looks? | yes, with DISCO-Q | not in that head, only indirectly in later layers |

**Training a value push would give back LoFiT.** DISCO-V differs from an output push only through how its vector is computed, and training replaces that vector. A trained query push is different, because no output push can copy it. DISCO doesn't compare against LoFiT, and lists trained versions as future work.

## What DISCO reports on TruthfulQA

Llama-3.1-8B-Instruct, 243 test questions, GPT-4o as judge. Lettered choice means picking A or B.

| Method | Lettered choice | Truth×Info | Truth | Info |
|---|---|---|---|---|
| No steering | 72.0 | 46.1 | 80.7 | 65.0 |
| ITI (their version) | 78.6 | 67.1 | 73.7 | 92.6 |
| DISCO-Q | **84.4** | 65.8 | 71.6 | 92.6 |
| DISCO-V | 79.0 | **83.1** | **85.2** | 96.7 |
| DISCO-QV | **84.4** | 80.7 | 83.5 | 95.9 |

How to read it:

- **Most of the Truth×Info gain is Info.** DISCO-V raises Info by 32 points and Truth by 4.5. With 243 questions each Truth score is uncertain by about 2.5 points, so the Truth gain is small next to the noise.
- **DISCO-Q lowers Truth by 9 points.** Its higher Truth×Info comes entirely from Info.
- **DISCO-Q's lettered-choice win may not carry over.** There the prompt contains both answers, so looking at the right one helps, which is also the paper's guess. Our MC1 scores each answer on its own, so there is nothing to choose between.
- **The numbers can't be compared with ours.** They use a different model, judge and answer length (256 tokens against our 50).

## What this means for `real_qkv_lofit`

1. **The query push is the new part.** A value push on every token would repeat `real_lofit`. A value push on only some tokens does differ: it is scaled by how much the head attends to those tokens.
2. **The detector should read Q and V**, the same places we push. In QKV-Lens's TriviaQA tests, Q+V scored 0.3 to 1.6 AUROC points below Q+K, so this costs little.
3. **The risk is Truth.** The only published query push on TruthfulQA made answers more informative and less true. DISCO's vector never checks the model's answers and LoFiT's training does, so a trained query push might avoid this. Nobody has shown that yet, as far as I found.
