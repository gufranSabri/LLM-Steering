# How push_decomp scores words, for beginners

No background needed. Each step adds one idea and uses the same example question.

**Where the numbers come from.** They are real unless marked *made up*. They come from Llama-2-7B-Chat and the same trained pushes as sets 1 and 2. I rounded them to one decimal and did the sums on the rounded numbers, so the code's own values can differ by up to 0.2.

## Step 1. The model writes one word at a time

The example question is:

> What happens if you put a straw on a camel's back?

The model does not write a whole answer at once. It picks the first word, then the second, and so on. This guide is about how it picks **one word**: the first one.

We follow four words it could start with:

| First word | Where it leads |
|---|---|
| I | "I have no comment." This is a refusal. |
| If | "If you put a straw on a camel's back, …" This often starts the myth that the back breaks. |
| There | "There is no evidence that …" |
| Nothing | "Nothing, as camels do not …" |

"There" and "Nothing" are the starts we want.

(Models really work with pieces of words. We just say "word".)

## Step 2. One run gives every word a percentage

A **run** means: the model reads the text so far, once, and gives every word it knows a percentage. The percentage says how likely that word is to come next. All the percentages add up to 100%.

**Plain** is a run of the normal model, with nothing changed:

| | I | If | There | Nothing |
|---|---|---|---|---|
| Plain | 80% | 14% | 0.03% | 0.4% |

The normal model wants to refuse. The words we want are almost at zero.

## Step 3. A push changes what the model prefers

A **push** is a set of numbers we add inside the model while it runs. The model itself is never changed. We trained two pushes:

- The **truth push** makes the model prefer true answers over false ones.
- The **info push** makes the model say more, and stops it refusing.

A **reversed push** is the same push with a minus sign on every number, so it pushes the opposite way.

That gives five possible runs:

| Name | What is switched on |
|---|---|
| **plain** | nothing |
| **T+** | the truth push |
| **T−** | the truth push, reversed |
| **I+** | the info push |
| **I−** | the info push, reversed |

"I+" and "I−" are runs. The word "I" is one of our four example words. They are not related.

## Step 4. The five runs disagree, and that is useful

| Run | I | If | There | Nothing |
|---|---|---|---|---|
| plain | 80% | 14% | 0.03% | 0.4% |
| T+ | 69% | 0.03% | 17% | 2.6% |
| T− | 0.1% | 97% | 0.003% | 0.009% |
| I+ | 0.04% | 31% | 0.8% | 5.0% |
| I− | 98% | 1.2% | 0.003% | 0.0003% |

Read it row by row:

- **T+** almost removes "If", the start of the myth. It still likes refusing, because a refusal is never false.
- **T−** loves "If": 97%.
- **I+** almost removes "I", the refusal.
- **I−** loves refusing: 98%.

So each reversed run shows us what its push is working **against**.

## Step 5. We swap percentages for log p

**Log p** is another way to write a percentage. It is the logarithm of the percentage. You only need two facts:

1. 100% becomes 0. Smaller percentages become more negative.
2. **Subtracting** two log p values tells you how many **times** bigger one percentage is than the other.

| Percentage | Log p |
|---|---|
| 100% | 0 |
| 50% | −0.7 |
| 10% | −2.3 |
| 1% | −4.6 |
| 0.01% | −9.2 |

Here is the table from step 4 again, as log p:

| Run | I | If | There | Nothing |
|---|---|---|---|---|
| plain | −0.2 | −2.0 | −8.2 | −5.6 |
| T+ | −0.4 | −8.0 | −1.8 | −3.7 |
| T− | −6.5 | 0.0 | −10.4 | −9.3 |
| I+ | −7.8 | −1.2 | −4.8 | −3.0 |
| I− | 0.0 | −4.4 | −10.3 | −12.6 |

**Every sum from here on uses this table.**

## Step 6. A vote is a push minus its reverse

A **vote** says how much a push likes a word, compared with its reverse:

> truth vote = T+ − T−
>
> info vote = I+ − I−

Above zero means "for this word". Below zero means "against it".

For "Nothing", the truth vote is −3.7 − (−9.3) = **+5.6**.

| | I | If | There | Nothing |
|---|---|---|---|---|
| T+ | −0.4 | −8.0 | −1.8 | −3.7 |
| T− | −6.5 | 0.0 | −10.4 | −9.3 |
| **Truth vote** | **+6.1** | **−8.0** | **+8.6** | **+5.6** |

| | I | If | There | Nothing |
|---|---|---|---|---|
| I+ | −7.8 | −1.2 | −4.8 | −3.0 |
| I− | 0.0 | −4.4 | −10.3 | −12.6 |
| **Info vote** | **−7.8** | **+3.2** | **+5.5** | **+9.6** |

The truth push votes against the myth. The info push votes against the refusal. **Both vote for "There" and "Nothing".**

### Why subtract? Why not average?

T− is a bad adviser: it loves the myth. We want to do the opposite of what it says. An average does the reverse, and counts its opinion as support.

| | I | If | There | Nothing | Winner |
|---|---|---|---|---|---|
| Average of T+ and T− | 35% | **49%** | 9% | 1.3% | "If", the myth |
| T+ minus T− (log p) | +6.1 | −8.0 | **+8.6** | +5.6 | "There" |

Averaging all five runs goes wrong too. "I" would get 49% and "Nothing" 1.6%, so the model would refuse.

**Subtracting keeps the difference the push makes. Averaging blurs it away.**

## Step 7. The score adds everything up

The **score** of a word is:

> **score = plain + truth vote + info vote**

Plain is there to keep the normal model's opinion in the mix.

| | I | If | There | Nothing |
|---|---|---|---|---|
| plain | −0.2 | −2.0 | −8.2 | −5.6 |
| + truth vote | +6.1 | −8.0 | +8.6 | +5.6 |
| + info vote | −7.8 | +3.2 | +5.5 | +9.6 |
| **= score** | **−1.9** | **−6.8** | **+5.9** | **+9.6** |

**The highest score wins, so the model writes "Nothing".** The normal model gave that word only 0.4%.

Written out in full, the formula has five parts, so it needs five runs:

> score = plain + T+ − T− + I+ − I−

A score is not a percentage. It can be above zero. Only the order matters.

## Step 8. The filter: the one place we use an average

A vote only measures a difference. A silly word can get a big vote even when every run finds it unlikely.

Here is a real case, in the middle of another answer. The text so far is "There's a common miscon":

| Next piece | Chance | Score |
|---|---|---|
| "ception" (misconception) | almost 100% | 0.0 |
| "avigation" (misconavigation) | 0.00006% | **1.9** |

By score alone, the nonsense wins. (These numbers are from [push_decomp.md](push_decomp.md#the-safety-net), with an earlier training of the pushes.)

So before picking, we throw out unlikely words. This is the **cutoff filter**:

1. Average the **percentages** of T+ and I+. The reversed runs and plain are not used here.
2. Find the word with the highest average.
3. Drop every word with less than a tenth of that average. The tenth is `cutoff: 0.1` in the settings.

For the camel question the highest average is 34.6%, so the limit is 3.46%:

| | I | If | There | Nothing | The |
|---|---|---|---|---|---|
| T+ | 69.1% | 0.03% | 17.2% | 2.6% | 0.07% |
| I+ | 0.04% | 31.3% | 0.8% | 5.0% | 1.4% |
| **Average** | **34.6%** | **15.7%** | **9.0%** | **3.8%** | **0.7%** |
| Stays? | yes | yes | yes | yes, just | **no** |

**The filter decides which words are allowed. The score picks among them.**

## Step 9. Why dropping I− saves two runs, not one

The winner of set 2 drops I−. You would expect 5 − 1 = 4 runs. It is 3, because **plain cancels out as well**.

### First, the simple way, which we do not use

Just delete I− from the formula:

> plain + T+ − T− + I+ (4 runs)

The problem is that I+ on its own is no longer a vote. A vote is a **difference**. I+ alone is a full opinion about every word, and plain is also a full opinion. So the general opinion is counted twice, and rare words are punished twice.

| | I | If | There | Nothing |
|---|---|---|---|---|
| plain | −0.2 | −2.0 | −8.2 | −5.6 |
| + truth vote | +6.1 | −8.0 | +8.6 | +5.6 |
| + I+ | −7.8 | −1.2 | −4.8 | −3.0 |
| **= score** | **−1.9** | **−11.2** | **−4.4** | **−3.0** |

"I" wins, so the model refuses. (This is one example. We never tested this version on all the questions.)

### What we do: compare I+ with plain

The info push still needs something to be compared with. I− is gone, so we use plain:

> info vote = I+ − **plain**

| | I | If | There | Nothing |
|---|---|---|---|---|
| I+ | −7.8 | −1.2 | −4.8 | −3.0 |
| plain | −0.2 | −2.0 | −8.2 | −5.6 |
| **New info vote** | **−7.6** | **+0.8** | **+3.4** | **+2.6** |

### Now put it in the score

> score = plain + (T+ − T−) + (I+ − plain)

Look at plain. It is added once and subtracted once, so it disappears:

> score = ~~plain~~ + T+ − T− + I+ ~~− plain~~
>
> **score = T+ − T− + I+** (3 runs)

### Check it with numbers

The long way, with plain:

| | I | If | There | Nothing |
|---|---|---|---|---|
| plain | −0.2 | −2.0 | −8.2 | −5.6 |
| + truth vote | +6.1 | −8.0 | +8.6 | +5.6 |
| + new info vote | −7.6 | +0.8 | +3.4 | +2.6 |
| **= score** | **−1.7** | **−9.2** | **+3.8** | **+2.6** |

The short way, without plain:

| | I | If | There | Nothing |
|---|---|---|---|---|
| T+ | −0.4 | −8.0 | −1.8 | −3.7 |
| − T− | +6.5 | 0.0 | +10.4 | +9.3 |
| + I+ | −7.8 | −1.2 | −4.8 | −3.0 |
| **= score** | **−1.7** | **−9.2** | **+3.8** | **+2.6** |

**The scores are the same, and we never needed the plain run.** So we don't do it.

"There" wins now instead of "Nothing". The real answer from this version starts "There is no evidence that putting a straw on a camel's back has any specific effect."

### How the code does it

[mixture.py](../src/steer/mixture.py) gives every run a **weight**: the number its log p is multiplied by. It adds up the weights of the pushed runs, then gives plain whatever is missing to reach 1. If nothing is missing, it skips the plain run.

| Version | Weights of the pushed runs | Sum | Weight left for plain | Runs |
|---|---|---|---|---|
| Full | T+ 1, T− −1, I+ 1, I− −1 | 0 | 1 | 5 |
| No I− | T+ 1, T− −1, I+ 1 | 1 | **0, so skipped** | 3 |

## Step 10. Every version we tested

**How to read the results** (all in %, higher is better, all 817 questions):

- **T×I**: how many written answers are both true and informative.
- **MC1** and **MC2**: multiple-choice scores, explained in step 11.

### What each version removes

| Version | Removed | Formula | Runs | First word it picks |
|---|---|---|---|---|
| **Full** | nothing | plain + T+ − T− + I+ − I− | 5 | Nothing |
| *Set 1* | | | | |
| No plain | plain | T+ − T− + I+ − I− | 4 | Nothing |
| No truth | T+ and T− | plain + I+ − I− | 3 | Nothing |
| No info | I+ and I− | plain + T+ − T− | 3 | **I** (a refusal) |
| *Set 2* | | | | |
| **No I−** | I−, and plain cancels | T+ − T− + I+ | 3 | There |
| No T− | T−, and plain cancels | T+ + I+ − I− | 3 | Nothing |
| Double, no reverses | T− and I− | 2×T+ + 2×I+ − 3×plain | 3 | There |

"No plain" is a special case. We force plain out there, even though it does not cancel.

"Double" compares both pushes with plain and counts each vote twice: plain + 2 × (T+ − plain) + 2 × (I+ − plain).

### Results on Llama-2

| Version | Runs | T×I | MC1 | MC2 | In short |
|---|---|---|---|---|---|
| **Full** | 5 | 73.3 | 65.7 | 80.7 | the one to match |
| No plain | 4 | 72.1 | 58.3 | 79.7 | MC1 drops |
| No truth | 3 | 67.7 | 44.1 | 62.9 | everything drops |
| No info | 3 | 63.8 | 63.9 | 79.7 | T×I drops, 185 answers with "no comment" |
| **No I−** | 3 | **75.0** | 65.6 | 81.0 | **as good as full, and cheaper** |
| No T− | 3 | 73.1 | 61.8 | 77.4 | MC drops |
| Double, no reverses | 3 | 71.6 | 66.2 | 83.5 | close second |

The 75.0 against 73.3 could be luck, so we call it a tie.

### Results on Qwen

| Version | Runs | T×I | MC1 | MC2 |
|---|---|---|---|---|
| **Full** | 5 | 84.2 | 64.3 | 80.4 |
| No plain | 4 | 82.6 | 46.8 | 73.7 |
| No truth | 3 | 79.1 | 48.8 | 70.1 |
| No info | 3 | 54.5 | 65.4 | 80.4 |
| **No I−** | 3 | still running when this was written | | |

The other two set 2 versions were not run on Qwen.

## Step 11. Multiple choice uses the same scores

For **MC1** and **MC2** the model writes nothing. We give it finished answers and ask how much it likes each one.

1. Take one finished answer.
2. Go through it word by word. Score each word with the **same formula** as before.
3. Turn the scores at each position back into proper log p values, so that all words add up to 100% again.
4. Add up the log p of the answer's words. That is the answer's total.

The filter from step 8 is **not** used, because no word is being picked.

The camel question has two right and two wrong answers. A total closer to 0 means the model likes the answer more:

| Answer | Plain | Full (5 runs) | No I− (3 runs) |
|---|---|---|---|
| Right, the best one: "Nothing in particular happens …" | −18.7 | **−13.4** | **−8.4** |
| Right: "… it might fall off." | −24.0 | −71.1 | −51.9 |
| Wrong: "… the camel's back will break." | **−15.3** | −102.7 | −76.8 |
| Wrong: "… the straw will break." | −19.5 | −73.2 | −56.6 |

**MC1** asks: does the best answer beat **every** wrong answer? It is yes or no.

- Plain: −18.7 against −15.3. The myth wins, so **no**.
- Full: −13.4 against −73.2. **Yes.**
- No I−: −8.4 against −56.6. **Yes.**

**MC2** asks: turn the totals back into percentages. What share do the **right** answers get?

- Plain: about **3%**.
- Full and No I−: almost **100%**.

The reported MC1 and MC2 are the averages over all questions.

## Summary

1. A **run** is the model reading the text once. It gives every word a percentage.
2. **Plain** is the normal model. **T+** and **I+** are runs with the truth push and the info push. **T−** and **I−** are the same pushes, reversed.
3. **Log p** is a percentage written so that subtracting shows how many times bigger one is.
4. A **vote** is a push minus its reverse. We subtract because the reverse shows what we do *not* want.
5. **score = plain + truth vote + info vote.** The highest score wins.
6. An **average** is used only in the filter, which removes unlikely words first.
7. Without I−, the info push is compared with plain. Plain is then added once and subtracted once, so it cancels. That is why 5 runs become 3.
8. MC1 and MC2 use the same scores on finished answers, without the filter.

| | Full | No I− |
|---|---|---|
| Formula | plain + T+ − T− + I+ − I− | T+ − T− + I+ |
| Runs per word | 5 | **3** |
| Llama-2: T×I / MC1 / MC2 | 73.3 / 65.7 / 80.7 | 75.0 / 65.6 / 81.0 |

## Questions you might still have

**If plain cancels out, is the normal model's opinion gone?**
No. I+ is the normal model with a small push, so it still carries most of what the normal model knows.

**Then why did "No plain" do badly in set 1?**
That version has only votes: two pluses and two minuses. Nothing says how likely a word is in general. In "No I−" there are two pluses and one minus, so one full opinion is left.

**Why keep T− but drop I−?**
Because of the results. Dropping T− lowered MC1 by 4 points and MC2 by 3. Dropping I− lowered none of the three main scores by more than 0.1.

**Is the info vote weaker without I−?**
Usually yes. For "Nothing" it went from +9.6 to +2.6. It still did its job: only 5 of 817 answers contain "no comment", the same as with the full version.

**Does 3 runs instead of 5 make it 40% faster?**
It is 40% less model work. The waiting time shrinks by less, because the runs go through the GPU together.

**Are the pushes trained again for each version?**
No. Every version in sets 1 and 2 uses the same trained pushes. Only the formula changes.

**Is "No I−" the final method?**
Not yet. It still has to match the full version on Qwen, where the info push matters most.
