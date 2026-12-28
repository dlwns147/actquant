# E-0194 / i3, from outside: the gain is in how far the memory reaches, not in which unit is cut next

**Short answer.** I find no defensible gap in the quantity every attempt chooses. The measured room is at the "length wall" (memory full with every unit at its lowest width) and in how long the texts get. My hypothesis is that a cut frees bytes but also makes the text longer, which uses those bytes back up ("induced demand"). Its first test is a CPU pass over stored outputs. I give no idea yet. A principle that counts induced length needs the user to lift an exclusion.

## 1. Evidence

**The quantity that is closed to this angle.** Every attempt chooses the width schedule: which state head or KV head goes down next, to how many bits, ordered by damage per freed byte whenever memory is full (facts.md:5). That choice has little room left:
- A published gradient price gives the same order, rank correlation .97–.99 (question.md:337).
- Per-text prices, raising a cut head again and decay kept outside the codes each change damage by about 1 % (facts.md:9, 19).
- Within the wall, a better choice of cuts can win about 0–2 points (facts.md:23).

**Where the loss is.**
- Texts that end are 95–100 % right in every arm. All the loss is texts still running when memory is full (facts.md:6).
- At cap .50 the wall stops 32–40 % of X's texts (X is the present method). Moving the cap to .60 returns 9.2 / 8.1 / 5.1 points at 4K / 8K / 16K from texts that end beyond the .50 wall (facts.md:23).
- The same method with shorter texts (added forgetting, R) beats Z by +32.0 [26.5, 37.5] at .50, N8. Mean tokens are 7,035 against 9,355, and texts that both arms end are 97.7 % right in each (question.md:334). Added forgetting is excluded now; this only shows the size of the length lever.

**Three forecasts by the price that failed, all the same way.**
- **V** (write-queue length lowered by the price) gives 384 more tokens of reach at N4. Yet at N8 it loses −7.0 [−12.5, −1.5] among texts X ends within its own reach, and 5.8 more texts do not end (question.md:368, 371). At N16 it is −8.2 [−13.0, −3.5] (question.md:372).
- **T** (dither at 3 bit too) loses −7.0 [−12.5, −1.5], and more texts do not end (question.md:369).
- **The write correction** was forecast at +6 to +10 and measured at +3.0 / +2.0 / +4.0 (question.md:356, 358, 361).

In each case the bytes were freed but the texts grew.

**The size of the effect.** Equal-byte state plans differ by up to 1,393 tokens of answer length. That is 6.4 MB of 2-bit KV, against the 7.6 MB that dropping the whole state frees (facts.md:14). The 2-bit KV cost is 0.59 MB per 128 tokens, about 4.6 KB a token. So 7.6 MB is about 1,650 tokens of room, and up to 1,393 of them can be spent again on longer text.

**Outside source.** In road networks, adding capacity induces traffic about one-for-one. Duranton & Turner, AER 101(6), 2011 ([PDF](https://economics.brown.edu/sites/g/files/dprerj726/files/news/Duranton_Turner_AER_2011.pdf)) find that vehicle-kilometres rise roughly in step with added interstate lane-kilometres. Their conclusion is that capacity additions do not relieve congestion; pricing the use does.

The match here: a cut adds capacity (bytes), and the compression error that comes with it adds demand (tokens). Every method in this space shares one assumption, whether static, PM-KVQ or X: the token trajectory is exogenous and the allocator only reacts to it. The records contradict that assumption.

## 2. Question, then problem

**The question as posed is spent.** It asks why HX1017 is best and whether the reason can be read from a head without accuracy. Records already decide it (question.md:94: a cause-only plan failed, −11.0). Under any answer, the 0–2 point ceiling on order means a better answer does not move the goal sentence much.

**The question that serves the goal:** does a cut buy net reach? Net reach is the bytes it frees, divided by KV bytes per token at the floor, minus the extra length it causes.

- If the elasticity (extra tokens per freed token) is near 0, the wall is set by floor bytes alone. Then the only open lever is the floor's byte content, which the menu fixes.
- If it is near 1 for some cuts (V suggests yes), a cut can lose reach. That is a problem that cannot arise with static widths (there is no wall during generation) or with KV-only lowering (KV cuts free more bytes every token, facts.md:4).

**Can the existing comparisons tell these apart?** Only partly. Every accuracy contrast mixes damage and length.

**Cheapest settling measurement (CPU, stored outputs, no GPU).** For each paired arm with the same prompts and seeds (X–O, X–V, X–T, Z–N, Y–Z, at .50 and .60, N4/N8/N16):
1. Take the texts both arms end.
2. Compute Δ(median natural length) and divide it by the arm's freed tokens at the floor.

Both-ended pairs bias the estimate low, because the longest texts are the ones cut off, so the result is a lower bound.

**What the gain could be, in the goal's units.**
- **Upper bound:** about 30 points. This is the R−Z gap, length only, on a single cell (question.md:334).
- **Lower bound:** 0, if the elasticity is ~0.
- **Noise:** the paired CI half-width is about ±5–6 points per 400-text cell (e.g. question.md:349).
- **M** (the smallest gain that would change a choice): about 5 points.

Because the upper bound is far above M and the lower bound is 0, the gap is not resolved until the elasticity is measured.

## 3. Hypothesis

**Cause I find best supported.** Errors that state cuts and queue cuts leave behind push the model's own continuation longer. For some units, the induced length outgrows the bytes the cut frees. The price cannot see this for two reasons:
- It is sign-free: half the squared effect on log-probs.
- It is open-loop: measured on fixed texts, so it never sees the model's own words changing.

Pre-cut records agree. The mean write law (a systematic push), not rounding noise, separates plans (question.md:75). And the loss of old content acts as a brake on closing (question.md:29, 45).

**Strongest rival.** The price is right in order but wrong in scale against bytes. Under this rival, induced length is proportional to the price, so one conversion constant per cap would fix the forecasts. That leaves the problem inside the closed quantity.

**Telling them apart.** Across the paired arms above, correlate the forecast damage change with the measured Δ length.
- High, same-sign rank correlation supports the rival.
- Opposite signs support mine. V and T already point this way: the price forecast a gain and length rose.

**What kills my hypothesis:** an elasticity lower bound below 0.2 in every pair, together with a price–length rank correlation of 0.8 or more.

## 4. Idea

None. The gain is unmeasured and the hypothesis is only partly supported (V, T, facts.md:14). Any method I could derive would still output the closed quantity (which unit is cut next), only counted in net tokens. By this angle's rule that is not outside, so I drop it until the measurement above says otherwise.

**Needs the user:** Count a cut's value in net reach: freed bytes divided by floor KV bytes per token, minus the expected length the cut induces. Estimate the induced length from the model's own generations on calibration prompts, never on benchmark items. Refuse any cut whose net reach is ≤ 0, which would have refused V and T before they were run. This is the road-pricing remedy carried over: price the demand, not only the capacity.

It lifts the line in facts.md:3 that excludes "any score made from 'the text does not end'" (and the user's 12-26 02:44 reading, user_words.md:198). Expected length is the mechanism behind not ending, not the ending label, but it is close enough that the user must decide. The user's 07:58 words (user_words.md:390) suggest they may accept it if it is derived.

Cheapest check that it is worth it: the CPU elasticity pass in §2. Go on only if some unit class shows an elasticity lower bound of at least 0.5.

Sources:
- [Duranton & Turner, "The Fundamental Law of Road Congestion: Evidence from US Cities", AER 101(6), 2011 (PDF)](https://economics.brown.edu/sites/g/files/dprerj726/files/news/Duranton_Turner_AER_2011.pdf)
- [RePEc entry](https://econpapers.repec.org/RePEc:aea:aecrev:v:101:y:2011:i:6:p:2616-52)
