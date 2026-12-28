**1. Is there little left to win from choosing what to lower?**
Yes, at fixed text length. Fact 2 caps the gain at about 10 points at .50 and about nothing above, and fact 4 shows better prices do not select better plans. But the ceiling assumes a cut leaves the length unchanged, and fact 3 breaks that: median maths length falls from 11,288 to 4,212. The room is in a quantity X cannot see: each unit's signed effect on the closing token's log-probability (end of thinking, final answer). X squares its effects, so direction is lost, and its 2,048-token replays never score "the text closes before the end".

**2. Root problem**
Tokens are memory, so a state cut that shifts the closing probability changes the future byte demand; KV cuts do not. Published methods price damage per byte at a fixed length.

My hypothesis for the mechanism:
- **Mid widths (6 to 3 bit):** slow heads accumulate rounding noise as a random walk over the half-life (fact 5's scale feedback is the extreme case). This diffuse read noise flattens the closing-token margin, so the text runs on, uses more KV, forces more cuts, and adds more noise. X walks every slow head through this regime.
- **2 bit:** the dead zone zeroes small entries at every token. The error becomes a deterministic shrink that erases old, weak writes and keeps the dominant ones. Reads of stale intermediate work vanish and the closing logit rises.
- **Puzzles:** grid cells and JSON structure are old, small writes, so the same shrink removes them (wrong grids, missing comma).

Evidence that would confirm it, under teacher forcing on uncut texts:
- The signed change in log p(close) for the 162 heads is positive at 2 bit and zero or negative at 4 and 3 bit, building over about 1,000 tokens. It is about zero for KV cuts and for 162 random heads.
- Splitting q'S by age of write shows 2 bit removing the old-write share.
- At wrong grid tokens, the margin loss traces to those old-write reads.

It is refuted if the signed shift is zero under teacher forcing (shortening would then be free-run chaos), or if the shift is monotone in width (then it is plain forgetting, already published).

**3. Method: closing-aware pricing**
- **Observes online:** the running mean closing hazard h̄ (the model's own probability of the closing token) and the horizon H, the tokens left before the end. H is the smaller of the length cap and the memory-death point forecast from bytes per token.
- **Measures offline:** s_u(w), the signed mean shift of log-hazard for unit u at width w, from the same replays that give D_u.
- **Decides by:** G_u = log(1 − exp(−h̄·e^{s_u}·H)) − log(1 − exp(−h̄·H)), the gain in log-probability that the text closes in time.
  - Queue price is (D_u − G_u)/bytes_u, with D converted to KL nats so both are in one currency.
  - Any unit with G_u > D_u is lowered at once, even with memory free.
  - Units with s_u < 0 (the noisy mid widths) are charged extra, so slow heads skip 4 and 3 bit.
- **Versus X:** X omits the G term and cuts only when memory is full.
- **Versus XW:** XW is a fixed list applied to every text. Here the set, timing and width follow from h̄·H per text.
- **Why it is no hand rule or forgetting knob:** G is a log-probability of the model's own later token, with no threshold and no decay parameter.
- **Puzzles:** when h̄·H is large the text will close anyway, so G ≈ 0 and the method reduces to X (89 at .60). Only texts forecast not to close pay the damage.

**4. Test (3 GPU-hours)**
- **Step A (about 1 h):** teacher-forced replay of 40 texts, measuring s_u for the 162 heads at 2, 3 and 4 bit, random heads, and KV.
  - Kill if mean s at 2 bit is ≤ +0.1 nat, or no larger than for random heads.
  - Kill if h̄·H at token 2,048 predicts "unended under X" with AUC below .65.
- **Step B (about 2 h):** 400 free continuations at 8K .50.
  - Kill if the total is below 72 (X 58.2, XW 79.5).
  - Kill if puzzles fall below 74 (X's .50 level).

| Forecast | Maths | Puzzles | Total |
|---|---|---|---|
| 8K .50 | 85 | 78 | about 81 |
| 8K .60 | 84 | 87 | about 86 |

**5. Is a contribution reachable?**
Yes, but only through the length coupling. If Step A kills it, bits-only on one text has nothing left. The smallest opening would then be to let the horizon be shared, with memory traded between texts, where the byte value of tokens saved is directly measurable.
