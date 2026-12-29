**A. CAUSE**

The 8-bit state of W0 is not better but unlucky: its memory is too long. Each write adds rounding noise that leaves only at the head's own decay rate, so the standing noise floor is highest in the slow heads. An old write stays readable until its decayed size sinks under that floor. Size falls exponentially, so a noise ratio r shortens the readable span by log2(r) half-lives.

- **8 against 4 bit:** about 16× noise (extrapolated at 2× a bit) removes about 4 half-lives: 460 tokens at the median W0 head, 3,100 at the slowest.
- **4 against 3 bit:** one more half-life, hence 3 ≈ 4 ≠ 8.
- **2 bit:** loss a (4.7 % a write, half-life about 15 tokens) turns this into a collapse: maths 91, puzzles lost.
- **Fast heads:** they live inside the FP8 last-8 window, so nothing changes.

Shorter memory changes what is written (fewer returns to old lines), so thinking closes earlier with no hazard change on given text. Cap .80 (maths 36.8) and the 41-against-13 closings before any cut already exclude conversion shock.

Predictions, as a share of the gain XG − XN:

| Cause | 6 bit from start | 3 bit from token 2,048 | 3 bit to 2,048, then 8 |
|---|---|---|---|
| Noise floor (mine) | about half | late part only | most; the floor outlives the switch |
| Loss a | none | late part | early part |
| Scale refit or correction constants (any codec write) | full | late part | early part only |
| First conversion | none | none | full |

**B. SCORE: memory length in tokens**

On given text, capture each head's keys, values and gates once, then replay the write law offline at each width. For a write at token s with key k and value v, the read-back at lag t is: state(s+t) applied to k = g·v + rest.

- g_t = mean read-back gain; it carries own decay, erase and a.
- n_t(w) = RMS of the rest relative to |v|: cross-talk of other writes plus accumulated rounding noise.
- H_h(w) = Σ_t g_t² / (g_t² + n_t(w)²).
- T_h(w) = H_h(8) − H_h(w) = tokens of memory removed.

There is no threshold: each lag counts by its recoverable fraction. Cross-talk keeps H(8) finite.

**Cost:** one capture pass over about 32 texts of 2,048 tokens, plus replay of 768 heads × 5 widths. I estimate under 0.5 GPU-hour, with no sampling.

**Link to outcome:** ending needs no labels. The plan dose is D = Σ_h T_h(w_h). One curve F(D), the share of texts ended by 8K per task, is fitted on the seven arms already run and checked leave-one-arm-out. It rises then falls: maths over-remembers, puzzles lose track.

**What it says in advance:**
- W0 has large T at 3 bit.
- Fast heads have T ≈ 0.
- Dear heads buy T only at a high X price.
- The size of the gain is F(D + T) − F(D).

**Why it does not fail as the others did:**
- Hazard and KL hold the text fixed, and KL measures distance to a model that is itself the worst finisher.
- Single-unit free text has per-head effects below its 3-point error.
- T is deterministic, so all sampling error is spent on one dimension with 400 answers an arm.

**C. SEARCH**

X cannot lower early because it prices bytes on a text of fixed length. A token never written is KV bytes never needed.

- **Net price of a cut:** X's price − μ × (tokens saved, from F′(D)·T) × KV bytes a token. μ is the harm-per-byte rate X's greedy rule already shows at the cap.
- **Early lowering:** units with negative net price are lowered at token 0, in order of T per unit of X price, until F′ reaches zero. The stopping point comes from the curve, not from a set value.
- **After that:** X's greedy rule runs unchanged for state and KV. Expected KV demand is taken from the survival curve of still-running texts under the plan.

**D. NEAREST WORK**

I did not search the web; these are from memory and should be checked.

- **Memory capacity and Fisher memory curves of noisy linear recurrent networks** (Jaeger 2001; Ganguli, Huh, Sompolinsky 2008): H is that quantity for a rounded GatedDeltaNet state.
- **Hessian/Fisher mixed-precision pricing** (HAWQ family; KVTuner for KV): this is X.
- **2611.40077.**

Plainly: in effect this is forgetting again. Ours would be only this:
- the forgetting comes from width alone, with no added decay;
- it is measured in tokens per head and width;
- it is priced in bytes through text length, so early lowering follows rather than being imposed.

**E. FIRST TEST**

**Step 1 (about 0.5 GPU-h, no free text):** compute T. It is dead if either holds:
- W0 does not separate from the other 411 cheap heads on T(3 bit), with AUC under .7.
- T(4)/T(3) is under .5.

**Step 2 (three arms, about 1.2 GPU-h):**

| Arm | Forecast (right % all) | Dead if |
|---|---|---|
| W0 at 6 bit from the start | 64 (maths 46) | ≥ 69 (categorical codec effect) or ≤ 59 (loss a alone) |
| T-matched set outside W0 at 3 bit | 67–71 | ≤ 60 |
| Byte-matched set with T ≈ 0 at 3 bit | 57 | ≥ 64 |
