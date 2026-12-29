1. **Root cause: content that one 2-bit stretch destroys and nothing restores.**
   - The 2-bit code loses about 4.7 % of a head's old content at every write. The rest of the content written at time t, still there n tokens later, is
     `R_h(t,n) = (∏_{s=t+1}^{t+n} g_h,s) · ∏_s (1 − ε(w_h,s))`.
   - In ~128 writes at 2 bit, (0.953)^128 ≈ 0.002, so almost nothing survives. Raising the width later cannot bring back what was never kept.
   - **Thinking:** the later text barely needs the slow heads' exact content. The answer reads the thinking through the KV (exact tokens), and the thinking repeats itself.
   - **Answer:** at "{" the model writes a format commitment (an object is open; a field follows the string) whose only long-lived carrier is the slow heads. It is read again 200 to 1,200 tokens later, at the comma.
   - **Separating quantity:** how much the future depends on the head's state now:
     `A_h(t) = Σ_{τ>t} ‖∂ log p(x_τ)/∂S_h(t)‖²_F`.
     The harm of n writes at 2 bit from t is about `ε₂ · ‖S_h(t)‖² · A_h(t) · (1 − R_h)`.
   - **Forecast:** A_h is low and flat through the thinking and jumps at the answer onset.
   - **Which heads:** yes, it follows. The harm sits in heads whose g_h^Δ is not negligible at Δ ≈ 200 to 1,200, i.e. half-life over about 100 tokens. Fast heads lose the commitment anyway, so they carry no harm.

2. **Label-free rule.**
   - **Online proxy for A** (A itself needs the future). For each head and token, take the relative innovation of the delta-rule write times the head's lifetime:
     `P_h(t) = (‖β_t k_t (v_t − S_{t−1}ᵀk_t)ᵀ‖²_F / ‖S_{t−1}‖²_F) · 1/(1 − ḡ_h)`.
     This is new content times how long it will stay.
   - **Damage a freed byte**, at width w: `D_h(w,t) = EMA₁₆(P_h)(t) · ε(w) / bytes(w)`.
   - **KV units:** keep X's price.
   - **One queue, every token:**
     - Down: when memory is full, the unit with the least D goes down.
     - Up: when a head's D at its current width exceeds the queue's lowest-priced unit by the byte ratio, the head goes up (at most 6 bit) and the cheapest units pay for it.
   - **</think>:** not used. The rule predicts a rise at the answer onset (and at any other new commitment) because innovation in the slow heads jumps there.
   - **What X hides:**
     - X has one constant per head, averaged over all positions. Rare, high-stakes moments at the start of a new structure vanish in that average.
     - Its squared first-order effect is reversible in form. It misses that losses compound per write ((1 − ε)^n) and cannot be undone.
     - It prices a width, never the timing of a width.

3. **Nearest published work** (I cannot verify this here):
   - ThinKV (2025): precision and eviction of the KV chosen by thought segment in reasoning models.
   - ZipCache and MiKV: precision per token by how salient it is.
   - HAWQ: precision set by sensitivity (Hessian).
   - None of them treats recurrent state heads, the irreversible loss per write, a price set by innovation × lifetime, or rises and cuts in one queue shared with the KV.

4. **Experiment that would refute the cause** (re-draw answers only, on fixed XC thinking; about 3 GPU-hours, 218 puzzles). Four arms, each a 128-token stretch at 2 bit:
   - (a) slow heads only, at the answer onset;
   - (b) fast heads only, at the onset;
   - (c) slow heads, starting 300 tokens into the "reasoning" string;
   - (d) none.

   | Arm | Forecast unparsable |
   |---|---|
   | (a) slow, onset | ~22 % |
   | (b) fast, onset | ≤ 4 % |
   | (c) slow, mid-answer | ≤ 7 % |
   | (d) none | ~2 % |

   - **Kill:** (b) ≥ half of (a), or (c) ≥ half of (a).
   - **Cheapest check (gradients only):** on existing XC texts, backpropagate the comma token's log-prob to S_h(t) for all t.
     - Forecast: over 60 % of the gradient mass sits in slow heads in the first 128 answer tokens.
     - Second forecast: P_h jumps at least 5× above its thinking median within 16 tokens of the onset, in at least 80 % of texts.
     - Kill: less than 30 % of the mass there, or no jump.

5. **Is it worth going on, given fact 6?** Only conditionally. The prompt-kind rival works because the prompt reveals the answer format. That is a hand label, but a cheap one, and at 8K it wins: 91.8 / 88.2 against 88.0 / 83.0.
   - The rule must win where that label carries no information:
     - (i) 16K at cap .50, where a fixed 3 bit for puzzles fills memory and the rival's puzzles lose texts that never close;
     - (ii) a mixed set behind one prompt template, with the format in the answer only.
   - **Stop rule:** if the rule does not beat the rival by at least 3 points on (i) and (ii), drop the method claim. Publish the finding as analysis: the first answer tokens carry fragile, irreversible commitments in slow state heads, while long thinking tolerates 2 bit.
