1. **The root problem and the claim.** X gives each head one price for the whole text. But a state head's damage changes with the phase of the text. In the thinking, the 162 heads cost almost nothing (.0003 nats a token). While the answer is written, the same heads' new write errors cost a lot (1.6 nats at one place). The step-245 fact supports this claim: state width should follow the current damage rate. A rise only stops future write error, but that is enough here, because the state is re-encoded at every token and so a wider width takes effect at once. A lowered KV block cannot be repaired that way.
   **Not yet supported:**
   - that the rise can be paid for inside a real cap (only +7.1 where the 1.2 MB fit);
   - that any label-free signal finds the moment (entropy failed);
   - why the early cut helps at all.

2. **The method: a reversible state width with a measured rate.**
   - **Measurement.** Every R tokens (for example R = 64), replay the last R generated tokens teacher-forced. Do it twice, with head h at width w and at the next width up. The rate is r_h(t,w) = mean KL(p at the higher width || p at width w) over those tokens. The heads to test come from X's first-order damage, using the gradient of the current tokens' log-probabilities with respect to each head's read q'S. This is label-free: it uses only the model's own text.
   - **Price per byte for a rise:** ρ_h = [r_h(t,w) − r_h(t,w⁺)] · H / ΔB_h. Here H = min(the codec's relaxation length, about 1,000 tokens; tokens left under the cap). H is a measured quantity, not a knob.
   - **Rise rule.** Raise h if ρ_h > min_u c_u, where c_u is X's damage per freed byte for lowering unit u (a KV head or another state head). The cheapest such units pay for it. Lower h again when the inequality reverses. Switching is free because the state is re-encoded every token, so no hysteresis constant is needed; noise is handled by a lower confidence bound on r.
   - **The moment.** It comes from the measured r_h, so "</think>" never appears in the rule. Even if r jumps at </think>, that token is the model's own output, so reacting to it is not a label. A rule that bypassed r by using the token directly would be a hand rule and would not carry over to other formats.
   - **The thinking phase.** This price makes the 162 heads the cheapest units during the thinking, so they would be lowered first once memory is full. It does not explain why lowering them before any memory pressure helps, which is XW's early cut. That benefit (shorter thinking) remains unexplained, and no given-text number has predicted it.

3. **Nearest published work.**
   - **ThinKV** (KV compression for reasoning models that depends on the type of thought; it assigns precision and eviction by phase).
   - **Any-Precision LLM** (switching weight width at run time).
   - **PM-KVQ** (lowering KV progressively; it only lowers).
   - **ZipCache and MiniKV** (KV precision by token saliency).

   **What stays ours:**
   - raising widths during the text, which is valid only for a re-encoded recurrent state;
   - a price set from the damage rate measured over the next H tokens, inside one queue with the KV;
   - KV paying for state rises.

4. **The decisive comparison.** At 8K .60 and .50, with paired seeds, under the real cap, compare:
   - XW + rise paid by KV cuts, against
   - XW with the 162 heads fixed at the static width that uses the same bytes over the whole text (about 3 bit).

   **The rival that could take it away:** those heads at a fixed 3 or 4 bit from the first token. If that keeps the early cut and also keeps the puzzles, the rise is worth nothing. Two controls go with it:
   - full-precision answers for every method, as an upper bound showing that the loss sits in the answer;
   - X + rise, which should gain about nothing because X is already at 89 on puzzles. That would show the rise repairs XW specifically.

5. **Forecasts for XW + rise paid by KV cuts inside the cap (maths | puzzles).**

| Cell | XW | X | Forecast |
|---|---|---|---|
| 8K .60 | 90 \| 72 | 40 \| 89 | 89 \| 80 |
| 8K .50 | 91 \| 70 | 40 \| 74 | 89 \| 75 |
| 16K .50 | 88 \| 68 | 42 \| 90 | 86 \| 74 |

   The KV cuts that pay for the rise cost maths about 1 to 2 points.

   **Kill.** The method fails if any of these holds:
   - the puzzle gain over XW is below +4 at 8K .60;
   - maths drops by more than 3 points;
   - the fixed 3-bit rival comes within 2 points of XW + rise on puzzles.
