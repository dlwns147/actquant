**1. Root cause.** At 2 bit the codec itself forgets: it loses about 4.7 % of old content per write, a half-life of about 14 tokens (3 bit: about 500). Harm therefore depends on the width while content is being held, not the width at read time.

- **Thinking:** what a head holds is restated on the page, so the model's own gates let it go. The codec's forgetting is hidden, or shortens the text.
- **Answer opening:** the head latches a format obligation (string open, comma due) that is read 200 to 1,200 tokens later.
- **Separating quantity:** survival of a write from token t to read s, R_h(t→s) = Π_{u=t+1..s} ρ_h(u)·(1−ε_{h,w(u)}). Here ρ is the model's own per-token retention, ‖g(S − b k k'S)‖/‖S‖, and ε is the measured codec loss.
- **Fit to fact 3:** .953^n at n = 32 / 64 / 96 / 128 is 21 / 4.6 / 1 / 0.2 %, matching the monotone quartiles. A later rise keeps the erased residue faithfully, so it cannot repair.
- **Which heads:** this does not follow from mean half-life. The 162 slow heads with the same late rise keep puzzles at 89, so the carriers are among the 412 "fast" heads. My hypothesis, unproven, is that they are fast only on average and their gates switch to hold (ρ→1) at structure-opening tokens.

**2. Rule.** At every token the engine already has g, b, k and S, so it computes per head:

- ρ_h(t), smoothed over 8 tokens;
- ε_{h,w}(t) = 1 − ⟨Q_w(S),S⟩/‖S‖²;
- the codec's share of forgetting, φ_h(w,t) = ε/(ε + 1 − ρ).

Price: X's replay damage is measured in two bins, c_h^{flow}(w) for φ < ½ and c_h^{hold}(w) for φ ≥ ½. The hold bin uses single-token error injection and counts only effects at lag > 128. Both are label-free and come from the same replays.

- **Down:** when memory is full, least current price per byte, in one queue with the KV, as now.
- **Up:** checked every token, not every 128. When a 2-bit head enters the hold bin, its price jumps and the queue is re-solved at once, paid by KV units.

</think> is not used; if the measure fires there, the token is derived. X's price hides two things: the average is dominated by flow positions, and damage depends on the width at write time, not the present width.

**3. Nearest work.** From your list, STEPQuant / GGA+PW (2609.38169) gives a lifetime price for state heads. It is offline, one constant per head, with no live gate conditioning, no rise and no KV queue. 2611.40077 treats forgetting as a knob, not as a codec side-effect to be priced. I know of nothing that prices write-time irreversibility of a quantised recurrent state.

**4. Refuting experiment.** Use the same thinking texts and seeds, redrawing answers only (about 2 GPU-h).

- **Arm A:** the 60 heads with highest φ over the first 128 answer tokens rise at the boundary before </think>; the other 513 rise late as in XC.
- **Arm B:** 60 random heads instead.
- **Kill:** A's unparsable share ≥ 10 %, or B within 5 points of A.
- **Forecast:** A 4 %, B 19 %.

Cheapest check, gradients only: on the 86 broken and 86 intact texts, take |∂log p(comma)/∂S_h(t) · e_h(t)|² for t in the first 128 answer tokens. I forecast ≥ 70 % of the mass in ≤ 60 heads with φ ≥ ½, and thinking positions at equal lag ≥ 10× smaller. If the mass is spread evenly or sits in low-φ heads, the cause is dead.

**5. Worth continuing?** Yes, conditionally. The rival in fact 6 chooses by kind of prompt, which is a label on the input and fails on mixed or unknown kinds. But at 8K we do not beat it on accuracy (88.0 / 83.0 against 91.8 / 88.2), and the claim must not pretend otherwise.

The method must win at 16K cap .50, where neither fixed width closes both tasks (X 48 | 91, 2 bit from token 0 97 | 78) and the label-free cut at first-full gives 90 | 86. It must also win on a pool where the prompt kind is not given. Run the rival there first.

If the gate-conditioned rule does not beat the rival at 16K and come within 2 points at 8K, stop the method line. Report the root cause instead (codec forgetting against the model's hold, irreversible at write time) as a finding with the engine fix "rise at the hold signal".
