# Deferred commit: the period decision, taken by a read-averaged injection law

## 1. Evidence

**Published**
- **GGA+PW** ([arXiv:2610.39931](https://arxiv.org/html/2610.39931v1), §4.3, Eqs. 15–19; our extract `knowledge/literature/2610.39931.md:15`). The window holds m=8 FP8 (p, v) branches at 2,112 B per head. "The old state is updated and quantized at every step" (Eq. 19); only a write's entry is delayed. It gives no equation for error against the number of re-quantizations, and Eq. 8 has no period variable.
- **PACE** ([arXiv:2610.29545](https://arxiv.org/html/2610.29545), §3.1, Eq. 5, §5.2–5.3, App. A Table 3, Limitations). It rounds once every d_P tokens and buffers (a, k, v). d_P is one global value per configuration. Eq. 5 is E_h = e_h/(1 − a_h^{2·d_P}), assuming independent errors, and the top quarter of heads per layer by E_h get 8 bits. "We round to nearest throughout." Qwen3.5-4B INT4 averages 76.7 / 84.1 / 86.0 at d_P = 1 / 8 / 32. Period and width are not optimised jointly, and stochastic rounding under periodic rounding is untested.

**Ours**
- Repeated injection is the damage: correcting every write of a 256-write window gives +0.0183 nats/step over correcting one write (`E-0185/results/finding_exp1.md:31,140`).
- Removing all of the residual gives 0.0205 of the deployed 0.0211 (`finding_exp1.md:14`).
- No write-time price ranks the E-0184 equal-byte width exchanges (`finding_exp1.md:100–111`), under 4^Δb scaling only (`:141`).
- The incumbent's 6,998,272 B already contain 1,622,016 B of queue, 23 % (`E-0170/results/probes/p1.md` item 4), with one encode per decode step.
- The codec is 20.1 ms of the 43.4 ms step (same file, item 5).
- Dev headroom of the exact-state arm over HX1017+quad: +8.3 pp pooled (MATH +4.5 [−1.5, 10.5], Zebra +13.3 [8.0, 18.7]; `E-0185/results/dev_verdict.json`, `E-0187/plan.md:15`).

## 2. Gap

**Question.** By which law does a head's read damage fall with commit period p, and therefore how should bytes be split between period and width?

**Why it is open.**
- PACE prices the error at the commit instant, under nearest rounding, where independence is an assumption. It never trades p against bits.
- GGA+PW has no p.
- The E-0187 plan fixes p "from byte arithmetic" and funds it through the Eq. 8 DP (`plan.md:8–9`), so p sits outside the objective.
- Remedy B2 of 1220-0646 (not run) copied the PACE form.

**Gain.**
- Forced: at most 0.0205 nats/step, against a scorer CI half-width of about 0.003 (`finding_exp1.md:14`).
- Free generation: at most +8.3 pp pooled; the share reachable by p is unknown.

## 3. Hypothesis

**H (read-averaged injection law).** Under subtractive dither each commit injects error of energy e_h, independent of the update and of earlier injections. An injection contributes e_h·L_h summed over later reads, where L_h is its lifetime under the exact transitions replayed from the buffer. There are N/p commits per N reads, so the mean read error is D_h(p) = e_h·L_h/p = D_h(1)/p.

- This holds for every head, whatever its decay, and equally in every direction, so it also holds in the future-read subspace that carries 87 % of the KL (`finding_exp1.md:15`).
- Constant-a check: the commit-instant variance e/(1−a^{2p}), averaged over the p reads, is e/(p(1−a²)).

**Rival (PACE Eq. 5 used as the price).** The ratio is (1−a²)/(1−a^{2p}), so fast heads gain almost nothing. At a = 0.7, p = 8 the rival predicts 0.51 and H predicts 0.125.

**Second rival.** Injections are not independent, because the quad phases or clamp overload at 2 bits correlate them (derivation wlw1: the lag covariances decide). The slope is then not −1.

**Cheapest test** (forced replay, no byte matching, under 1 GPU-h).
- Use the 40 T + 15 S histories of E-0185 at HX1017 widths with quad dither.
- Commit every p ∈ {1, 2, 4, 8} with exact fp32 replay between commits.
- Record per head the mean of ‖(Ŝ_t − S_t)ᵀq_t‖² over the 256 writes.
- Fit log D against log p within terciles of the measured mean decay ā_h.

**Kills H.** Pooled slope shallower than −0.5, or the fast tercile following (1−a²)/(1−a^{2p}).

## 4. Idea: commit when the queue is full, and stop buying period by a price-free rule

**The decision taken wrongly.**
- The incumbent (HX1017+quad on PW-S8) commits 8 times per 8 tokens while holding 8 slots.
- The plan's D_p buys p−1 new bf16 slots (516 B each) by lowering widths through Eq. 8, with one p for all heads.

**Rule derived from H.** Minimise Σ_h c_h(b_h)/p_h under Σ_h [2048·b_h + s·(p_h − 1)] ≤ B.

- Doubling p halves a head's damage for s·p bytes.
- One more bit divides it by r_h(b) for 2,048 B, which is 2048/log2 r_h per halving (1,024 B at r = 4).
- Raise p_h while s·p_h < 2048/log2 r_h(b_h).
- The head weight c_h cancels. This matters because no cross-head price passes (`finding_exp1.md:100`).
- r_h(b) is the measured ratio of own read error from the same replay.

**Worked case: a 2-bit head of HX1017 (491 of 768 heads are width 2 in the DB7 plan; `p1.md` item 1).**

| step | bytes per halving of damage |
|---|---|
| bf16 slot, p 1→2 | 516 |
| bf16 slot, p 2→4 | 1,032 |
| bf16 slot, p 4→8 | 2,064 |
| width at r = 4 | 1,024 |
| the 8 slots the head already owns, used as the replay buffer | 0 |

- The plan chooses p = 4 on new bf16 slots. Its second doubling ties with width, so D_4 − WB is predicted to equal the gain of the first slot only.
- The rule chooses p = 8 on the existing 2,112 B queue. It holds raw (k, v, α, β) instead of propagated branches and commits once when full. No width is lowered. Predicted read-error ratio: 1/8.
- New bytes go to at most one further bf16 slot, and only where r_h < 4.

**Predicted score.**
- Forced KL reduction against HX1017+quad: (1 − 1/8) × 0.0205 ≈ 0.018 nats/step on T, from H and `finding_exp1.md:14`.
- Incumbent: 0 by definition.
- Free generation: unknown. The bound is +8.3 pp; measure after the forced stage.

**Cost.**
- Zero added bytes.
- Encodes fall 8×, against a codec share of 20.1 of 43.4 ms. Reads add up to 8 rank-1 terms per head.
- Net tok/s is unmeasured; report it next to the unchanged codec (G-97).
- Build: the commit trigger plus raw-slot replay, behind the plan's two gates (p = 1 bitwise equal, unquantised replay equal to the GDN reference).

**Retire if** any of these holds:
- H is killed.
- Forced D_8 − HX is below 0.004 nats/step in either stratum (the plan's gate).
- FP8 raw-slot replay fails the reference gate.

**Control if the cause is wrong.** Per-step commit with the dither phase advanced once per 8 steps (t → ⌊t/8⌋). This gives the same phase sequence with 8× more injections. If it gains as much, the effect is the phase, not the injection count.

**Nearest published.** PACE decides one global d_P and ranks heads for 8 bits by commit-instant E_h under nearest rounding. This rule prices period and width in one objective by the read-averaged 1/p law under dither, and stops by a weight-free within-head comparison.

**Repeats.**
- 1220-0646 B1 (whole-queue fold, not run). It was forecast below HX1017 as a replacement on DB7 with nearest rounding. Now it sits on HX1017+quad, where E-0185 measured repeated injection as the damage and dither makes injections independent.
- 1220-0646 B2. Its PACE-form objective is the rival here.
- "First-power" (dropped). That was a law in bits; this is a count of injections.

**Not proposed.** Per-head p_h ∝ √(c_h/s) across heads needs a cross-head price that the records do not have.

Sources: [arXiv:2610.39931](https://arxiv.org/html/2610.39931v1), [arXiv:2610.29545](https://arxiv.org/html/2610.29545)
