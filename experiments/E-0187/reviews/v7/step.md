# E-0187 step 6d: which part of the arriving error is it - old content re-rounded, or the increment kept badly? (plan for review, 2026-12-22)
Known: 6b, same text: later writes +1,422 [1,091, 1,743] tokens; error already stored does not lengthen. From ideas i4: CHURN (B) vs increment under-recorded (A); rival: read noise at decisions.
Against CHURN, from our own record (E-0184 09:17, emulator, nearest rounding, invalid as a copy of the codec): 85-88 % of elements keep their code at a write, and per-step nearest re-encoding is
nearly idempotent. In HX only the 2-bit heads carry quad dither (fresh phase each write); 3-bit and wider heads use nearest. So churn can only be large in the 2-bit heads unless the refitted scale moves.
## Split of one write (matrix O behind the 8-slot queue; Q = HX's own codec, same phase in both calls)
delta = -a beta k (k^T O) + (oldest queue item). e = Q(aO + delta) - (aO + delta) = e_con + e_inc, exactly:
e_con = Q(aO) - aO (nothing but decay happened); e_inc = [Q(aO + delta) - Q(aO)] - delta (what the codec does to the change).
## Stage M0: offline replay on the recorded kernel inputs (replay187.py; about 13 s per history; no generation)
New layouts, each with HX's queue, at every width: CON (O' = Q(aO) + delta), INC (O' = aO + Q(aO + delta) - Q(aO)), LAZY (codes held; decay goes into one scalar per head; only delta is rounded, stochastic,
unbiased; full re-encode when the scalar has halved or a code saturates), LAZYN (same, nearest: loses small increments), HOLDQ (LAZY's held grid, but every element re-encoded with quad: isolates the grid).
Outputs per head x width: read error against exact on the same inputs (rerr, all writes and writes >= 16), share of codes that change per write, share of elements with |delta| / spacing < 0.092,
re-encodes per 1,000 writes, share of writes where HX's fitted scale changes. Summary at HX1017's own widths, by width class, bootstrap over histories.
Rules (frozen): (1) LAZY / HX total read error at own widths: CI lo >= 1 -> this construction is dropped, whatever the cause. CI hi < 1 -> it may go to the engine, only after stage G. Else UNRESOLVED.
(2) If in the 2-bit heads CON's read error is < 1/3 of HX's and INC's >= 2/3, churn is not the main read error there. M0 alone does NOT confirm churn: read error and KL have not predicted length (Q9).
Scalar bytes (768 x 4 B) are charged; byte parity is required before any accuracy claim.
## Stage G: generation, step-6b harness (80 items x 3 seeds, HX text to the boundary, 8,192 more tokens)
Arms from the boundary, starting at HX's own state: ST and HX (existing rows), HXs (HX simulated by the hook: parity), CON, INC. All else as 6b; R and bootstrap as 6b.
Valid only if HXs - HX has CI inside +-470 (a third of 1,422). With D = HXs - ST:
- CHURN: CON - ST >= D/2 with CI lo > 0, and CON - INC CI lo > 0. -> write rule that leaves unchanged content alone.
- INCREMENT: INC - ST >= D/2 with CI lo > 0, and INC - CON CI lo > 0. -> the write must be kept better; LAZY is not the answer.
- BOTH if each is >= D/3 with CI lo > 0 and neither is larger by CI. Else UNRESOLVED. Kill of churn: CON - ST < D/3 and INC - ST >= 2D/3.
The parts need not add up (closed loop); no share is claimed from their sum.
## What follows
CHURN and LAZY alive -> engine LAZY at equal bytes, against HX, GGA+PW with 3 bit, and LeapQuant (2609.38166) shrunk to the budget. Otherwise the storage rule is dropped, and named so.
Nearest published: LeapQuant (whole state re-quantised every 16 tokens, recent writes buffered; bytes ~8 KiB per head do not fit 7 MB at 768 heads), LoReS 2611.01864 (SR on the full state each step),
2611.12127 (bf16, no split of stored / arriving / kind). Its loss and ours concern the same failure; the split is ours, the failure is not.
## Limits and cost
Zebra, one model, one plan. M0 ~0.3 GPU-h; G ~3 GPU-h if the hook runs near 6b speed (smoke on 1 item decides; profile first). Budget 40 -> 44.


## Ideas round i4 (blind authors' answers)

### decision
# E-0187 i4, decision angle: gap, hypothesis and one conditional idea

## 1. Evidence

**Published (opened today, arXiv HTML):**
- [2611.12127](https://arxiv.org/html/2611.12127v1), Table 1: bf16 round-to-nearest (RTN) state lengthens reasoning on five of six hybrids. Qwen3.5-9B: length ×1.265, caps 118→223, accuracy 85.6→70.8.
- Same paper, Table 3: stochastic rounding (SR) at the same width removes 0.87–1.05 of the excess, read as "mostly rounding bias, not missing resolution".
- Same paper, §8 / Table 5: SR on the slowest heads, which carry the largest forced KL, removes nothing. It tests no width below FP16 and does not locate the extra tokens relative to the solution.
- [2610.15139](https://arxiv.org/html/2610.15139v2): on INT4 with the scale taken from the FP state, SR **adds** 6.71 nats. The gap is 0.62 at INT8. Models: Qwen3.5-0.8B/2B, Mamba-2.
- [2611.01864](https://arxiv.org/html/2611.01864v1), Prop. 3: RTN errors of successive writes have cross terms; under SR they vanish in expectation, but fresh errors are larger. Table 6 at INT6: SR helps hybrids (Qwen-3.5 0.0039→0.0016) and hurts Mamba-2 (0.0270→0.0352). Fig. 3a: loss rises with how often the state is re-quantised.
- [2609.39185](https://arxiv.org/pdf/2609.39185) (Weyl thresholds) was not opened in this session; I rely on our reading in `experiments/E-0175/results/probes/p1.md:7-9`.

**Ours:**
- `question.md:62` (step 6b): HX 4,517 vs exact 3,577 tokens to `</think>`. Later writes +1,422 [1,091, 1,743]; stored error −485; KV +3. Closed: HX 88.8 %, ST 99.6 %.
- `question.md:56` (6a): the excess is repeats of cells already right, not wrong facts.
- `question.md:50`: Q9 halves forced KL yet is no shorter (5,755 vs 5,590 tokens).
- `question.md:15`: Q9/HX read error is 0.94 at 2-bit heads.
- `question.md:55`: all heads at 8 bit gives 90.7 vs 83.8 accuracy.
- `tried.md:32`: plain SR and Weyl at HX widths lose 5–11 pp to quad, with replay error about 3× nearest.
- `E-0175/results/probes/p1.md:9-11`: our 2-bit grid is {−3,−1,1,3}·s with s fitted from the block max. Quad subtracts a per-(element, step) phase on read.

## 2. Question, then gap

The question in `question.md` (deferred commit vs width) is answered on our units: inconclusive leaning loss, with forced KL blind to the failure (`question.md:38,50`). I work from the question in `facts.md:29`: which property of arriving error keeps the search going.

Why it matters: each answer names a different write-rule target.
- Bias → unbiased rounding is enough, and quad already has it.
- Per-write size → only bytes help.
- Injection rate independent of what was written → the rounding decision is wrong at equal bytes.

**Gap (papers that disagree).** SR cures "thinks longer" at bf16 (2611.12127) but harms at INT4 (2610.15139) and is mixed at INT6 (2611.01864). No paper says which property of the arriving error drives length. Our unbiased 2-bit codec still leaves +939 tokens and +7.1 pp caps (`question.md:50,62`).

**Possible gain.** The upper bound for any write rule is the ST arm: −1,422 tokens, closed 99.6 vs 88.8 %. In accuracy the bound is at most exact minus HX = 8.6 pp (92.4 vs 83.8). Scorer noise: the 6b design has a CI half-width of about 320 tokens at about 2.5 GPU-h; 634 items give about ±2.4 pp.

## 3. Hypothesis

**H-INNOV.** Length is driven by the innovation rate: the variance each write injects into every stored element, whether or not that element received content.

- A bf16 float grid is fixed. SR there moves an element with probability p equal to its true movement in grid steps, so innovation is Δ²p(1−p), near zero for an idle element.
- Our codec refits s and re-draws the phase at every write. Every element is re-rolled, at (2s)²/12 = s²/3 per step under quad. Plain SR on a moving grid gives a mean of 2s²/3; `tried.md:47` records the s²/3 figure and `p1.md:33` predicted the doubling.
- An item written at τ and read n tokens later carries n·s²/3·‖k‖² of noise unrelated to it. Marks such as "cell checked" expire, and the model re-checks (the 6a repeats).
- Standing error (ST) does not grow, so later marks stay legible.
- This reconciles the three papers: SR helps where the grid is static and hurts where it moves.
- Q9 re-rolls less often but 5.9× larger at each commit (`question.md:15`), so it is not expected to be shorter.

That the grid actually moves at most writes is my inference from `p1.md:9-11`; M0 below checks it.

**Strongest rival, H-READ.** Instantaneous noise at decision tokens (the read-error size) sets the choice to re-check. State memory plays no role.

**Second rival, H-BIAS.** Swallowed small writes, as in 2611.12127.

**Cheapest tests:**
- **CPU, existing texts (6a parser).** Measure the hazard of re-stating a correct cell as a function of tokens since its last statement, HX vs exact. H-INNOV predicts the HX/exact hazard ratio rises with age. H-READ predicts a flat ratio. A flat ratio kills mine.
- **GPU, 6b design, about 2.5 GPU-h.** Start from the ST state with exact writes plus injected error:
  - N1: fresh read-only noise of HX one-step size, not stored.
  - N2: constant offset of HX stationary size.
  - N3: stored innovations at HX rate.
  - N4: deadband swallowing, no noise.
  - Mine predicts N3 ≈ HX and N1 ≈ N2 ≈ ST.
  - Kill: N1 reproduces at least half of +1,422, or the CI of N3 − ST includes 0. N4 large supports H-BIAS.

## 4. Idea (conditional on the CPU test or N3): minimum-innovation unbiased write

**Decision taken wrongly.** Quad chooses, per element and step, the level nearest to y + fresh phase on a refitted grid. That minimises one-step error and ignores the change relative to what was stored.

**Right criterion.** Minimise E‖Ŝ_t − Ŝ_{t−1} − (true update)‖² subject to E[Ŝ_t | Ŝ_{t−1}] = aŜ_{t−1} + w. The constraint is the no-swallowing condition.

**Solution per element.** Hold the grid and move the previous code by ⌊δ + u⌋, where δ is the update in level spacings and u is an iid hash. Variance is (2s)²p(1−p), the minimum for an unbiased integer move.

**Holding the grid.** s comes from a power-of-two ladder and changes only when the block max leaves [s_max/2, s_max]. Only then is the block re-rolled.

**Cost.** Stores are unchanged: the ladder exponent sits in the existing scale field, so bytes are equal. Run time is one hash instead of quad's two and a plain decode. The step is up to 2× coarser than a fitted scale.

**Concrete case** (2-bit slow head, a = 0.999, y = 1, no write on the row): δ = −0.0005.
- Quad re-rolls: innovation s²/3.
- Mine moves one level with probability 0.0005: innovation 0.002 s², 167× less, same expectation.
- It beats quad element-wise whenever p < 0.092; above that it is up to 3× worse.

**Prediction.** Unknown. Measure first:
- **M0, replay on `out/rec`** (13 s per history, `question.md:19`): the share of (element, step) pairs with p < 0.092 on a held grid, and the share of steps where the ladder scale changes.
- **Then the 6b arm.** The incumbent is HX at 4,517 tokens; the bound is ST at about 3,095.

**Retire if** M0 gives a mean innovation at or above s²/3, or the 6b excess over ST is not cut by at least half.

**Controls if my cause is wrong:**
- Quad on the same held ladder isolates grid holding from re-rolling.
- RTN on the held grid has zero innovation but is biased.

**Nearest published.** SR and Weyl (2611.01864, 2609.39185) decide the rounding threshold on a grid refitted each step. This rule decides to keep the grid and the previous code, so the injected change is proportional to the true movement.

**Repeats `tried.md:10,32`** (plain SR, fixed dither). Different now: those ran on the per-step fitted scale, where every element re-rolls, and fixed dither was deterministic and so swallowed small writes. Whether that scale really moved at most steps is M0's first output; if it did not, this idea is the same method and is dropped.


### design
## 1. Evidence

The common decision is **how accurately to encode the historical state on each write** through head widths, rounding, or the interval between encodings. I would leave all three fixed and investigate what error the recurrence subsequently reads (`tried.md:10,32–35,48–50`, `user_words.md:153–154`).

- Huang et al. keep recent writes separately in FP8 and propagate them through the GDN transition. Adding PW-S8 to GGA@4 reduces mean generation length by 32.32% and 36.77% on Qwen3.5-4B and 9B across seven tasks. This establishes that maintaining recent information matters, leaving the mechanism of stopping unresolved. [Paper, abstract and §3](https://arxiv.org/pdf/2610.39931)
- Jiang removes scale-driven norm explosion with full-precision reference scales but recovers only 1.8 of 5.4 lost nats. Numerical stability alone is insufficient. [Paper, abstract](https://arxiv.org/pdf/2610.15139)
- Nazari et al. derive the disappearance of cross-write error terms in expectation under stochastic rounding for scalar decay without the delta correction. Their endpoint is state error and prediction quality. Our deployed quad already beats ordinary stochastic rounding by 10.4 points on MATH and 6.8 on Zebra (`tried.md:32`). [Proposition 3 and Table 6](https://arxiv.org/pdf/2611.01864)
- Lotfi et al. find that aggressive PTQ increases reconsideration at uncertain tokens. Their marker penalty shortens reasoning by 12–23%. This supplies a serious rival explanation, although changing sampling is outside our investigation. [Abstract and Table 1](https://arxiv.org/pdf/2606.00206)

Our Q9 reduces forced divergence from 0.0213 to 0.0089 at equal bytes, yet loses 1.7 accuracy points [−4.1, +0.6] against HX. Every observed Q9-only accuracy loss involves a cap (`question.md:15,38`).

The strongest evidence is the frozen solved-grid intervention. Continuing HX writes costs 1,422 tokens [1,091, 1,743] relative to exact updates from the identical corrupted state. Retaining the earlier corruption actually saves 485 tokens [205, 760]. KV history contributes approximately zero (`question.md:62`).

## 2. Question and gap

Replace the deferred-commit question with **does repeated disruption of the readout erase evidence that verification is complete, even when the accumulated state remains sufficient to recover the solution?**

The concrete failure is a trace that checks every clue successfully, then begins again from an empty grid. Across 546 Zebra texts, HX repeats 46 additional correct cells without appreciably increasing false statements. The effect survives requiring complete grid coverage (`E-0187/step6a_text.md:3–15`).

The answer changes the engineering objective.

| Cause | Quantity a subsequent codec should preserve |
|---|---|
| Large individual errors | Magnitude of each new readable residual |
| Changing readout | Temporal consistency of errors across successive reads |
| Accumulation | Propagated residual remaining after many transitions |
| Decision-local noise | Read fidelity specifically at reconsideration decisions |

**Potential gain.** Repairing only HX caps following a detected correct grid can recover at most 25/546 = **4.58 Zebra accuracy points** on these records, assuming every repaired case becomes correct. This is an exploratory ceiling. The broader exact-state advantage is 8.7 pooled points [6.3, 11.2]. The cheapest causal scorer resolves a 1,422-token effect with approximately ±326-token paired uncertainty and a 10.8-point closure effect with [6.7, 15.4] points of improvement (`step6a_text.md:9–10`, `question.md:50`, `results/step6b.json:33–42`). The attainable equal-byte gain and MATH transfer remain unknown.

## 3. Hypothesis and decisive measurement

**Hypothesis.** Verification requires a succession of mutually consistent reads. A standing distortion can remain compatible with that succession. Fresh write errors repeatedly change the direction of the distortion, causing another verification pass even when individual facts remain accessible.

The strongest rival is accumulated damage to progress information. ST allows its initial error to decay. Consequently, 6b does not distinguish recovery through decay from recovery through consistency. Neither does Q9, whose individual commits introduce approximately 5.9 times the error (`facts.md:21–30`).

### Intervention

Reuse the frozen 6b prefixes, seeds, sampler and 8,192-token horizon. Begin every diagnostic arm at the deployed HX boundary. Maintain two shadow states per head receiving identical current keys, values and gates from that arm.

\[
F_t=T_t(F_{t-1}),\qquad H_t=Q_{\rm HX}(T_t(H_{t-1})),
\qquad F_0=H_0.
\]

Use the complete deployed HX representation, including its queue. Define \(E_t=H_t-F_t\), the write innovation \(e_t=H_t-T_t(H_{t-1})\), and the readable error \(d_t=E_tq_t\), using the implementation’s actual read timing. Inject the following errors into the exact read before normalization. Keep both shadow updates unchanged.

| Intervention | Prediction and falsifier |
|---|---|
| Half amplitude, \(d_t/2\) | A monotone size account predicts shorter reasoning. Failure to shorten challenges that account. |
| Latest innovation only, \(e_tq_t\) | If this reproduces HX delay, long accumulation is unnecessary. |
| Latest innovation rescaled to \(\lVert d_t\rVert\) | If this remains substantially shorter than HX, accumulated direction or history matters beyond current magnitude. |
| Fixed direction, \(\lVert d_t\rVert u_h\), versus fresh direction, \(\lVert d_t\rVert u_{h,t}\) | Draw uniform unit vectors independently per head, once per sequence or once per token. Both arms match instantaneous magnitude and marginal direction law. The hypothesis predicts longer reasoning with refreshed directions. |

For zero innovations use zero injection and report their frequency. Verify zero injection reproduces ST and native injection reproduces HX before interpreting synthetic interventions. Record read norms, adjacent directional correlations, correct-cell repetitions, truncated length and closure. Bootstrap paired differences by item, retaining seeds together.

For the decision-local rival, replay existing solved continuations first. Identify positions where the exact sampler’s retained support contains both a published reconsideration marker and an alternative. In free generation, remove native read error only there using an exact shadow forward pass, versus the same number of randomly selected positions on matched replay traces as a preliminary control. Confirm any apparent effect with a prospective randomized control matched for expected intervention frequency. Keep sampling unchanged. Failure of selective protection to outperform random protection weakens this rival.

Start with one-item parity and timing, then the fixed-versus-refreshed contrast. The synthetic contrast establishes sensitivity to temporal correlation. Require the native innovation controls to connect it to HX. Retire the hypothesis if refreshing directions produces no appreciable delay at sufficient precision while accumulated native error restores the delay. An imprecise null remains unresolved.

These are diagnostic shadow computations, requiring additional state and arithmetic. Profile before funding further arms within the 64 GPU-hour limit (`CHARTER.md:115–123,135`).

## 4. Design decision

**Stop at the intervention.** No recorded result yet establishes that changing read direction causes the delay. A persistent correction buffer would consume bytes currently protecting recent writes, and its expected accuracy is unknown. The experiment determines whether such a representation deserves an equal-byte implementation and throughput test under `CHARTER.md:22–23`.

### outside
# E-0187 · arriving state error: increments lost vs old content re-rounded

**The quantity every attempt chooses (closed to me):** how many bits each GDN state head gets, plus the rounding rule applied when the whole state is re-encoded at each step. Still open (CHARTER.md:22-23, G-97): which information gets re-rounded, and when, at equal bytes.

## 1. Evidence

**Our records**
- 6b (question.md:62, facts.md:21-23): the text is forced up to the solved grid, then decoding runs free.
  - HX takes 4,517 tokens to `</think>`, exact takes 3,577.
  - Making the later writes exact (ST) cuts −1,422 [−1,091, −1,743] tokens and raises closure from 88.8 % to 99.6 %.
  - Error already stored at the boundary shortens the text (−485). KV history adds nothing (+3).
- Q9 halves forced KL but barely changes the 2-bit heads (error ratio 0.94; 3-bit 0.66, 4-bit 0.46). It is not shorter and caps more (question.md:15, :50).
- Making the 2-bit heads exact and making the wide heads exact push the closing probability in opposite directions (question.md:43).
- Setting all heads to 8 bit recovers most of the gap: 90.7 vs exact 92.4 (question.md:55).
- The extra text repeats cells that are already right: +46 per text, 2/3 of it after the grid is right (facts.md:20).

**Outside sources**
- *Numerical analysis.* Croci et al., [Stochastic rounding review](https://pmc.ncbi.nlm.nih.gov/articles/PMC8905452/), describes "stagnation": tiny updates smaller than half the spacing between representable numbers are lost, so "the information in the updates is lost" (§6.1). In their ODE/PDE tests, "the RN solution always stagnates close to the initial condition, while SR successfully captures the correct steady-state solution" (§8.5).
- *Digital signal processing.* The [deadband patent US4195350](https://patents.google.com/patent/US4195350) describes a recursive filter that rounds its own register every cycle. Small differences become "literally undetectable", so the register cannot "be changed to some new value".
- *Prior work on recurrent-state quantization.*
  - [arXiv 2610.15139](https://arxiv.org/abs/2610.15139): "a quantizer applied at each step sits inside the recurrence and its errors compound".
  - [arXiv 2611.01864](https://arxiv.org/abs/2611.01864) (LoReS): stochastic rounding "to limit error accumulation under repeated requantization".
  - In both, the whole state is re-quantized at every step. Neither separates two sources of error: rounding of the new increment, and re-rounding of old content that only decayed or was partly erased.

## 2. Question, then gap

Each HX step re-encodes Q(α·S·(I−βkkᵀ) + βvkᵀ). The error that keeps arriving therefore has two sources:
- **(A) the increment is under-recorded.** Stagnation or deadband, or with quad dither a low signal-to-noise ratio of the write against that step's noise.
- **(B) old content is churned.** Every element gets fresh rounding noise every step, even when no new information arrives: the readout of facts already stored keeps moving.

**What the project would do under each answer:**
- Under A, the target of the cost or codec is how well the write is kept along the read directions.
- Under B, the codec should stop re-rounding content that did not change.
- Under "size on 2-bit heads only", neither applies. Note that Q9 never tested this, since 2-bit heads were 0.94 under Q9.

The question in question.md asks whether deferral beats width. It cannot separate A from B: Q9 both defers the content re-rounding and sums nine increments before rounding them.

**Gap.** Of the error that keeps arriving, which part lengthens the text — lost increments or churned content — is unresolved. Nothing on record or in print separates them.
- **Upper bound on the gain:** the HX−ST difference of 1,422 tokens (6b). In free generation, exact minus HX is +8.6 pp accuracy and −7.1 pp caps (question.md:50).
- **Noise of the cheapest scorer:** the 6b 95 % CI half-width is about ±330 tokens on 240 rows (80 items × 3 seeds). Splits of about 25 % of the effect or more can therefore be resolved.

## 3. Hypothesis

**Best supported: B, content churn.** Rounding noise that arrives every step on elements that received no new information makes the readout of stored facts (the cells already verified) move. The model then re-checks them.
- Fits ST: with exact updates, no churn.
- Fits the fact that error stored at the boundary is harmless: it is a fixed offset, not a moving one.

**Strongest rival: A, increment under-recording.** The record "this cell was checked" is never written cleanly, so it is redone.
- Fits Q9: summing nine sub-step-size increments on 2-bit heads still falls below the 2-bit step, hence 0.94.

**Cheapest test, in two stages**

1. **CPU, on existing data.** Use the recorded per-head inputs and boundary states (out/rec, out/replay; r25–r31). For each write t and head h, take P_U, the projection onto the rank-8 read subspace (E-0185), and split the step error of HX:
   - e_inc = [Q(T(S)+w) − Q(T(S))] − w
   - e_con = Q(T(S)) − T(S)

   Report ‖P_U e_inc‖² and ‖P_U e_con‖² by width, together with the fraction of elements that get a non-zero increment.

2. **GPU, the 6b harness unchanged** (80 items × 3 seeds, forced to the solved grid), with two simulated arms after the boundary:
   - **CON:** S_t = Q(T(S_{t−1})) + w_t (content re-rounded, increment exact).
   - **INC:** S_t = T(S_{t−1}) + [Q(T(S_{t−1})+w_t) − Q(T(S_{t−1}))] (exact content, increment kept only as far as HX's codec keeps it).

   Cost is about that of 6b (4 L40S jobs of about 25 min).

**Kill condition for B:** CON lengthens by less than 1/3 of HX−ST (under about 470 tokens) while INC lengthens by 2/3 or more.

## 4. Idea

The gain is measured as an upper bound. Whether B holds is not yet tested, so the idea below goes ahead only if CON reproduces at least half of HX−ST.

**Name: Lazy-decay integer state (decay held in the scale; only increments are rounded).**

**Decision the incumbent gets wrong.** HX re-encodes every element every step. An element whose new write is about zero still receives fresh error that is uniform on ±Δ/2 under quad dither, with variance Δ²/12 per step. Here Δ is the quantization step.

**Rule**
- Store integer codes C, plus one fp32 scalar per head, c_t = ∏α. Decay only multiplies c_t, so the codes are never re-rounded because of it.
- Each step, compute u_t = β(v − Ŝk)kᵀ / (c_t·Δ) in fp32 from the dequantized state Ŝ.
- Update C ← C + SR(u_t), where SR is stochastic rounding using the existing hash.
- An element with u ≈ 0 then gets error ≈ 0: its error variance is Δ²·p(1−p) with p = |u|. Under HX it gets Δ²/12.
- Re-encode a head in full only when c_t has halved or a code saturates. For α ≈ 0.99 that is about once per 70 steps.

**Concrete case.** A cell that is already right and is not rewritten during the post-grid stretch, which is 2/3 of the excess (facts.md:20):
- HX gives it about 1,000 fresh draws of noise with variance Δ²/12.
- This rule gives it none until the next re-encode.

The distribution of p comes out of stage 1. If p is close to 0.5 almost everywhere, because the erase term is dense, the two rules converge and the idea is dropped.

**Cost**
- Bytes: 3,072 B of scale per sequence (768 heads × 4 B), funded from the PW queue as Q9 was (r9: equal bytes).
- Run time: an add plus SR per element instead of a full encode. The encode dominates the state kernel (r3: skipping it gave −47 %).
- tok/s must be measured on the packed engine next to HX (G-97).

**Predicted score**
- 6b length ≈ 4,517 − f × 1,422, where f is the CON share from stage 2. f is unknown.
- Free-generation accuracy: unknown. Incumbent HX: 83.8 (question.md:50).

**Retired if:** in the 6b design, the arm is not at least 470 tokens shorter than HX at equal bytes.

**Simplest control.** Keep the lazy-decay scale but keep re-encoding the whole state with quad dither. If that alone gives the same gain, the cause is how decay and scale are handled (the 2610.15139 line), not churn.

**Nearest published method:** [LoReS, 2611.01864](https://arxiv.org/abs/2611.01864). It applies SR to the whole state at each re-quantization. This rule rounds only the increment and never re-rounds content because of decay.

**Repeats from tried.md**
- **tried.md:49** ("deferred old-state transformation", not run). What is new: 6b now shows that the error arriving after the solved grid, not the error already stored, sets the length. The rule also never re-rounds for decay, rather than deferring it.
- **E-0175** (tried.md:32; plain SR rejected). There, SR re-rounded the whole state every step, so its noise fell on all content.

