# E-0187 plan v2 (after review v1 and ideas i1; amends plan.md)

Question: does deferred commit (re-quantise each GDN head's matrix only every p writes, intermediate writes kept exact and replayed at read)
reduce forced-window damage at equal measured bytes vs the deployed HX1017+quad (6,997,856 B), on ALL GDN heads, no layer list?

## Bytes (frozen, CPU, results/bytes187.json)
- D layout (PW queue kept, exact replay of the deployed recurrence minus intermediate matrix quantisations): 398 B per value head per pending
  write (k bf16 stored once per key head, g fp32, beta bf16, the rolled-out queue entry in slot format 264 B). D4 buffer 916,992 B/row.
- Q layout (ideas i1 outside, coordinator amendment 1: the PW-S8 queue re-purposed as the pending buffer): slot = k bf16 shared (128) + v fp8
  (128) + fp16 v-scale + g fp32 + beta bf16 = 264 B = one PW slot; 8 slots -> commit period 9, total exactly 6,997,856 B.
- Funded D4F: HX1017's own allocator (p73 greedy on p69 head costs) from HX1017, all 768 heads free, budget minus buffer: 305 heads moved, all
  layers, slack 0. WB (same allocator, no buffer) == HX1017 exactly -> WB collapses into HX.

## Stage 1 (forced, existing E-0185 T 40 + S 15 histories, t_b 1024, 256 writes, KL(EX || arm) per step, paired by history)
Arms: HX (R0, deployed), Z1 (codec-path control: torch re-encode every write), D4 unfunded (HX widths + D buffer; over budget, diagnostic),
Q9 (equal bytes, primary contest arm), Q1 (no queue, quantise every write: control separating "no propagated branches" from "fewer
encodes"), D4F funded (separate engine jobs, plan D4F, own EX and R0F).
Gates before output: G1 D p=1 rows bitwise = deployed (in-batch); G2 per-step parity vs an independent torch replay that skips only the
intermediate matrix quantisations (queue bytes, state, read) across queue rollover and commits; D p=1e9 = unquantised replay; latency of a
kernel-level replay variant (Triton microbenchmark) reported, +10 % limit for a deployment claim.
Per-head instrumentation (ideas i1 decision, amendment 2): per (layer, head) commit-residual energy and read error vs the in-batch EX state,
for later fitting of D_h(p) ~ e_h L_h / p on calibration histories and test on held-out ones (no extra arm now).
Pass (contest): arm - HX >= 0.004 nats/step with paired history-bootstrap 95 % CI > 0 in both strata, for funded D4F and for Q9; D4F - WB
collapses to D4F - HX. Readings: D4 unfunded fails -> injection-count account fails for this implementation; only D4F fails -> the follow-up
is a calibrated per-head replay-vs-width price; Q9 passes -> equal-byte deferred commit inside the queue bytes works (PACE / LeapQuant-like
period, but in the PW bytes and with quad dither).
Caveat: arms act from t_b only (as E-0185); D4F's coarser pre-window widths are not charged in the window KL (favours D4F).
Stage 2 (free generation vs HX1017+quad, GGA+PW, STEP, PACE on fresh items) only on the coordinator's order.
Not taken now: rolling checkpoint (ideas design; later variant); per-head period rule and phase control (ideas decision; after stage 1).
Budget: 24 GPU-h; stage 1 ~ 11 jobs x ~0.3 h + smokes on gs14 L40S.


## Ideas round i1 (blind authors' answers)

### decision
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


### design
## Evidence

The common decision is **how many bits to give each head’s repeatedly rewritten historical matrix**. HX1017 changes that allocation, quad changes rounding, and PW protects recent writes while still requantizing history every step. Hold the widths and rounding law fixed. Change which historical state persists between reads. (`tried.md:34–36,42`; `E-0185/results/prereg.md:6,13`)

- Pan et al., [LeapQuant, Tables 2–3](https://arxiv.org/pdf/2609.38166#page=9), already establish periodic commit. On Qwen3.5-9B, INT8 per-window quantization raises AIME 2026 accuracy from 7.1% to 82.4% and LiveCodeBench v6 from 9.2% to 60.6%. Their window-length ablation includes four compensator tokens. Neither comparison prices the buffer against mixed low-bit widths under our cap.
- [GGA+PW, §4.3, Table 1 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=9) reports Qwen3.5-4B seven-task averages of 50.92% for GGA@4 and 69.83% with PW-S8, using BF16 weights. PW stores eight FP8 vector pairs, repeatedly transforming and rounding their key-side factors. History still undergoes stepwise quantization.
- Our W4/K3/PW-S8 HX1017+quad occupies 6,997,856 bytes. On 40 capped MATH histories, removing a read-visible 3.2% of residual energy throughout 256 writes accounts for 87% of the measured divergence effect. First-write-only removal gives −0.0006 [−0.0023,+0.0007]. At matched energy, random correction is harmful. Two-bit heads exhibit median codec amplification 6.6 at perturbation 0.01, versus 1.0–1.5 at higher widths. (`E-0185/results/finding_exp1.md:3,7–10,20,31,88–91,115–118`; `E-0185/results.jsonl:46`)

## Gap

**Can delaying the historical checkpoint while preserving a rolling interval of uncommitted writes beat both immediate writeback and disjoint-window replay at equal bytes?**

LeapQuant establishes the value of skipping commits. PW establishes the value of keeping recent writes separate. Their evidence leaves open whether the newest writes should enter the checkpoint at every block boundary. That distinction matters when even a small newly introduced residual can be amplified by the next encoding.

Measured recoverable headroom against FP32 state on 350 development items is **+8.3 accuracy points [4.0,12.6]**, comprising MATH +4.5 [−1.5,10.5] and ZebraLogic +13.3 [8.0,18.7]. The absolute ceiling from recovering all 44 FP32-only wins while retaining all HX-only wins is 12.6 pooled points. The paired development comparison has roughly ±4.3 points uncertainty. Deferred-commit gain and its own paired noise remain unknown. (`E-0185/results.jsonl:44`; `question.md:6–7`)

## Hypothesis

Repeated encoding introduces damaging innovations before recent writes have undergone subsequent delta-rule corrections. Keeping those writes outside the checkpoint through a boundary lets their corrections occur before rounding. The strongest rival is that only the number of encodings matters, in which case disjoint windows should perform equally well or better because they permit longer periods.

Test overlapping and disjoint replay at identical period, widths, buffer reservation and dither sequence. Independently compare the longest feasible disjoint period. Reject the overlap explanation if retaining the tail produces no improvement over same-period disjoint replay on fresh paired generation. Fixed-text error alone cannot decide this because every tested write-time price misranked the measured plan exchanges. (`E-0185/results.jsonl:41`; `tried.md:36,43`)

## Idea — retain two writes across each checkpoint

Use all 768 heads. Replace PW-S8 with three persistent BF16 tuples \((k,v,a,b)\) per head. Each costs \(2(128+128+2)=516\) bytes. Three require 1,548 bytes versus PW’s 2,048 FP8 payload bytes before scales. Reserve the existing queue allocation throughout the comparison. Verify actual layout and peak allocation. ([GGA+PW, §5 and Appendix B.4](https://arxiv.org/pdf/2610.39931#page=17); `E-0185/results/finding_exp1.md:10`)

For state orientation \(K\times V\), replay

\[
F_i(S)=a_iS+b_i k_i(v_i-a_iS^\top k_i)^\top .
\]

Maintain checkpoint \(C\) and chronological pending tuples. Append the current tuple in registers. Decode \(C\) and replay all pending transitions in FP32 for the current read. Whenever four tuples are present, encode the intermediate matrix after the oldest two transitions using HX1017 widths and quad indexed by commit count. Retain the newest two tuples unchanged. Compute the current read before introducing that checkpoint’s rounding error. Initialize with an empty queue at the common decode boundary.

**Concrete decision.** In E-0185’s 256-write MATH window beginning at 1024, immediate writeback makes 256 historical encodings. Starting empty, this design makes 127. At write four it commits through write two, preserving writes three and four. Ordinary period-two LeapQuant commits through four. This directly changes when the measured repeated perturbation enters recurrence. (`E-0185/results/finding_exp1.md:7,20,31`)

The width-cost model to test is the realized per-head read error under this checkpoint recurrence at each candidate width, against immediate-writeback error at the same width. Replay preserves cross-write terms. Require correct prospective exchange ordering before using it for allocation. (`tried.md:24,27`; `CHARTER.md:14–23`)

**Cost and controls.** Steady state averages 3.5 transitions and 0.5 encodings per token per head. Fuse replay by value tiles without global temporary matrices. Compare HX1017+quad, period-two disjoint, period-four disjoint, and immediate encoding spending reclaimed queue bytes on width. Measure packed peak bytes and tok/s alongside every arm. The throughput target is 6,000 tok/s, feasibility unknown. (`CHARTER.md:22–27,95–98`)

This revisits the unrun eight-write fold (`tried.md:51`) with a rolling checkpoint that survives boundaries. It also differs from the failed rank-restricted ring by preserving full-dimensional history (`tried.md:13,39`).

**Prediction and retirement.** Incumbent development accuracy is 80.5% MATH and 78.7% ZebraLogic. Candidate accuracy is unknown. Lock all arms before fresh paired 16,384-token generation and score correctness, caps and finished errors separately. Retire if the candidate cannot beat the strongest equal-byte control or fails hardware qualification. (`E-0185/results.jsonl:44`; `CHARTER.md:87–98,116–122`)

### outside
**Answer for E-0187: deferred commit inside the existing PW-S8 bytes (outside angle)**

The question's bf16 buffer should lose to width at equal bytes. The same idea with the buffer stored in FP8, in the bytes PW-S8 already reserves, should beat it. Nothing has been run; every number below is either measured in our records or derived from a cited model.

**Quantity every attempt chooses (closed to this angle):** the per-head state width. What is still open is when the state is re-encoded and in what precision the pending writes wait.

## 1. Evidence

- **What the incumbent does.** HX1017 + quad + PW-S8 is 6,997,856 B (`E-0185/results/finding_exp1.md:3`). In the published PW ([arXiv 2610.39931 §4.3, Eqs. 16–19](https://arxiv.org/html/2610.39931v1)), the old state is propagated, the oldest of m=8 FP8 branches is folded in, and the result is re-quantized: "The old state is updated and quantized at every step." Each branch costs d_k+d_v+8 = 264 B, which is about 1.03 bit/value at m=8 (B.5, Eq. 26, `knowledge/literature/2610.39931.md:15`).
- **Where the damage sits (E-0185).** Removing the residual of each quad re-encode, at every write of a 256-write window, takes back almost all of the KL to the exact state. Arm F gives dKL 0.0205 [0.0176, 0.0239] against an R0 level of 0.0211. Removing it once is not enough: X_W − X_1 = +0.0183 (`finding_exp1.md:14,31`, and correction 3 at :140).
- **Headroom.** The exact-state arm EE beats HX by +8.3 pp [4.0, 12.6] on 350 MATH+Zebra items (`E-0185/results/dev_verdict.json:84-91`). No state codec can gain more than this.
- **Decay of the heads.** 272 heads have a < 0.9, 189 have 0.9–0.99, 110 have 0.99–0.999 and 197 have a ≥ 0.999 (`E-0141/results/probes/p1.md:62-65`).
- **Outside source: mixed-precision summation.** [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928):
  - Thm 5.2: the probabilistic error is bounded by √(2 ln(2/δ)) · √(Σ_k u_k² s_k²), where s_k is each rounded intermediate and u_k its precision.
  - Remark 5.4: "the aim should be to minimize the absolute values of the intermediate quantities [times their precision]."
  - The blocked/FABsum family ([Blanchard, Higham, Mary 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780); I saw it only through search snippets, the PDF did not open) cuts the error constant roughly n/b times by rounding the large accumulator only once per block.

## 2. Gap

Every published state codec (PW, GGA, STEP, Weyl) rounds the largest quantity, the whole state S at precision u_state, once per token. In the Thm 5.2 sum that is N terms of u_state²‖S‖². The pending writes are small and are rounded only once.

The open question is whether the per-step re-rounding count, rather than the width, carries the HX→EE gap. If it does, a commit schedule recovers part of the +8.3 pp at zero extra bytes. E-0185 shows the damage comes from per-write residuals, but it never varied the number of re-encodes.

- Upper bound: +8.3 pp, from the EE arm.
- Cheapest scorer: E-0185's window dKL, with CI half-width about ±0.003 on 40 histories.

## 3. Hypothesis

**The derivation.** Under subtractive (quad) dither, each re-encode error is independent of the state, which is the independence assumption of the summation model. Commit every p steps, keep the writes in between exact, and average the read over the commit phase. The read error variance then becomes Δ²/(p(1−a²)) instead of Δ²/(1−a²): a factor of p, for any decay a.

**Cost per head (128×128 state, 16,384 values; p = 8).**

| Buffer | Bytes per step | Width it costs | Variance factor bought | Same bytes spent on width |
|---|---|---|---|---|
| bf16 k, v, a, b (the question's design) | 516 B | +2.0 b | 8× | 4^2 = 16× |
| FP8 log in the PW-S8 slot (proposed) | 264 B, already paid | +0 b | 8× | — |

So the question as posed predicts no. The FP8 log predicts about +1.5 bit-equivalent, since 4^1.5 = 8.

**Prediction.** At fixed HX1017 widths, KL(EX‖arm) in the T window falls about p-fold.

| p | dKL vs R0 (0.0211 × (1 − 1/p)) |
|---|---|
| 2 | ≈0.0105 |
| 4 | ≈0.016 |
| 8 | ≈0.018 |

**Rival explanation.** Static content error: damage comes from content rounded coarsely once and then read many times. Then the number of re-encodes does not matter and the gain is about 1×.

**Cheapest test.** Replay the 40 capped T histories with E-0185's readout (one GPU job on existing code paths). Arms: p ∈ {1, 2, 4, 8}, with the FP8 log at fixed widths.

**What kills the hypothesis.** If dKL(p=8) < 0.0105 (less than a 2× variance cut, against a predicted 8×), the hypothesis is dead.

## 4. Idea: deferred-commit log in the PW-S8 bytes (FABsum rule)

**Decision the incumbent gets wrong.** PW re-quantizes the old state at every step (p = 1) and stores propagated branches p_{j,t} = A_t p_{j,t−1}. Those branches are also re-rounded each step.

**Rule.**
- Store each write unpropagated: k_j in FP8, v_j in FP8, plus fp16 scales and fp16 a_j, β_j. That is 128+128+4+4 = 264 B, the same as a PW branch, because fp16 scales replace FP32 and free the 4 B needed for a_j and β_j.
- **Read:** propagate the query backwards, q̃ = A_{t0+1}ᵀ⋯A_tᵀ q, where A_j = a_j(I − β_j k_j k_jᵀ). Each step is O(2d), so up to 8 steps is a few hundred FLOPs per head. Then o = Ô_{t0}ᵀ q̃ + Σ_j v_j(stuff), with the branch terms built in the same backward pass.
- **Commit every m = 8 writes:** dequantize, apply the 8 rank-1 transitions and the 8 writes, then quad-encode once.
- Stagger the commit phase by head (head h commits when t ≡ h mod 8) so the load per step stays flat. This is standard load levelling from operations.

**Bytes.** Exactly 6,997,856 B, the same as the incumbent. No width moves, so the closed quantity is untouched.

**Run-time cost.** Re-encodes drop 8×. Rank-1 work per 8 tokens is about the same as PW. The read adds about 2·d·8 FLOPs per head. Report measured tok/s next to the unchanged codec, as G-97 requires.

**Concrete case.** Take a G2 head (layers 10–14, the largest share, `finding_exp1.md:35`) at 2 bits with a ≥ 0.999.
- PW-S8 commits at every write: 8 independent residuals of Δ²/12 each per 8 tokens, and each lives for about 1,000 steps.
- The proposal commits once per 8 tokens: 1 residual per 8 tokens.
- The log entries are rounded once, at a scale of one write, which is far smaller than ‖S‖ (Remark 5.4).

**Predicted score.**
- KL level: dKL ≈ 0.018 (from the derivation above), against 0 for the incumbent.
- Accuracy: unknown. Run the KL test first. The ceiling is +8.3 pp.

**What retires it.**
- The kill condition of §3, or
- no accuracy gain over HX1017+quad on the 350 dev items at equal bytes.

**Control.** Use the same unpropagated FP8 log with p = 1 (commit every step; same bytes and same format). If that arm gets the gain, the cause is that the branches are no longer re-rounded, not the fewer state re-encodes.

**Nearest published method.** [GGA+PW, 2610.39931 §4.3](https://arxiv.org/html/2610.39931v1) decides the same queue and bytes, but re-quantizes the state every step and propagates branches. This idea re-quantizes once per m writes and replays the transitions at read.

**Overlap with `tried.md:51`.** This is close to B1, "R1 whole-queue fold (re-encode once per 8 writes)". B1 was not run; it was set aside on a forecast of 60% MATH against HX1017's 66.24%. What is different now:
1. E-0185 has since measured that the per-write re-encode residual carries about 97% of the window KL (F = 0.0205 of 0.0211).
2. The buffer precision now follows a derived rule (the FP8 log in the PW slot, zero added bytes) instead of a bf16 buffer.
3. A KL-level kill test runs before any accuracy job.

**Sources:**
- [Hallman & Ipsen, arXiv 2203.15928](https://ar5iv.labs.arxiv.org/html/2203.15928)
- [Blanchard, Higham, Mary, SIAM J. Sci. Comput. 2020](https://epubs.siam.org/doi/pdf/10.1137/19M1257780) (search result only)
- [GGA+PW, arXiv 2610.39931](https://arxiv.org/html/2610.39931v1)

