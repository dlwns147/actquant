# Research review 1223-0345 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-23 03:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1223-0345 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## D1 (direction)
- next: Finish E-0190 stages 3 and 4. In parallel derive a per-head finite-width cost under RSR from accumulated error after the actual output normalization, gate and projection. Compare against raw accumulated read error, then generate one frozen allocation if stage 3 warrants it.
- why: RSR recovered about two thirds of state-error accuracy loss, but its widths still come from HX1017. The missing result is a benchmark-free model that values an additional bit correctly. Prior evidence shows that large raw errors can have little downstream effect and that short and late KL can misorder generation.
- evidence: E-0187 r51 and r55: stopping later writes saves 1422 and 630 tokens. E-0188 stage1 H3: parallel oracle near zero. E-0187 r31: 2-bit replay prediction 1.81 versus 0.94 measured. E-0190 r8: RSR beats matched FLIP by 1025 tokens. E-0190 r16: 89.6 versus 83.8 accuracy, +5.8 [3.5,8.2]. E-0190 r23: late KL misorders three separated pairs. E-0189 r10: Eq.8 DP 67.5 versus GGA+PW with 3 bit 18.1.
- test: Replay actual RSR writes at all legal widths on disjoint calibration histories. Compare the two prices on held-out equal-byte exchanges where they disagree, including cross-head cancellation and 2-bit live parity. Freeze one DP plan and compare with DB7+RSR and HX1017+RSR in free generation if the stage-3 rule calls for a cost attempt.; cost: Reuse the current replay implementation and 24 histories. Target at most 1-2 GPU-hours for the initial diagnostic, subject to a throughput smoke, then about 2-3 GPU-hours for one 634-item arm using stored comparators. Stage 4 continues independently.
- decide: If stage 3 adopts DB7+RSR, prioritize KV and the joint budget comparison. Otherwise advance the output-space price only if it improves held-out exchange ranking over raw error and survives the additivity check. If the prices agree, use the simpler model. If both fail, identify the failed assumption before generation. Require a prospective accuracy win over DB7+RSR and fresh confirmation before claiming allocation progress.

### D1: the reviewer's whole analysis (read it all before choosing)

#### Recommendation

**Finish E-0190 stages 3 and 4, and use the next six hours to derive and test a state-width cost under read-shaped rounding (RSR).** The most promising idea is to price the error that survives the recurrent update **and reaches the head’s normalized, gated output**. Compare that price directly with accumulated raw read error before spending another full generation run.

RSR is the strongest advance of the last three days. It recovers roughly two thirds of the measured state-quantization accuracy loss at unchanged per-request state storage. The remaining question is whether the same mechanism can tell us **which heads deserve another bit**. That is the missing link between a successful codec and the user's requested mixed-precision model.

Keep the joint KV experiment running. It answers a consequential budget question independently of the width-model work. Hold the individual layer swaps, further rounding variants and a large joint optimizer.

#### The cheapest decisive test

Use E-0190's existing calibration histories and replay machinery. Keep the W4 model, KV3, queue, RSR table and rounding rule fixed.

1. **Measure actual width responses.** Replay each head at the legal widths 2/3/4/6/8, with each width feeding its own rounded state into subsequent writes. Include sustained histories beyond 1,024 writes on a small subset. Check the replay against the live implementation, especially at 2 bits.
2. **Derive two competing prices from the same trajectories.** The simple rival is accumulated squared read error. The proposed price measures how much of that error changes the signal delivered to the residual stream after normalization, gating and the head's output projection.
3. **Test their disagreement before allocating.** On held-out calibration histories, compare the predicted and directly observed change in layer output for whole equal-byte exchanges where the two prices disagree. Check whether the ordering survives different histories and whether errors from different heads cancel. Use this to reject unsupported assumptions cheaply.
4. **Freeze one allocation and generate.** If stage 3 establishes that widths still matter, or remains unresolved, take the better-supported cost into one byte-constrained allocation. Compare against DB7+RSR and HX1017+RSR on the existing 634-item panel as development evidence. A subsequent fresh paired verdict is required before claiming a general allocation gain.

The mathematical starting point is straightforward. Let \(o_{ht}\) be the exact read of head \(h\), \(e_{ht}(b)\) its accumulated read error at width \(b\), \(f_{ht}\) the actual normalization and gate with the common input held fixed, and \(P_h\) the corresponding output-projection block. Estimate

\[
C_h(b)=
\mathbb E_t\left\|
P_h\left[f_{ht}(o_{ht}+e_{ht}(b))-f_{ht}(o_{ht})\right]
\right\|_2^2.
\]

Optimize the sum of these costs subject to actual storage bytes. The sum assumes that cross-head terms are small enough to preserve allocation decisions. That assumption is testable using the projected error vectors from the same replay.

There is a specific reason to try this. With negligible normalization epsilon, a positive rescaling of a read leaves its RMS-normalized direction unchanged. Raw squared error can consequently assign a large price to a largely invisible change. The gate and output projection can also make equal angular errors unequal in consequence. At 2 bits, evaluating the finite difference directly avoids relying on a small-error approximation.

This is a hypothesis about **relative width value**. It makes no claim that residual-stream error universally predicts reasoning accuracy. If the two prices produce essentially the same allocation, use the simpler one. If neither ranks held-out exchanges reliably, stop before generation and investigate the failed assumption.

#### What changed in six hours

#### The last review's first direction worked

The delayed intervention established that substantial damage remains reversible well into a long response.

| E-0187 intervention | Evidence |
|---|---:|
| Stop subsequent state quantization immediately after the solved grid | 1,422 fewer tokens to close [1,091, 1,743] |
| Stop it after another 4,096 tokens of unresolved reasoning | 630 fewer tokens [458, 798] |
| Late intervention, fraction closing within the remaining horizon | 75.4% → 95.2% |
| Additional effect of replacing the stored state at the late intervention | 166 tokens [−38, 369] |
| Additional effect of replacing KV history | 43 tokens [−133, 213] |

Sources are `experiments/E-0187/log.md`, r51 at 21:48 and r55–r58 at 22:18, and `results/step6b.json`, `results/step6c.json`.

This is strong causal evidence for continuing state-write error on these Zebra continuations. The late test uses 128 prefixes from 63 items, restricted to examples still open at the intervention. It cannot establish that KV is generally unimportant, particularly under KV2.

#### The second direction remains partly unanswered

The previous choice also called for isolating gain loss from residual error in generation. That intervention was never completed.

Instead, E-0187 tested whether error from repeatedly rounding old content could be separated from error in new increments. The components cancelled heavily, with cancellation statistics of 0.62 on separate grids and 0.85 on the common grid. The nearest held-grid construction produced 1.57 times HX read error, and the stochastic construction produced approximately 3,929 times. Dropping that construction was justified. It did not establish which component of read error causes the generation loss (`E-0187/log.md`, r60–r61, 22:58).

The subsequent work supplied a more useful intervention. RSR and its sign-broken control FLIP have closely matched accumulated state-error energies, 1.284 and 1.276 times HX, while their read errors differ by approximately twofold. RSR shortens reasoning by 1,025 tokens relative to FLIP [760, 1,308]. This directly supports the importance of error direction (`E-0190/plan.md`, amended stage 1, `log.md`, r8 at 00:39).

I would leave the original gain-only generation experiment deferred. The proposed output-space width comparison now addresses the consequential part of that uncertainty at considerably lower cost.

#### The first convincing method gain arrived

E-0190 stage 2 reports the following paired results at 16,384 generated tokens.

| State method | MATH | ZebraLogic | Pooled |
|---|---:|---:|---:|
| HX1017 + quad | 70.5% | 85.9% | 83.8% |
| HX1017 + quad + RSR | 86.4% | 90.1% | **89.6%** |
| FP32 decode-state reference | 83.0% | 94.0% | 92.4% |

RSR gained **5.8 points [3.5, 8.2]**, reduced cap hits from 14.5% to 8.5%, and shortened generation by 1,353 tokens. Finished-but-wrong answers barely changed. Both tasks improved individually (`E-0190/results/s2.json`, r16, 01:55).

This is substantially stronger evidence than a better reconstruction score. It also gives the width-model research a working codec to build upon.

Three qualifications matter. The panel contains 88 MATH and 546 Zebra items, with one seed per item. HX1017 carries accuracy-informed allocation structure. The 3.5 MB shared RSR table and encoder throughput still need accounting under `CHARTER.md` §1.1, G-97. The FP32 reference also starts from HX-quantized prefill.

#### The published baseline question was answered

E-0189 found that adding a 3-bit option to GGA+PW reduced pooled accuracy from 25.4% to 18.1% at 7 MB. Removing the forced FP16 reserve and using the Eq. 8 DP with 3 bits achieved 67.5%. The allocation constraint is the major source of the loss. The missing width explains little of it (`E-0189/log.md`, r10, 01:45).

That makes DB7+RSR the appropriate simple allocation rival. A method that beats only the published reserve policy would leave much of the user's question unanswered.

#### Why progress accelerated, and where it could stall again

Over the preceding three days, the project repeatedly learned that the quantity easiest to measure can disagree with the outcome that matters.

- **December 20–21.** Existing widths plus dither made substantial gains, while width models and selectors struggled. E-0184 then showed that interventions on particular layers could recover closing, alongside a distinct answer-format failure under aggressive bit starvation. Restoring all layers sometimes recovered less closing than restoring a subset (`E-0184/log.md`, December 21, 12:21–12:32). This undermines an uncomplicated additive interpretation of restoration effects.
- **December 21–22.** E-0185 established that a small set of future-read directions carries much of the consequential error. E-0188 showed that predicted directions recover useful signal, but financing a correction sidecar by reducing head widths cost more than the correction returned (`E-0185/log.md`, r51–r54, `E-0188/results/stage1.json`, `stage2.json`).
- **December 22.** Q9 reduced short-window forced KL by about 2.4 times yet scored 82.0% against HX's 83.8%, with 3.3 points more cap hits. The attempted width-response validation also failed specifically at 2 bits, where predicted Q9/HX ratios of 1.81 and 2.37 disagreed with observed 0.94 and 1.20 (`E-0187/log.md`, r31 and r44).
- **December 23.** The late-KL forecast failed prospectively across the six E-0189 arms. Three statistically separated pairs were misordered, all involving quad rounding (`E-0190/log.md`, r23, 01:45). Extending the observation window alone did not repair the predictor.

The underlying bottleneck was **an incomplete account of what makes an error consequential**. The project had several useful ideas, including correction, rotation, delayed commitment and directional error control. Earlier tests often measured reconstruction at one point in the computation, then extrapolated to an allocation or generation decision without testing the intervening link.

RSR broke that pattern. The same directional insight that made dense correction attractive was used to choose legal rounding codes, avoiding the donor cost. The matched FLIP control isolated the directional contribution, and generation confirmed it.

The next risk is repeating the earlier extrapolation with a more sophisticated raw read-error table. E-0188 already gives a reason to examine this carefully. Its read-only H3 intervention found little gain from the component parallel to the read, while the oracle complement worked (`E-0188/log.md`, December 22, 04:54). E-0186 also found that a few heads dominated accumulated read energy without consistently explaining downstream harm (`E-0186/log.md`, r67, 21:15–21:30). These are reasons to test the output-space price, with the raw price as its strongest simple rival.

#### Comparison with the current course and outside alternatives

**The current course is mostly right.** Stage 3 directly asks whether a benchmark-free DP remains competitive under RSR. Keep its frozen three-point confidence-interval rule. At review time I found no scored `s3.json`. The six completed chunks reported in `E-0190/partner/p6.md` have 435 finishes for HXR versus 403 for DBR out of 478. That is enough to justify preparing the width test now. It cannot substitute for grading.

If the frozen rule adopts DB7+RSR, skip the additional state allocation generation run and move the priority to KV. If widths matter or remain unresolved, the proposed comparison makes the planned single cost-model attempt substantially more informative.

**The joint experiment should continue concurrently.** At 16,384 total tokens, the amended accounting gives 109.1 MB for FP16 state/KV2 against 124.4 MB for S7/KV3. At 6,000 tokens the order reverses, 61.2 versus 55.3 MB. The approximately 8,870-token crossover makes the FP16 control indispensable. The numerical FP16 path and KV rings have already been addressed in the plan (`E-0190/plan.md`, stage 4 amendment, `log.md`, r29–r32).

These cells establish a budget comparison and an interaction estimate. They cannot by themselves establish the best equal-memory mixed allocation. In particular, F2 leaves about 15.3 MB unspent at the longer declared length. If F2 is close to S7/KV3, using some of that slack for selected KV precision increases becomes a stronger challenger than another state-only improvement. The FP16 path currently emulates its storage numerically, so final deployment claims must wait for measured allocation.

The live literature reinforces both decisions. [Shin's joint KV and recurrent-state study](https://arxiv.org/abs/2611.38968) reports weak interaction in its setting and different limiting resources for retrieval and reasoning. That makes separable prices a credible baseline, while leaving their validity under W4, KV2 and long generated reasoning open.

**The strongest unmeasured alternative is Plane.** Its [published results](https://arxiv.org/abs/2612.02307) report 7.21-fold compression relative to dense FP32 state on Qwen3.5-4B at batch one, with small RULER and LongBench deficits. That is approximately the project's 7 MB operating point. It is a considerably more relevant challenger than another variant of the failed sidecar.

The cheapest observation that would change my priority is a faithful Plane implementation on the same W4/KV3 model, with a verified byte ledger, followed by a small paired Zebra generation screen against HXR. Use 8,192 tokens for this screen, report both closing and valid grids, and retain 16,384 for the actual verdict. If Plane matches RSR's closing and grid accuracy while offering a materially cheaper encoder, promote it ahead of further RSR refinement. Otherwise complete the width-model test first. I would avoid inferring its long-output performance from the published long-input scores.

#### Six-hour decision

The principal opportunity is to convert RSR's causal result into a price that makes a new allocation decision. That would advance the user's original goal even if the joint grid ultimately favours spending more memory on KV.

Keep the experiment small. A replay comparison that eliminates an unsupported price is useful progress. A single frozen allocation that beats the simple DP on generated accuracy would be much stronger progress. Neither requires another broad search over layer combinations.

## D2 (direction)
- next: Continue: score E-0190 stage 3 on its frozen 3-point rule and finish stage 4 (F2, F3, then R2 or RH2). On the idle RTX PRO 6000 pool, test read-shaped rounding on the attention KV keys offline (nearest vs E[qq^T]-weighted rank 8 vs sign-broken FLIP control, KIVI g128 2 bit, unchanged bytes). Start a width cost under RSR only if stage 3 gives HXR - DBR above 3 points, and check on CPU that its DP reproduces where HX1017 differs from DB7 before any generation. Measure RSR tok/s in the packed engine now.
- why: RSR recovered two thirds of the state loss at unchanged bytes, leaving 2.8 points on a 7 MB state inside a 124.4 MB footprint; KV3 to KV2 is 33.5 MB and a key's error is read through the same quadratic form, so the same principle on KV can move the joint deliverable more than further state work.
- evidence: E-0190/results.jsonl r16 (89.6 vs 83.8, +5.8 [3.5, 8.2]; exact 92.4; RSR - exact -2.8 [-4.9, -0.8]), r8 (HX - RSR +1,258 [970, 1,556]; FLIP - RSR +1,025 [760, 1,308]), r14 (BDR +1,827 at read error 0.934), r2 (RSR-Q 1.121 vs RSR-W 0.647), r23 (late KL wrong only on quad pairs); plan.md:124 (124.4 / 109.1 / 90.9 / 142.6 MB); partner/p6.md (finishes 378 / 403 / 435 of 478); log.md:27 (9.0 ms per step at 48 rows)
- test: Stage 4 F3 - F2 and S7/KV3 - R2 size the KV2 loss; then offline replay of the three key-rounding rules on recorded histories: read-shaped vs FLIP on attention-logit error and late KL to FP16 KV on the 18 long forced texts; if separated, one stage-1 harness arm (80 Zebra items x 3 seeds).; cost: Stage 3 and 4 already funded; KV offline replay about 1 GPU-h; harness arm about 1.5 GPU-h; tok/s measurement under 0.5 GPU-h; CPU check of the width cost minutes.
- decide: if KV2 loses 3 points or more to KV3 and read-shaped beats FLIP offline by CI then run the harness arm and make KV rounding part of the joint design; otherwise keep KV at KIVI and put the next effort on the stage 3 branch: above 3 points build the closed-loop width cost under RSR, below 3 points adopt DB7 + RSR and run STEP / PACE / LeapQuant on the 634 items.

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1223-0345

#### Recommendation

**Continue the current course: score stage 3, finish the stage 4 cells, and do not open a new state-side design until both are read. Add one measurement on the idle RTX PRO 6000 pool: carry read-shaped rounding to the attention KV cache, offline first.**

The last six hours produced the project's first own method that wins at equal bytes. RSR reaches 89.6 % against 83.8 % for HX1017 + quad on the 634 items, +5.8 [3.5, 8.2], with exact state at 92.4 % (`E-0190/results.jsonl` r16). The running steps are the right ones and I found no fact on file that invalidates them.

The KV addition follows from where the remaining headroom sits:

- **State side.** RSR is 2.8 points [0.8, 4.9] below exact at 7 MB. The whole compressed state is 7 MB of a 124.4 MB footprint at 16,384 tokens (`E-0190/plan.md:124`).
- **KV side.** Moving from 3-bit to 2-bit KV is worth 33.5 MB: S7/KV3 124.4 MB against S7/KV2 90.9 MB (`plan.md:124`). That is about five times the entire compressed state.
- **Same principle.** A key's rounding error is read as qᵀe, the same quadratic form in a read covariance that RSR minimises. Keys are written once, so there is no erase or decay to model and no cross-write build-up.

The joint deliverable D1 is judged at equal measured memory, so a rounding rule that lets KV2 behave like KV3 would move D1 more than any further state-side gain. Nobody has measured it here.

#### Cheapest decisive test for the KV alternative

1. **Size the prize from stage 4, at no extra cost.** F3 − F2 (FP16 state, KV3 against KV2) and S7/KV3 − R2 give the accuracy lost by dropping KV to 2 bit. These cells are already running or queued (r30–r32, then R2).
2. **Offline replay, about 1 GPU-h.** On recorded histories, at KIVI g128 2-bit with unchanged bytes, compare three key-rounding rules:
   - nearest;
   - read-shaped, weighted by the calibrated E[qqᵀ] per attention head at rank 8;
   - the sign-broken control (FLIP), which E-0190 showed is the control that isolates the directions.
   
   The readout is attention-logit error and late KL to FP16 KV on the 18 long forced texts.
3. **Behaviour, only if step 2 separates read-shaped from FLIP.** Run one arm through the stage-1 harness (80 Zebra items × 3 seeds, about 20 minutes wall on four GPUs), since read error alone has misordered arms before.

This does not conflict with "state first" (G-81) or the 12-23 instruction that the joint plan is the main goal: it uses idle GPUs and delays nothing on the state line.

#### What each outcome changes

- **Stage 3, HXR − DBR above 3 points.** The partner's preview makes this likely: 435 against 403 finishes of 478 on six chunks (`partner/p6.md`). Finishes are not graded accuracy, and the frozen rule waits for grading. If it holds, the width cost under RSR is the G-80 deliverable and worth about 6 points at 7 MB.
- **Stage 3, below 3 points.** DB7 + RSR is the benchmark-free state plan and the state line is essentially finished at 7 MB. Effort then moves to the joint cells and the published comparators.
- **Stage 4, KV2 loses 3 points or more to KV3 at fixed state.** The KV rounding prize is real; run the offline replay with priority.
- **Stage 4, KV2 about equal to KV3.** KV2 becomes the default, FP16 + KV2 (109.1 MB) undercuts S7/KV3, and the state question becomes what 18 MB of state compression buys at KV2 (R2 against F2).

#### If stage 3 triggers the width cost

Two facts on file should shape it before any design work, because every earlier price failed (E-0182, E-0183, E-0185 r40).

- **Lifetime weighting carries information that Eq. 8 lacks.** Rounding weighted by E[qqᵀ] alone gave read error 1.121 × HX; the Gramian with erase and decay gave 0.647 (r2). DB7 is a DP on Eq. 8, a one-step cost.
- **Read and KL measures failed across rounding types, not within one.** The late-KL forecast was wrong only on the three pairs involving the quad arm; it called the large DPM4/DB7 gap correctly (r23). A cost measured closed-loop under RSR for every head compares within one rounding type.

Before any generation, check on CPU whether a DP on the candidate cost moves bits where HX1017 differs from DB7. If it does not reproduce that structure, it will not close the gap. Then use the stage-1 harness on the new plan against HXR and DBR, and only then the 634 items.

#### Comparison

| Direction | What six hours could establish | My priority |
|---|---|---|
| Continue stages 3 and 4 as frozen | Whether a benchmark-free plan suffices under RSR; whether compressed state beats FP16 state + KV2 | Primary, already running |
| KV read-shaped rounding, offline | Whether the RSR principle transfers to the 94 % of bytes that are KV | Add now on the idle pool |
| Width cost under RSR | The G-80 model, about 6 points if the preview holds | Next, only if stage 3 says so |
| Harden the RSR claim | Published comparators, speed, second seed | Required before any "best" claim; see below |

#### Progress

#### Last six hours (21:45 to 03:45)

This was the fastest idea-to-verdict cycle in the three days.

- **21:51–22:2x, E-0187 step 6c.** Stopping quantization 4,096 tokens late still rescues: +630 tokens [458, 798], closed 75 → 95 % (`RESEARCH.md` Now). The failure is sustained by arriving error and stays reversible.
- **23:00–23:42, RSR proposed and gated offline.** Three blind idea answers replaced the PI's rotation question with rounding at fixed widths. Stage 0 passed: read error 0.647 × HX [0.612, 0.684].
- **00:39, stage 1.** RSR is 1,258 tokens [970, 1,556] shorter than HX and 1,025 [760, 1,308] shorter than FLIP at matched state error. It removes 88 % of the cost of later writes.
- **01:01, BDR control.** The published write-direction rule on this codec is 1,827 tokens longer than HX, despite read error of 0.934 × HX. Read error as a general predictor is refuted.
- **01:55, stage 2 WIN.** MATH +15.9 [6.8, 25.0], Zebra +4.2 [2.0, 6.6]; cap hits 14.5 → 8.5 %; length equal to exact.
- **02:16–03:35.** Stage 3 and stage 4 launched after two Codex consults.

#### What the last chosen direction established

- **D1 (late stop): answered.** See 6c above.
- **D2 (gain against noise split): not run as specified.** The log says it "needs new hook code" (`E-0187/log.md:195`), and E-0190 opened instead. That was a good trade. E-0190 r20 also bears on D2's hypothesis: BDR shrinks the accumulated state along itself by 2.1 points [1.8, 2.3] more than HX and is the arm that lengthens most, while RSR and FLIP shrink it by only 0.2 points. That is consistent with loss of stored content being the damaging property. It rests on one arm and is not a test.
- **Left open:** why RSR works in free generation. Offline, about 60 % of its gain over HX is cross-write cancellation, yet FLIP has more cancellation and no behavioural gain (`plan.md:71-73`). The clean statement is narrower: single-write error in the calibrated read directions is what reaches behaviour.

#### Over three days

On 12-20 the best result was an existing allocation plus an existing codec (the user's complaint, G-107). By 12-21 every own price had been rejected. On 12-22 the project found that the gap to exact is non-termination driven by arriving write error. On 12-23 it has a method built from that cause that recovers about two thirds of the gap at unchanged bytes.

#### Root cause of the earlier stall, and what fixed it

The stall was the missing fast link between an error measure and free-generation behaviour. The step-6b harness supplied it: a causal, free-generation answer in about 20 minutes. Two things then made ideas arrive faster:

- The idea round asked for a method attacking a measured cause (+1,422 tokens from later writes) and not for a cost.
- A matched control (FLIP) was built in from the first run.

Keep both habits. The KV test above reuses them.

#### Points that change the next steps

- **Speed is unmeasured and due.** The plan deferred speed until after stage 1 (`plan.md:29`); stages 1 and 2 have passed. RSR adds 9.0 ms per step at 48 rows, unoptimised (`log.md:27`). By my arithmetic the whole step budget at 6,000 tok/s with 48 rows is 8 ms. The inner loop is sequential over rows but independent per column, so one kernel should hold it; I have not verified that and G-97 requires the measured figure.
- **Published comparators.** STEP, PACE and LeapQuant have not run on these 634 items, so G-80 is not met as written (`RESEARCH.md` Now). LeapQuant targets 8-bit state per its abstract, so a 7 MB version is a deviation to state. GGA+PW at 25.4 % with forced FP16 heads may be a handicapped baseline at this budget; the E-0177 comparisons at 9.1 and 10.9 MB are the fairer frame for STEP and PACE.
- **RSR composes with any width plan.** The stage 3 contrast DBR − DBQ is the first check (25 more finishes of 478 in the preview). Showing it improves each published plan would be a stronger and simpler claim than one plan winning.
- **Stage 4 mixes two factors.** The F arms use unquantized prefill; the S7 arms carry HX-rounded prefill and RSR starts only at the first decode write (`plan.md:80, 120`). R2 − F2 therefore includes prefill rounding. The plan states this; keep it beside the verdict.
- **One seed, 88 MATH items.** The pooled win is 86 % Zebra. A second seed on the MATH chunk costs under 1 GPU-h.

#### Uncertainties

- I read logs, plans and result lines only; no raw rows on `/data-store1`.
- The 8 ms step budget and the kernel judgement are my estimates.
- I could not confirm from abstracts that no paper already does read-weighted rounding of KV at fixed bits. The nearest I opened:
  - HeadQ (2605.03562) stores a low-rank side code, so it adds bytes; it is withdrawn.
  - QuantWM (2609.26425) compensates along dominant query directions on video models; its abstract does not say whether it stores extra data.
  - NOVA-KV (2608.04074, already in `facts.md`) uses a query second-moment transform with VQ. I saw only a search snippet in this session.
  
  A full-text check of these three is needed before any novelty claim.
- 2612.11997 studies non-termination under weight compression only and reports that forcing an answer recovers a median 20 % of lost accuracy. It does not cover recurrent state, so the mechanism here stays distinct. I read its abstract only.
- The KV prize may be zero if stage 4 shows KV2 already matches KV3.

Sources:
- [How Compression Breaks Long Chain-of-Thought (arXiv 2612.11997)](https://arxiv.org/abs/2612.11997)
- [LeapQuant (arXiv 2609.38166)](https://arxiv.org/abs/2609.38166)
- [HeadQ (arXiv 2605.03562)](https://arxiv.org/abs/2605.03562)
- [QuantWM (arXiv 2609.26425)](https://arxiv.org/abs/2609.26425)
- [Spend Bits Where Queries Look (arXiv 2608.04074)](https://arxiv.org/abs/2608.04074)


## The researcher's choice
{"review": "process/review/1223-0345", "time": "2026-12-23 03:52", "chosen": "both", "why": "Both keep stages 3 and 4 as frozen and do not conflict. D1 (width cost under RSR, output-space price against raw accumulated read error) is the branch stage 3 triggers above 3 points or when unresolved; D2 (read-shaped rounding of KV keys at unchanged bytes) addresses the 94 % of the bytes that are KV. Order: stage 3 score, then D1 only if triggered with D2's CPU check first (does the DP move bits where HX1017 differs from DB7); D2 offline replay after F3 - F2 sizes the KV2 loss, full-text prior check of 2608.04074 / 2609.26425 / 2605.03562 before it.", "test": "Stage 3 HXR - DBR by the frozen 3-point rule, then F3 - F2 (KV2 loss at FP16 state): >= 3 points -> offline KV key rounding, read-shaped vs sign-broken FLIP vs nearest"}
