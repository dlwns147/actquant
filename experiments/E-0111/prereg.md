# E-0111 — method contest: reservation-derived late state switch (fp32 -> GGA+PW) vs the strongest static and KV-schedule recipes at one per-sequence peak (adopted K1, batch 261213-0356-joint-search)

- Suite: v1 (CHARTER 3b). Deviations: accuracy arms run on the vLLM fake-quant runner (D-088, codec-exact values); the per-sequence
  reservation and every charged byte (prompt KV, codec buffers, PW queue, conversion workspace) come from packed measurements on the
  engine (engine98x) as the accept_if requires.
- Gates: Codex REJECT/strong, Claude REJECT/moderate on the last repair; adopted under the kit's accept_if rule: Claude wrote an accept_if,
  Codex corrected it, Claude CONFIRMED the corrected text (scouts/261213-0356-joint-search/confirm_1_claude.md). The accept_if below is carried
  verbatim and overrides any conflicting rule in the candidate section.
- Prior evidence: E-0110 (bounded PARK check, not same-runner): late switch beats static K3S5 at equal memory by +0.041 / +0.060 / +0.085
  at 100 / 125 / 150 MB; same-runner rerun in progress (E-0110 exec_2).

## accept_if (verbatim, confirmed by both gates)
Keep the five existing arms, units, endpoints and GPU-hour cap. Before scoring, use the planned packed measurements to fix one per-sequence reservation for the MATH contest, charge prompt KV, codec buffers and conversion workspace against it, and derive both schedules from it. Apply the same accounting at each RULER input length with a common reservation for that length. Use PM-KVQ's eligible progressive, block-allocation and calibration components in the progressive KV comparator. An arm 4 or arm 5 WIN requires at least +0.04 on MATH 8–16K over the best of arms 1–3, an item-paired 95% lower bound above zero accounting for the comparator selection, and both original −0.02 guardrails against the best static arm. If both qualify, ship arm 5 only if its paired 95% lower bound against arm 4 is above zero. Otherwise ship arm 4 if it qualifies, or arm 5 if it alone qualifies. If neither qualifies, retain the best eligible incumbent among arms 1–3. Retire each tested switch policy only when its 95% upper bound against the best incumbent is below +0.04. Report any remaining policy as unresolved with its upper bound. Scope the decision to the tested per-sequence reservation regime.

## Candidate (author repair, round 1, verbatim)
## K1

- title: "Which recipe wins at one reserved per-sequence peak on 8-16K outputs: a late-switch state schedule (fp32, then GGA+PW at the byte-binding token), static K3S5, static KV2+fp32, or fp32 state with progressive KV?"
- root_question: "Under a fixed reserved per-sequence byte cap (16K tokens, hybrid, W4), does running the recurrent state in fp32 until the reservation binds and only then compressing it beat the best static cell and the best KV-side schedule, without hurting short outputs or long inputs?"
- contribution: "A hybrid server that reserves memory per sequence should ship exactly one of four recipes: the late state switch, static K3S5, static KV2+fp32, or fp32 state with PM-KVQ-style progressive KV. A win for the switch makes bytes move from state to KV over generation time a design axis. A loss retires state schedules for D1 and leaves only KV schedules. This replaces my earlier causal question (early error persists, constant hazard, or damage at the end). That question is now a secondary read."
- source_type: "bridge (our observation x a paper's account) + lit-open"
- source:
  - E-0108 (12-13) is the deficit. K3S5 holds 0.94-0.96 below 8K and falls to 0.66 at 8-16K, against 0.85 for KV4+fp32. Losses are caps. Removing it would leave no deficit for a schedule to repair.
  - 2612.07603 StateTier (9B MATH-500) shows BF16 running state costs -11.1 points while INT8 resting copies cost -0.6. It supports "the running state is the fragile copy" and is why the switch is designed around the running state. Without it the design has no mechanism.
  - 2611.38968 Prop. 1 and §7.1 give the constant-hazard account (error saturates). It is the secondary read, not part of WIN.
  - E-0078 (progressive KV4->KV2 beats static KV2 by +0.108 at equal peak) and PM-KVQ 2505.18610 are the KV-side schedule comparator. Without them the contest would omit the strongest eligible incumbent.
  - 2609.38166 LeapQuant and E-0082 (the KV-carried tail is ~0 at GGA widths) carry no weight in the new test. I removed the carry-forward claim.
- first_pass: "stage-1 entry 1, re-posed as a method contest. Changed because both gates rejected the causal framing."
- thesis: "D1 (joint KV x state allocation by length) and D3 (packed-engine measurement). The test needs the time axis of the state codec, which no prior arm has."
- hypothesis:
  - Mechanism: repeated rounding of the running state is the damage source (StateTier, LeapQuant) and tokens are generated under rounding at some hazard rate. A state that is fp32 for the first L tokens makes no rounding errors there.
  - The reservation is set by the peak max_t[KV(t)+state(t)]. With KV3 that peak is reached by two moments, t=L (KV3(L)+fp32 state) and t=16K (KV3(16K)+GGA+PW state). Setting L so the two are equal, about 11K on my derived byte estimates, gives the largest fp32 window that fits the cap.
  - Prediction: the late switch beats static K3S5 on 8-16K items whose generated length exceeds L, because it spends the same peak on uncompressed tokens. Against KV2+fp32 and fp32+progressive KV the outcome is open.
  - Hazard and the time-shape of damage are not in WIN.
- rival:
  - Strongest eligible recipes at the same reserved peak (about 135 MB at the 16K cap, to be measured): static K3S5, static KV2+fp32 (~133 MB), and fp32 state with PM-KVQ-style progressive KV (E-0078 form, KV4->KV3->KV2 sized to the same peak). The gates required each of these, and my first design never ran KV2+fp32 or progressive KV.
  - Counterexample the old WIN allowed: under a constant hazard h with 6.5K untreated tokens, the 6K switch gave A=0.917 and every drift clause passed. The new WIN has no clause on A. Under a constant hazard the late switch still wins over K3S5, as it should, because it compresses fewer tokens at the same peak. The recipe is then selected by the contest, not by the cause.
  - Counterexample under which the WIN excludes the late switch: KV2+fp32 (or fp32+progressive KV) lands within 0.02 of it or better, because KV loss at 2 bits is smaller than the state's long-run loss at this peak. Then the switch does not ship.
- estimand: "Paired accuracy difference, late switch minus the best of {static K3S5, static KV2+fp32, fp32+progressive KV}, on Suite v1 MATH items with A0 output 8-16K, at one measured reserved peak (within 2% of bytes). Secondary: the same difference on items <8K, on RULER-hard 8-32K, and on ZebraLogic by A0 length."
- poc:
  - Units: Suite v1 MATH items from E-0108 (short200 + e90 + new200, exact eligible counts unverified; count the 8-16K bin from joint108_math7.md before launch) and ZebraLogic. 2 sampled continuations per item (SEED_BASE+idx+k). RULER-hard 8K/16K/32K at 50 instances per task and length.
  - Arms (all W4 awqclipstd; fake quantization at the packed codec's exact values, D-088):
    1. static K3S5
    2. static KV2+fp32
    3. fp32 state + progressive KV (4->3->2 bits sized to the cap)
    4. KV3 + late switch fp32->GGA+PW at L (reservation-derived, ~11K)
    5. combined: progressive KV + late switch, sized to the same cap
  - Secondary mechanism arms on the 8-16K bin only: S5->fp32 reverse switch, and a one-time encode/decode sham at L.
  - Bytes: all arms priced as peak bytes per sequence, including the PW queue and a conversion buffer, then confirmed once on engine98 with the packed codec (one encode per GDN layer at the switch; at 4.8 ms/layer that is roughly 0.1 s per sequence).
  - Scorer: finalize87 for MATH, the ZebraLogic grader, string match for RULER; cap 16,384.
  - Precision: paired SE of one arm difference is about 0.03 on 150-200 items x 2 samples (projection from E-0108's 0.19 gap and the 0.013 interval on KV4 vs KV3; unverified).
  - Cost: 5 arms x ~300 item-samples x ~12K tokens ≈ 18M tokens ≈ 6-10 A100-h; the secondary arms add ~3 A100-h. Well under 64 GPU-h. Smoke test the step-triggered codec hook on one item first.
- win_kill:
  - WIN (late switch ships): arm 4 beats the best of arms 1-3 by ≥ +0.04 on 8-16K with the 95% lower bound > 0. Items <8K lose no more than 0.02. RULER-hard is within 0.02 of the best static arm at every length. Then D1 adopts "fp32 state until the reservation binds, then GGA+PW", and the matched-memory contest moves to engine98.
  - KILL: any of arms 2, 3 or 1 is within 0.02 of arm 4 or better, with an interval excluding +0.04. Ship that arm. State schedules retire for D1 under per-sequence reservation, scope: Qwen3.5-4B, W4, 16K cap, KV 2-4 bits, GGA+PW 5.78 b.
  - Third recipe: if arm 5 beats both arm 4 and arm 3 by ≥ +0.03, the two schedules are additive and the joint schedule ships.
  - Cheaper qualified recipe: if arm 4 is within 0.02 of the best arm and its measured packed throughput is higher or equal, it ships on cost. If its throughput is lower (fp32 state reads, queue), the static arm ships.
  - Inconclusive: an interval crossing both +0.04 and 0.02. Report it as such. Do not rerun arms; add items only if the PI approves.
  - Secondary read, not used for shipping: exposure-matched survival. Fit a per-item hazard on arms 1 and the fp32 arm, within A0-length bins. Compare the observed S5->fp32 and fp32->S5 losses to the hazard prediction. Residuals separate accumulated damage from constant exposure.
- arithmetic:
  - Derived, unverified byte estimates (E-0100 bf16 state 25 MB implies fp32 ≈ 50 MB; "state = KV4 at 4.9K tokens" implies KV4 ≈ 10.2 KB/token and KV3 ≈ 7.7 KB/token):

    | Arm | Reserved peak at 16K |
    |---|---|
    | K3S5 | ≈ 135 MB |
    | KV2 + fp32 | ≈ 133 MB |
    | KV3 + fp32 | ≈ 176 MB |
    | KV4 + fp32 | ≈ 217 MB |

  - Switch point: KV3(L)+50 = 135 gives L ≈ 11K. The earlier 6K was not the binding point. Gate figures (about 10.2K) differ slightly; use measured bytes from engine98 to set L before launch.
  - Borrowed effects:
    - the 0.19 gap (E-0108, MATH 8-16K, KV4+fp32 0.85 vs K3S5 0.66, KV4 vs KV3 unresolved at +0.013 [-0.022, +0.048]);
    - -11.1 points (StateTier, Qwen3.5-9B MATH-500, BF16 running state);
    - +0.108 (E-0078, progressive KV, n=120, one seed).



## Revision 2 (PI, 12-13 09:4x; answers review_1, the single blocking issue D: precision)
- Measured precision (probe the review asked for): E-0110 same-runner rows (96 seqs, whole-prompt prefill, 271 items with A0 output >= 4K,
  one seed): LS - K3S5 pooled 95% half-widths 0.044 / 0.048 / 0.048 at 100 / 125 / 150 MB => paired SE ~0.024 at n = 271 single-seed.
- Design change to reach a projected selection-aware 95% half-width < 0.04 (SE < 0.0204): (1) more independent items: MATH Levels 3-5 test
  items not used by E-0087..E-0110 (pool 2,642, E-0097 prep97 rules) plus ZebraLogic grid-mode puzzles not used so far, screened by one A0
  (bf16 KV, fp32 state) generation to keep items whose A0 output is 4K-16K (target >= 600 eligible items; MATH and Zebra reported apart
  and pooled); (2) two seeds per item averaged within item before resampling whole items (as the review proposed); (3) a locked
  difficulty adjustment: covariate = the item's A0 correctness and A0 output length from the independent screening run (CUPED-style
  regression coefficient fixed on the first 25 % of items, applied to the rest; unadjusted estimate reported beside it). Incumbent
  selection is recomputed inside every bootstrap draw.
- Arms 3 and 5 (PM-KVQ-style progressive KV + fp32 state): implement PM-KVQ's block-wise allocation and its calibration (2505.18610
  §4.2-4.3: per-block bit schedule with positional-interpolation calibration on the calibration split) before their production rows
  count; rows produced with the uniform stand-in are reported as a labelled deviation, not as PM-KVQ.
- Nothing else changes: arms, reservation (results/reservation.json), endpoints, the accept_if (binding), RULER guardrail, GPU-h cap.

## Revision 3 (PI, 12-13 10:4x; answers review_2: precision for the BINDING MATH 8-16K contrast)
- Probe on E-0110 same-runner rows (one seed, LS vs K3S5, MATH items by A0 output): MATH 8-16K n = 37, per-item SD of the paired difference
  0.486 (125 MB) / 0.559 (150 MB) => one-seed SE 0.080 / 0.092; SE < 0.0204 needs ~570-750 independent MATH 8-16K items with one seed, and
  ~355-470 with two seeds averaged within item (assumes the two seeds' within-item correlation measured in E-0111's own first 25 % of
  items; the projection is recomputed there and stated before the remaining items run). MATH 4-16K needs ~380-400 (one seed).
- Units for the binding decision: MATH Levels 3-5 items (test split first, then train split if the test pool runs short; never items used
  by E-0087..E-0110; no calibration use) with A0 output 8,192-16,383 tokens, target >= 470 eligible, two seeds; screening by one A0 run of
  the whole pool (MATH test L3-5 2,642 + train L3-5 as needed). ZebraLogic and MATH 4-8K stay as reported secondaries; RULER-hard stays the
  long-input guardrail.
- If after screening the eligible MATH 8-16K count cannot reach the projected n for SE < 0.0204 within the GPU-h cap, the contest is NOT run
  as registered: the report says so with the reachable half-width (no change of the binding unit, which the accept_if fixes).

## Revision 4 (PI, 12-13 11:4x; last design review per kit round cap; answers review_3)
- Eligible MATH 8-16K items found by the whole-pool A0 screen: 556 (test split, exclusions applied; exec_3).
- Precision changes, nothing else: (1) THREE seeds per item (k = 0, 1, 2), averaged within item; (2) the difficulty adjustment coefficient
  is fit on the independent A0 screening run's outcomes (correctness and output length of the same items under A0, a different arm and
  run), not on a 25 % split, so all 556 items are evaluation items; (3) the selection-aware bound is computed by whole-item bootstrap with
  the incumbent (best of the accept_if's comparison set) re-selected in every draw, adjusted and unadjusted both reported.
- Projection from review_3's own numbers: per-item SD 0.486-0.559 (one seed), within-item seed correlation ~0.25 => three-seed variance
  factor (1 + 2 x 0.25) / 3 = 0.50 => SD 0.34-0.40 => SE 0.0146-0.0168 at n = 556 => two-sided 95% half-width 0.029-0.033 before any
  adjustment gain, below the 0.04 the accept_if decision needs. Re-computed from the measured seed correlation after the first two seeds
  finish and stated in the report before seed 3 is scored.
- The accept_if stays binding and verbatim; arms, units (MATH 8-16K binding; ZebraLogic, MATH 4-8K, RULER-hard secondary / guardrail),
  reservation, endpoints and GPU-h cap unchanged.
