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

## K2

- title: "Does a zero-byte decay edit (κ=2) change which recipe wins at one reserved peak?"
- root_question: "With κ=2 available to every arm, does the winning allocation at a fixed reserved per-sequence peak move toward a compressed state (K3S5 or KV4+GGA+PW), or stay with KV bits?"
- contribution: "If the optimum moves, hybrid servers should report κ with the codec and spend bytes on KV instead of state precision. If κ2 simply rescues every arm equally, κ is a length control applied to all baselines and the state/KV split stays as measured. The half-life bound (2611.38968 Prop. 1) becomes a secondary read."
- source_type: "lit-lit (2611.38968 Prop. 1 vs its §7.2) bridged to our observation"
- source:
  - 2611.40077 Forget Faster is what makes κ=2 zero-byte and roughly free on fp hybrids (-11.7 to -18.6% thinking, no detected loss on held-out MATH-500). Without it κ would cost accuracy and the contest would be unfair.
  - E-0108 (0.19 gap) and E-0096 p5 (+0.017 nats/token for GGA+PW over fp32 state) are the damage κ must close.
  - 2611.38968 §7.2 (half-life per-layer rho -0.08/+0.13) and E-0082 explain why the cause is uncertain. They are secondary.
  - E-0074 plays no part in the repaired test.
- first_pass: "stage-2 gap K2, rewritten so the method contest is primary (both gates said the cause was a rival's reading)."
- thesis: "D1; contest between allocations with decay editing available to all."
- hypothesis:
  - κ2 shortens the number of tokens over which a compressed state's error can influence the output. Prediction: κ2 narrows the K3S5 gap to KV3+fp32 by at least half on 8-16K.
  - A rival raises every arm equally: capped runs finish earlier under κ2, so KV2+fp32 and progressive KV also gain, and the winner does not change.
- rival:
  - Gate counterexample: a −0.1 correct-logit perturbation at fp32 target probabilities 0.84 vs 0.92 gives excess NLL 0.0167 vs 0.0084, a 0.50 ratio, with the codec perturbation unchanged. Teacher-forced NLL under κ2 can therefore halve without any attenuation of propagation.
  - Repair: the first-step cause test uses per-token KL to the same-κ fp32 reference on matched recurrence inputs, not NLL. Matched inputs means each codec arm is teacher-forced on the fp32 trace generated under the same κ, plus the cross case (κ2 trace scored under κ1).
  - Relative-scale derivation (gate): with per-head relative scales, error and state magnitude both scale with 1/(1-α), so the bound predicts no change in relative error. Pre-register that this arm tests attenuation of consequence, not of relative error. A null is then "κ does not shorten the horizon over which codec error matters at this scale", not "the bound is wrong".
  - Equal-byte rivals under κ2: KV2+fp32+κ2 and fp32+progressive KV+κ2, sized to K3S5+κ2's measured bytes. If they land within 0.02 of K3S5+κ2, the WIN does not fire.
- estimand: "Paired accuracy difference at 8-16K, K3S5+κ2 minus the best of {KV2+fp32+κ2, fp32+progressive KV+κ2, KV3+fp32+κ2 where it fits the cap}, with all arms at the same measured peak. Secondary: KL attenuation ratio on matched inputs."
- poc:
  - Same units and cost class as K1 plus κ factor. Arms: K1 arms 1-3 and 4 each at κ=1 and κ=2 (κ applied to all GDN decays as published, untuned), plus KV4+GGA+PW+κ2 (the gate's 151.7 MB vs KV3+fp32 159.4 MB ideal-payload comparison).
  - Secondary cause test: 60 fp32 reference traces (9-15K tokens, non-verdict MATH train items) per κ, KL ratio on matched inputs (<1 A100-h).
  - Cost: ~12-16 A100-h total; below 64 GPU-h. Run K1 first and reuse its arms; K2 adds κ2 only.
  - Smoke test the κ edit on one item first.
- win_kill:
  - WIN: K3S5+κ2 (or KV4+GGA+PW+κ2) beats the best equal-byte κ2 arm by ≥ +0.04 on 8-16K (95% lower bound > 0) with no RULER-hard loss (≥ -0.02) and no <8K loss. D1 then ships the κ2-compressed state and spends the freed bytes on KV.
  - KILL: an equal-byte KV arm under κ2 is within 0.02 of it or better. κ2 becomes a length control applied to every baseline, and the K1 recipe choice stands. Scope: Qwen3.5-4B, one decay multiplier, GGA+PW 5.78 b.
  - Inconclusive: an interval crossing +0.04 and 0.02.
  - A third recipe: if κ2 helps K1's late switch (arm 4 at κ2 beats arm 4 at κ1 by ≥ +0.03 while the static arms gain less), the combined switch+κ2 recipe ships.
  - The cause (KL ratio) never enters WIN. It only labels why a win or loss occurred.
- arithmetic: "Bytes as K1 (derived, unverified; κ adds 0 bytes). KV4+GGA+PW+κ2 ≈ 151.7 MB and KV3+fp32 ≈ 159.4 MB are the gate's ideal-payload numbers and are used only to name the comparison; match arms by measured peak within 2%. Borrowed effects: κ2 shortens thinking by 11.7-18.6% (2611.40077, Qwen3.5 fp, held-out MATH-500); +0.017 nats/token (E-0096 p5, 4 traces). Gap 0.19 (E-0108)."

```repair
repair:
- {id: "K1", answers: ["constant hazard satisfies WIN (A=.917 with a 6.5K continuation) -> WIN no longer contains A or any cause clause; the contest selects the recipe and the survival model is a secondary read", "6000-token switch differs from the binding point -> L is set from measured reserved bytes (about 11K on my derivation), not 6K", "(a) and (b) both select 'fp32 until the reservation binds' -> the contest makes the late switch compete with static K3S5, static KV2+fp32 and fp32+progressive KV, so the choice is not given by the answer to the cause", "KV2+fp32 and PM-KVQ-style progressive KV never run -> arms 2, 3 and 5 added at equal reserved peak", "packed conversion and queue cost missing -> the PW queue and a conversion buffer are priced in the cap and one encode per layer is measured on engine98", "text trajectory cannot be undone by a state upgrade (carrier) -> cause claims dropped from WIN; reverse-switch and sham arms kept only as a secondary read", "E-0108 unit rows missing from the packet -> use joint108_math7.md / joint108_zebra.md bins; eligible count to be taken before launch"], changed: "A method contest at one measured reserved per-sequence peak between a reservation-derived late state switch and the strongest static and KV-schedule recipes, replacing the causal timing test. Shipping rules per outcome (win, KV arm wins, tie on throughput, combined, inconclusive).", dropped: ""}
- {id: "K2", answers: ["teacher-forced NLL ratio can halve from the reference distribution alone -> cause test uses KL to the same-κ fp32 reference on matched recurrence inputs; the gate's .50 ratio example no longer satisfies it", "WIN omitted KV4+GGA+PW+κ2 vs KV3+fp32 -> both are arms at matched measured bytes", "equal-byte rival KV2+fp32+κ2 and progressive KV+κ2 missing -> added; WIN is beating the best of them, not non-inferiority to KV4+fp32+κ2", "bound under relative-scale codecs predicts no relative-error change -> derivation stated in advance and the KL test reads as attenuation of consequence only", "cause is a rival's reading -> cause demoted to a secondary label; adoption rests on step-2 generation at equal bytes", "unit records missing -> reuse K1 units and arms; K2 adds only the κ factor"], changed: "Method contest with decay editing available to every arm; the half-life bound is a secondary KL read on matched inputs. Run only after K1 so the arms are shared.", dropped: ""}
```

```searches
searches:
- {query: "none: the repair adds no new component beyond arms already in the map (PM-KVQ 2505.18610, StateTier 2612.07603, Forget Faster 2611.40077, LeapQuant 2609.38166) and the gate packet; I did not run new searches and did not re-check anything newer than 2026-12-13", where: "-", hits: [], open: "The gate's literature (ReplaySSM 2610.13778 within 2 points of fp32 with an NVFP4 checkpoint and FP16/FP8 recurrence; DAMP 2608.27513 precision fitted to decay) is cited as the gate reported it and was not re-read by me"}
refs: []
papers: []
```

**Not verified:**
- The byte estimates (derived from E-0100 and a note in the observations, not measured).
- The number of eligible 8-16K items.
- The 0.03 paired SE.
- Gate-quoted figures (StateTier, the 151.7/159.4 MB comparison, ReplaySSM, DAMP).
