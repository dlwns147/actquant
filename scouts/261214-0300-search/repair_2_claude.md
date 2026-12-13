## K1

- **title:** Dropped as posed: a uniform 16-bit recurrent-state step before KV enters 2-bit is dominated on the E-0118 probe by a mixed fp32-head state plan at fewer state bytes
- **root_question:** At a per-sequence cap, should the allocator spend a uniform 16-bit state step (fp16 RTN, fp16 SR or bf16 SR) before KV 3→2, or keep a few state heads at fp32 and compress the rest? Round 2 of the gate accepted the decision as valuable. The new probe E-0118 p2/p3 now measures the stronger alternative.
- **contribution:** If revived and won, the ladder gets a 16-bit state step. As it stands, a measured eligible recipe already beats the 16-bit step (below), so no new field-level claim remains. The surviving alternative is the fp32-head plan, which is E-0118's own recipe and not mine to claim.
- **source_type:** bridge (our observation × published accounts). Sources are as in the earlier candidate; the new decisive source is E-0118 p2 and p3.
- **source:**
  - E-0118 p3 (120 MATH-train items × 3 seeds, unreviewed probe): plain fp16 state for all 768 heads, with the PW queue (ALL16, 26.79 MB), scores 73.6 at 128 MB and 75.3 at 160 MB.
    - ALL16 − PK is +3.6 (SE 2.3) at 128 MB and −0.6 (SE 2.4) at 160 MB.
    - ALL16 − S20 is −5.8 at 128 MB and −5.6 at 160 MB (SE 2.1-2.2).
    - ALL16 − S30 is −5.3 and −7.8 at the same caps.
    - Without it, the 16-bit step would still look untested.
  - E-0118 p2: S20 and S30 (20 and 30 MB state; 19 of 768 heads at fp32 for S20) beat PK by +5.0 to +26.4 and +7.2 to +18.9 across 80-160 MB (SE 2.2-3.2). They use fewer state bytes than ALL16.
  - StateTier §5.2 (arXiv:2612.07603): fp16 running state −2.1±0.8 vs fp32 on Qwen3.5-9B MATH-500 (rounding mode unstated).
  - arXiv:2611.12127: SR recovers a bf16 RTN loss of 14.8 points, but at bf16, not fp16.
- **first_pass:** Stage-1 entry 1 → stage-2 gap → repair 1 → this repair. Round 2 of the gate left three blocking points: LS is infeasible at the new caps, the non-inferiority clause lets a rival pass, and the shipped recipe can differ from the winner.
- **thesis:** D1 / D-094. The question of how state bytes are shaped (uniform width vs a few full-precision heads) at each cap survives; the 16-bit step does not.
- **hypothesis:** None remains for the uniform 16-bit step. A projection bound closes it: SR can recover at most the fp16-vs-fp32 loss, about 2 points on 9B MATH-500 (StateTier; a projection to 4B). The measured ALL16 − S20 gap is 5.6-5.8 points at 128 and 160 MB. So even full recovery leaves about 3.5 points below S20, though the interval is wide (SE about 2.1).
- **rival:** The mixed fp32-head plan S20/S30 at fewer state bytes. It is eligible, measured, and already beats the 16-bit arm.
- **estimand:** None proposed. The cheapest revival test is below.
- **poc:** Revival test only, and only if the E-0118 audit confirms the probe. Run ALL16-SR (fp16 with lowbias32 SR) on the same 120 items × 3 seeds at 128 and 160 MB, with the same runner as p3. That is about 4.7M tokens per cap at 1,431 tok/s ≈ 0.9 GPU-h per cap, so about 1.8 GPU-h in total (average length of 13K is a projection; at 16K it is 1.1 GPU-h per cap). No new build beyond the SR write.
- **win_kill:** Revival rule only. If ALL16-SR − S20 has a lower bound > −2 points at both caps, reopen the contest against S20/S30 and PK, with the corrections below. Otherwise the 16-bit step is retired for 8-16K MATH at 128-160 MB on Qwen3.5-4B. An interval across −2 is inconclusive and means no reopening.
- **secondary:** The SR-vs-RTN read at 16 bits. The row-0 defect and the 1-of-20 smoke divergence in the fp32-head shadow path (cause unfound) must be cleared first.
- **arithmetic:**
  - **Cost of the full contest as repaired.** From E-0118 tok/s (PK 2,681, SPK 1,375, S20 1,137, S30 1,038, ALL16 1,431) and 556 items × 3 seeds × ~13K tokens (about 21.7M tokens per arm-cap, a projection):
    - PK 2.2, SPK 4.4, S20 5.3, S30 5.8 and ALL16 4.2 GPU-h, which is about 22 GPU-h per cap.
    - Three caps cost about 66 GPU-h at 3 seeds, which is over the 64 GPU-h cap.
    - At 2 seeds the cost is about 44 GPU-h, and about 53 GPU-h with SR arms and smokes, which is attainable.
    - Correction to the earlier candidate: its 45 GPU-h used 0.6 GPU-h per arm-cap-seed, but E-0118's measured rates are 1.5-3.3× slower.
  - **LS is infeasible at the new caps.**
    - The gate's arithmetic is correct: KV3 at 16,384 tokens is 109.05 MB, so static KV3 does not fit 105 MB or 125 MB, and KV3 + 16-bit + conv is 135.4 MB.
    - The contest therefore needs per-cap ledger-feasible arms (the E-0118 harness gives 80, 96, 128 and 160 MB).
    - Eviction (SnapKV-D) must then be a common component of all arms, not PK-only. I could not verify from the records that S20/S30 share it.
  - **Borrowed effects:** StateTier −2.1 (9B, MATH-500, 16K cap); SR +14.8 (9B, bf16 RTN baseline, 32K cap); E-0118 SEs (120 train items, projected to the 556 verdict items at SE of about 1.0-1.2).

**Counterexample test on the dropped design.**
- If ALL16-SR matched S20 at both caps, a recipe tie would ship the cheapest-engineering arm only if that arm itself met +0.04 over PK with its own interval. At 160 MB, ALL16 − PK is −0.6, so it would not qualify.
- If the probe's shadow-path defect explains some of S20's lead, the revival test would show ALL16-SR near S20.
- An interval crossing the margin is reported as inconclusive.

**What I could not verify:**
- The rounding mode of ALL16 and of E-0100's bf16 arm.
- Whether the E-0118 plans were chosen on the same 120 items they were scored on.
- Whether S20/S30 share the SnapKV-D fallback.
- E-0118 is unreviewed.

**New question, not valued here:** S20/S30 pick fp32 heads with a knapsack, and the repo rule D-003 treats knapsack as a baseline only. A calibration-free rule that keeps the slowest-decay heads at fp32 (E-0074: weight-only time constants rank heads like the empirical ones at rho .95; E-0072: which heads get precision matters more than average width) is a candidate method against the S20/S30 baseline at matched bytes. It is a head-selection variant of an earlier question, so the gates must value it afresh.

```repair
repair:
- {id: "K1", answers: ["LS infeasible at 105 / 125 MB (KV3 alone is 109.05 MB) -> accepted; contest arms must be ledger-feasible per cap, eviction common to all arms; not re-run because the contest is dropped", "non-inferiority to C-GGA does not prove a 16-bit step -> accepted; the clause is removed, and a recipe ships only on its own measured gain and cost, with causes secondary", "winner and shipped recipe can differ -> accepted; the shipped recipe must itself meet +0.04 over PK with simultaneous intervals", "54 vs 108 combinations and the 64 GPU-h cap -> recomputed from E-0118 tok/s: about 66 GPU-h at 3 seeds, about 53 GPU-h at 2 seeds (projection)", "uniform 16-bit step vs mixed fp32-head plan -> E-0118 p3 measures ALL16 below S20 by 5.6-5.8 points at 128 and 160 MB with fewer bytes for S20"], changed: "No new method. The 16-bit-step contest is closed on the E-0118 probe. A 1.8 GPU-h SR-on-ALL16 test is kept as the revival check. A calibration-free slow-heads-fp32 rule is flagged as a new question.", dropped: "The uniform 16-bit state step is dominated by a measured eligible recipe (S20/S30, fp32 heads + low-bit rest at fewer state bytes). The remaining possible gain from SR is bounded near 2 points (StateTier fp16 loss, 9B, a projection), against a measured gap of 5.6-5.8 (probe unreviewed, SE 2.1). Revive if the 120-item ALL16-SR test shows ALL16-SR − S20 lower bound > -2 at both 128 and 160 MB, or if the E-0118 audit shows the S20/S30 lead is a path defect. Strongest surviving alternative: S20/S30 vs PK at 80-160 MB, which E-0118 already runs; what rules out my K1 is the p3 comparison above."}
```

```searches
searches: []
refs: []
papers: []
```

No new searches this round; the repair added no new component beyond the E-0118 observations and the StateTier table already read.
