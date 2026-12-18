## K1

- **title:** Radial-bias allocation: price each head's width by the part of its exact-codec rounding error that is aligned with its own state over time, not by gradient-weighted squared error.

- **root_question:** At equal GGA+PW state bytes on W4/K3 Qwen3.5-4B, should per-head widths come from the radial bias of each head's exact-codec error (error projected on the head's own state, low-passed over 512 tokens, read through its queries) rather than from GGA's Eq. 8 or PACE's retained-error ranking? Adopt the radial rule only if its DP plan gains at least 5 MATH-dev points over Eq. 8-DP with a positive lower bound. It must also not trail the PACE-ranked DP or the best stored equal-byte plan by more than 2 points, and must lose nothing at 9.1 MB.

- **contribution:**
  - If it wins: a gradient-free, benchmark-free state allocator, computed from one fp32 capture plus an offline codec simulation, beats the published gradient rule at equal bytes. GGA, PACE and STEP users would rank heads by the state-aligned (magnitude-biasing) error component, not by error energy or decay.
  - If a valid contest rules out +5: retire state-aligned rounding bias as an allocation criterion for per-step re-encoded integer state with PW at 4–5 b/value. Bias would remain a codec-design argument only (Lost in Rounding, 2610.15709).

- **source_type:** bridge (our observation × a paper's account)

- **source:**
  - (1) Observations line 2, E-0155 p2: P69HG7 is farther from fp32 than P138C (2–8K 5.22 vs 4.28; 8–16K 6.63 vs 4.85 e-3), yet scores 53.5 vs 27.9 % at equal bytes. Without it there is no measured equal-byte case where error energy and accuracy disagree.
  - (2) Observations line 62, E-0050: DIR (share of lost or reversed updates, no lifetime or readout) allocated worse than GGA (.050 vs .190). Without it nothing forces the readout and lifetime filter, and the cost could repeat DIR.
  - (3) arXiv:2611.12127: same-width stochastic rounding restores Qwen3.5-9B from 70.8 to 87.6 %, caps 223 → 113. Without it the premise that bias, not resolution, drives cap hits in this family rests only on the Nemotron report.
  - (4) arXiv:2610.39931 Algorithm 1 (fetched today): the old state is re-encoded at every step, after decay, erase and the merge of the oldest queue entry. That is why the cost must come from exact codec simulation and not from a fixed-grid formula. Without it the stage-2 closed form would stand, and the attack shows it does not hold.
  - Dropped as decoration: the classical dead-band bound and arXiv:2608.15914 now serve only as secondary predictions; arXiv:2609.04098 is folded into the exact simulation.

- **first_pass:** Stage-1 entry 1 / stage-2 K1. The attack changed three things:
  - The score is now a radial projection, so persistent zero-mean noise cannot carry it.
  - The fixed-point formula is out; the cost comes from exact codec simulation on captured per-head inputs.
  - The table cost is re-derived as an offline head-kernel simulation, with a full-replay check on the nominated exchange.

- **thesis:** New: is the accuracy cost of low-bit recurrent state set by error that systematically inflates or deflates the state's own content (stale content kept, small writes absorbed), rather than by error energy?

- **hypothesis:**
  - Mechanism: deterministic rounding in a state that is re-encoded every step produces error that is correlated with the state itself. It is positive along x when decay or erase fails to act (stale content persists). It is negative when writes are absorbed. That error steadily biases what the head reads back. Error uncorrelated with x, even if persistent, averages out over the 128×128 entries of a head.
  - Score: ρ_h(t; b) = ⟨E_h(t; b), S_h(t)⟩ / ‖S_h(t)‖²_F. Here E_h is the exact-codec state error of head h at width b (GGA+PW queue, merge, scales and rounding as implemented), simulated from that head's own captured fp32 k, v, β, g. Cost: C_h(b) = Σ_t ‖q_tᵀ (ρ̄_h(t; b) S_h(t))‖², where ρ̄ is ρ low-passed over 512 tokens.
  - Why noise cannot carry it: for error independent of S, ⟨E, S⟩ sums 16,384 entries with random signs. Its contribution relative to a coherent bias is about 1/√16,384 ≈ 0.8 %. An AR(1) error with a → 1 but uncorrelated with S therefore gets no weight. This answers the attack's persistence-alone case at the level of the score.
  - Plan: DP over 768 heads on the E-0138 five-width menu, same codec and bytes.
  - Prediction that differs: at an equal-byte exchange, the radial cost moves bits away from heads with large but state-uncorrelated error (high Eq. 8 weight) toward heads whose error tracks their state. Eq. 8 orders that exchange the other way. PACE ranks by decay alone and ignores the sign structure.

- **rival:**
  - Rival 1, Eq. 8-DP (arXiv:2610.39931), the charter's state rule, same codec, menu and bytes (E-0138: 46.7 % at 7 MB). It prices error energy weighted by gradient and predicts the radial plan is no better.
  - Rival 2, PACE-ranked DP (arXiv:2610.29545 §3.2). Retained error e_h/(1 − a_h^{2dP}) is gates-only and cheaper than either. It predicts that decay explains the gain. Omitting it was the gap I raised in the K2 attack.
  - Rival 3, the best stored equal-byte plan P69HG7 (53.5 %). It is available as a result, not a recipe, so I price it only as a reference: reuse its stored rows if the items and seeds match, otherwise 1 arm-budget.
  - An outcome possible under these rivals that WIN excludes: radial-DP 51 % vs Eq. 8-DP 46.7 (+4.3), or radial-DP 52 % vs PACE-DP 55 %.

- **estimand:** Paired accuracy difference (radial-DP minus Eq. 8-DP) on MATH-train dev items at 7 MB state (4.45 b/value, GGA+PW codec, K3 KV), cap 16,384.

- **poc:**
  - Step 0a, table build:
    - One fp32 forward per trace on 4 generic 16K reasoning traces (not MATH verdict items). Hooks dump per-head k, v, β, g, q in bf16: about 10 GB per trace, written to /data-store1. The E-0154 capture harness already hooks out_proj.
    - Then an offline batched kernel simulates the codec recurrence for 768 heads × 5 widths × 4 traces × 16K tokens = 252 M head-steps. Each step is a 128×128 rank-1 update plus a group re-encode, about 2×10¹³ FLOP in all.
    - Budget: under 1 GPU-h projected, timed on 1 trace first. Capture is 4 × 16K forward tokens, minutes.
    - Unlike the attack's estimate, no whole-model replay runs per cell. Eq. 8 has the same head-local, reference-trajectory locality, so both costs are first-order on the same footing.
  - Step 0b, locality check required by the attack:
    - Run both DPs at 7 and 9.1 MB. Name the exchange as the heads whose widths differ.
    - Run full-model forced replay of both whole plans on the 4 traces: 2 plans × 64K tokens, about 0.5 GPU-h. Check that the full-replay radial cost has the same sign on that exchange as the head-local sum.
    - Stop rules: sign disagreement means KILL as infeasible (the cheap table does not represent the decision). Plans sharing ≥ 95 % of state bytes means KILL (no distinct decision).
  - Step 1, contest:
    - 240 MATH-train dev items × 3 seeds = 720 paired rows per arm.
    - Arms at 7 MB: radial-DP, Eq. 8-DP, PACE-DP; P69HG7 as reference (stored rows reused if matched).
    - Arms at 9.1 MB: radial-DP, Eq. 8-DP.
    - Setup: vLLM 0.35 fake quant at codec-exact values, thinking template, recommended sampler, per-item seeds, finalize87.
    - Precision: paired SE about 1.8 points, 95 % half-width about 3.5.

- **win_kill:**
  - WIN: radial-DP minus Eq. 8-DP ≥ +5 at 7 MB with lower bound > 0; radial-DP minus PACE-DP lower bound > −5 with point ≥ −2; same for P69HG7; 9.1 MB radial minus Eq. 8 lower bound > −5. Then the radial cost replaces Eq. 8 as the D1 state allocator and enters the joint KV × state plan.
  - PACE-DP is the third recipe:
    - If PACE-DP ≥ Eq. 8-DP + 5 and radial-DP is within ±2 of PACE-DP, PACE ships: it is cheaper (no capture, no codec simulation) and serves both byte points if it holds at 9.1 MB. The radial rule is then retired as unnecessary.
    - If PACE-DP beats radial-DP by more than 2 points, PACE ships and radial is retired.
  - If P69HG7 beats radial-DP by more than 2: no method ships. P69HG7 is kept as the 7 MB operating point, and the radial rule is retired at this scope.
  - KILL: radial minus Eq. 8 upper bound < +5 at 7 MB, or a Step-0 stop rule fires. Eq. 8 stays (unless PACE wins as above) and state-aligned bias is retired as an allocator for this codec.
  - Inconclusive: the interval crosses +5, or the lower bound ≤ 0 with point ≥ +5. Nothing changes; report the interval.
  - Counterexample checked: say radial-DP wins +6.8 [+3.2, +10.4], but only because it shares the decay ordering. Then PACE-DP lands within 2 points of it, and the PACE clause selects the cheaper PACE. So the radial rule cannot win when decay explains the gain.
  - Second counterexample: radial-DP wins through persistent zero-mean noise. The radial projection puts that noise at about 0.8 % weight, so it cannot drive the plan. And if it somehow did, this is a method contest; the cause is read in secondary.

- **secondary:**
  - (a) Low-pass total-error cost (no radial projection): its DP plan's byte overlap with radial-DP, and the plan's accuracy if the budget allows one more 7 MB arm (+1.8 GPU-h). This separates bias from persistent variance on the same units.
  - (b) Sign of ρ̄ on slow heads: P138C vs P69HG7 on the 24 stored traces. Bias predicts P138C has larger |ρ̄| on slow heads.
  - (c) Whether E-0050's DIR plan concentrated its protection on heads with small radial cost (retrodiction).
  - (d) Cap-hit share of each difference.
  - (e) Overlap of radial-favoured heads with layers 10–17.
  - (f) Fraction of heads whose ρ̄ sign is consistent across the 4 traces.

- **arithmetic:**
  - Step 0a: under 1 GPU-h projected (to be timed).
  - Step 0b: about 0.5 GPU-h.
  - Step 1: 5 new arm-budgets (radial ×2, Eq. 8 ×2, PACE ×1) × 720 rows × ~10K tokens / ~1,100 tok/s ≈ 1.8 GPU-h each, about 9 GPU-h. Eq. 8 at 7 MB and P69HG7 reuse E-0138 / E-0155 rows only if items and seeds match; otherwise +1.8 GPU-h each.
  - Optional secondary arm (a): +1.8 GPU-h.
  - Total 11–15 GPU-h of the 64 cap; Step 1 fits one 4 h cycle on 4 GPUs.
  - Borrowed numbers: paired SE ~1.8 at 720 rows is borrowed from E-0118 p2/p5 (SE 2.0–2.8 at 360 rows, same model and codec family, scaled by √2); 80 % MDE ≈ 5 points. Tok/s is borrowed from E-0118 p2 (1,038–1,375 for state plans). The 0.8 % noise weight is arithmetic on a 128×128 head, assuming independent entries.

Diff:
1. The low-passed raw error became a radial projection onto the head's own state. Persistent zero-mean noise now gets about 0.8 % weight, and a low-pass-total arm separates the two causes in secondary. Answers the attack's cause case.
2. The fixed-grid dead-band formula is gone. The cost comes from exact simulation of the per-step re-encoding codec (Algorithm 1 re-encodes every step). Answers the attack's point that the fixed scalar transition and grid assumption breaks.
3. The cost table is now one fp32 capture plus an offline codec kernel (under 1 GPU-h projected, timed first), not 252 M full-model positions. A full-replay sign check on the nominated exchange is a stop rule, and PACE-DP and P69HG7 are added to WIN/KILL. Answers the build-cost objection; the PACE and P69HG7 additions also close gaps in my own earlier comparator set.

```repair
repair:
- {id: "K1", answers: ["zero-mean persistent AR(1) error also survives the low-pass and fires WIN -> radial projection onto S_h (uncorrelated error weighted ~1/sqrt(16384)); low-pass-total arm and P138C/P69HG7 sign read in secondary; contest recast with the cause in secondary", "fixed scalar transition/grid assumption broken by per-step re-encode (Alg. 1) -> closed form dropped; cost from exact codec simulation including queue merge, erase and scale", "table build ~252M full-model positions ~64 GPU-h -> one fp32 capture per trace plus an offline head-kernel codec simulation (<1 GPU-h projected, timed on one trace first); same head-local locality as Eq. 8", "cheaper calculation may not preserve the nominated exchange -> Step 0b full-model forced replay of both plans; sign disagreement = KILL (infeasible)", "if WIN requires full replay, Eq. 8 stays under the cap -> full replay is needed only for 2 plans (0.5 GPU-h); total 11-15 GPU-h"], changed: "mechanism: state-aligned (radial) bias instead of the fixed-point drift formula; method: exact-codec offline simulation from captured head inputs; test: locality sign check + PACE-DP and P69HG7 comparators in WIN/KILL", dropped: ""}
```

```searches
searches:
- {query: "arXiv:2610.39931 Algorithm 1 re-encoding cadence, scales, rounding", where: "arXiv HTML (first 100k chars)", hits: ["arXiv:2610.39931 GGA + pure-write window"], open: "old-state scale dynamics and rounding mode not stated in the text read; old state re-quantized every step; queue FP8 with per-vector max/448 scales re-encoded each step; groups of 32 along the value axis"}
refs:
- {id: "arXiv:2610.39931", title: "GGA + pure-write window (StateQuant)", url: "https://arxiv.org/html/2610.39931v1", checked: "2026-12-19"}
```

**Not verified:**
- The old-state scale policy and rounding mode in arXiv:2610.39931: the paper is silent on both, and I read only the first 100k characters. The project's codec implementation decides both.
- The table-build runtime and the 10 GB/trace capture size are projections.
- Whether E-0138's 7 MB Eq. 8-DP rows and E-0155's P69HG7 rows use the same items and seeds as the proposed 240 × 3.
