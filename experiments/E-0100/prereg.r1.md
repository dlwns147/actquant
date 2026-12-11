# E-0100 — does the cheaper component to demote per byte (recurrent state vs old KV) flip with sequence length on a hybrid? (feasibility, user-requested)

kind: feasibility (first test of PI-19's open sub-question, Q-046). User 12-11: "이부분 테스트 해봐" (after: KV / state byte share
depends on length, not batch; does that call for length-dependent allocation?).

- Id: E-0100
- Gap: per sequence, Qwen3.5-4B keeps a fixed 50.3 MB fp32 recurrent state (24 GDN layers x 32 heads x 128 x 128) while
  its KV grows 32 KB/token (8 attention layers, bf16): the state is ~75% of a 2K sequence's cache at KV4 and ~16% at 32K.
  HybridQuant (2611.38968) picks one static KV x state cell per memory budget; StateTier (2612.07603) keeps the running
  state fp32 and evicts checkpoints / KV; ElasticKV (2609.33536) demotes KV only. None measures whether the accuracy
  cost per byte freed of demoting the RUNNING state vs demoting OLD KV changes order with length. If it never flips,
  length-aware joint KV/state allocation reduces to KV-only (Q-046 open line); if it flips, it is a measured basis
  for a length-aware joint allocator.
- Parent: PI-19 (scouts/261211-0820-pi-kvstate-shift: PARK strong; first test never run), Q-046.
- Premises: E-0096 p4 (PACE48 vs fp32 state at fixed path, 32K MATH: -19.0 [-25.5, -12.5] points for ~0.6 GiB at B 16,
  ~32 pts/GiB; teacher-forced dNLL under-predicts free-generation harm); KV3 -> KV2 ~13 pts/GiB (E-0096 / E-0097
  exec_6); E-0049 (GGA effect position-dependent: worse in the first 256 decode steps, best after 1024). None audited.
- Strongest comparator: KV-only demotion with fp32 state (the ElasticKV / StateTier family's choice), arm K below.
- Published reference numbers: HybridQuant reports a KV / state memory crossover at ~768 tokens for Qwen3.5-4B and
  near-additive errors (teacher-forced, T 512); no published free-generation cost per byte by length. Not reproduced.
- Gate lines: none (user-requested feasibility; PI-19 gate PARK recorded).
- Estimand: for each demotion point t in {2K, 8K, 16K} (tokens of prompt + generated prefix), the free-generation cost
  per GiB freed (at B 16) of (S) switching the running state from fp32 to a packed codec at t, vs (K) demoting all KV
  older than t from KIVI-4 to KIVI-2 at t; cost = drop in final-answer agreement with the undemoted continuation and
  in finished-by-cap rate. Primary: the sign of d(t) = cost_S(t)/GiB_S - cost_K(t)/GiB_K at t = 2K and t = 16K.
- Hypothesis: per byte, state demotion is relatively cheaper at short t (it frees a large share of a small cache, and
  fewer steps have passed) and relatively costlier at long t; d(2K) < 0 < d(16K).
- Rival mechanism: state rounding error is re-injected at every decode step, so its harm grows with the REMAINING
  horizon, not with t; KV demotion is cheaper at every t (d > 0 everywhere) and the length-aware policy reduces to KV-only.
- Code change: small (prefix replay + mid-trace switch on the existing packed paths: engine97pg switch, packed98 S3 / S4).
- Inputs: E-0097 calib48 traces (/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0097/calib/fp.jsonl, disjoint from the
  400 E-0097 / E-0098 items), Qwen3.5-4B W4 awqclipstd packed (E-0093 / E-0095), E-0098 code/packed98.py (S3 GGA@44,
  S4 HybridQuant 6-bit), code/engine97pg.py (KV4 -> KV2 switch, with exec_7's Tmax fix).
- Units: one calibration trace x demotion point; per unit 4 sampled continuations of 4,096 tokens (per-unit seeds shared
  by arms) from the same prefix. Traces shorter than t + 512 are not units at that t (counted).
- Units per arm: up to 48 per t.
- Pairing: paired (same prefix, same seeds).
- Arms (all W4 packed, Hadamard KV as E-0096, B = largest that fits, same Tmax): R reference = KV4 + fp32 state
  throughout; K = at t, KV older than t -> KIVI-2 (state fp32); S6 = at t, state -> HybridQuant 6-bit (KV4); S4 = at t,
  state -> GGA@44 4.75 b (KV4); Sb = at t, state -> bf16 (KV4; the cheapest state step). GiB freed at t per sequence:
  computed from the packed layouts (exec_7 sizes), scaled to B 16.
- Scorer: agreement = the boxed final answer of the continuation equals R's on the same seed (math score, E-0087), or
  both unfinished; finished-by-cap = an end of thinking within the 4,096 continuation.
- Breakdown: t, arm, trace level, distance to the reference's own end, first-divergence step (token index where the
  continuation first differs from R), top-2 margin at divergence.
- Recorded: per continuation tokens, first-divergence step, margins / entropies along the continuation, finish flag.
- Sanity test: a switch to the SAME format at t (KV4 -> KV4, fp32 -> fp32) reproduces R bitwise on 8 units; packed
  stored values == the codec's reference (exec_7 tests) after the switch.
- Sample size: cost differences are paired over <= 48 traces x 4 samples; agreement SD ~0.5 per continuation, trace-level
  clustering; resolvable cost gaps ~0.15 at 48 units (paired bootstrap over traces). Each arm's cost is converted per
  GiB with fixed constants, so d is a linear contrast of paired costs.
- Test: paired bootstrap over traces (10k) for d(2K) and d(16K), 95% CI; Holm over the two.
- Threshold basis: a flip needs both signs resolved; a one-sided result is reported as no flip.
- Budget: <= 8 GPU-h; executor $ cap 25.
- Where: gs15 free GPUs first, else Slurm RTXPro6000 (hybrid reproduces bitwise only there).
- Actions: win (flip) -> a length-aware joint KV / state allocator prereg vs HybridQuant static grid, KV-only pressure
  scheduler and StateTier-style policy at equal measured pool; kill (KV cheaper at every t) -> state stays fp32 in every
  G-31 hybrid method, hybrid work = KV-only (Q-046 line), state codecs only as E-0098 table rows.

```predictions
- {role: win, metric: d_cost_per_gib, group: t2K, direction: below, threshold: 0.0}
- {role: win, metric: d_cost_per_gib, group: t16K, direction: above, threshold: 0.0}
- {role: kill, metric: d_cost_per_gib, group: t2K, direction: above, threshold: 0.0}
```
