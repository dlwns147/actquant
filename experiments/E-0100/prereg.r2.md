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
- Estimand (EQUAL BYTES, review_1): at each demotion point t in {2K, 8K, 16K} (prompt + generated prefix tokens), the
  free-generation cost of freeing the SAME number of bytes per sequence either from the running state or from old KV.
  Primary pair per t: S4 (state fp32 -> GGA@44, frees 42.8 MB) vs K_eq (KV4 -> KV2 on the OLDEST tokens until 42.8 MB
  is freed: 42.8 MB / 4 KB per token = ~10.4K tokens; when t < 10.4K, all KV older than t is demoted and the remaining
  bytes cannot be matched, so the pair at 2K and 8K is S4 vs K_all with the byte gap reported and S4's cost scaled by
  the byte ratio as a secondary reading). cost = 1 - agreement with R (same seed). d(t) = cost_S4(t) - cost_Keq(t),
  in agreement points at equal (or ratio-matched) bytes.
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
- Units per arm: up to 48 traces per t, 8 sampled continuations each (per-unit seeds shared by arms).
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
- Sample size: per trace the 8-sample mean of the paired difference (S4 vs K_eq disagreement with R); with trace-level
  SD of that mean <= 0.35 (binary outcomes, 8 samples, correlated), 48 traces give a 95% half-width <= 0.10 (10 points).
  The decision margin below (10 points) equals this half-width, so a true gap of >= 20 points resolves in either
  direction; smaller gaps are registered as inconclusive, not as no-flip.
- Test: paired bootstrap over traces (10k) for d(t) at each t, 95% CI; Holm over the three t.
- Decision rule (margin m = 10 agreement points at equal bytes; the smallest gap that would move a byte allocation,
  given per-GiB priors of ~13 (KV) vs ~32 (state) pts/GiB at 32K): FLIP (win) = d at the shortest resolvable t has upper bound < 0 AND d(16K) has lower bound > 0, with |point
  estimate| >= m at both. KV-ALWAYS (kill) = d(t) lower bound > 0 at EVERY t in {2K, 8K, 16K}. Any other pattern
  (an interval crossing 0 at some t) = INCONCLUSIVE: no allocation action; report the intervals and the units a
  resolving rerun needs.
- Threshold basis: m = the measured noise half-width at 48 x 8 (above); the action needs evidence at every length it
  covers (review_1).
- Budget: <= 14 GPU-h (48 traces x 3 t x 8 samples x 4,096 tokens x 5 arms ~ 23.6M tokens at max batch); executor $ cap 30.
- Where: gs15 free GPUs first, else Slurm RTXPro6000 (hybrid reproduces bitwise only there).
- Actions: inconclusive -> no allocation change, report, a rerun only with the units the intervals call for; win (flip) -> a length-aware joint KV / state allocator prereg vs HybridQuant static grid, KV-only pressure
  scheduler and StateTier-style policy at equal measured pool; kill (KV cheaper at every t) -> state stays fp32 in every
  G-31 hybrid method, hybrid work = KV-only (Q-046 line), state codecs only as E-0098 table rows.

```predictions
- {role: win, metric: d_equal_bytes, group: t16K, direction: above, threshold: 0.0}
- {role: win, metric: d_equal_bytes, group: t2K, direction: below, threshold: 0.0}
- {role: kill, metric: d_equal_bytes, group: all_t, direction: above, threshold: 0.0}
```
