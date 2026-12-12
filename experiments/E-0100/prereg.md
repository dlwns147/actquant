# E-0100 — on a hybrid, is the accuracy cost per byte of compressing the recurrent state vs the KV cache a function of sequence length? (PoC, revision 3, user-prioritised)

kind: PoC / feasibility with predictions (user 12-12: "3은 중요하니까 좀 빨리 시작하셈 이거에 대한 PoC 가 중요하다고").
Revision 3 replaces the mid-trace switch design (r1 / r2): exec_1 / exec_2 showed that single-continuation outcomes cannot
resolve 7-43 MB doses (sampled: below the seed-noise floor; greedy: the reference itself loops). Pilot facts kept: greedy
paired S - K at equal bytes: 2K +.067 [-.067,+.222], 8K -.031 [-.094,0], 16K -.217 [-.391,-.087].

- Id: E-0100
- Gap: Qwen3.5-4B holds a fixed 50.3 MB fp32 recurrent state per sequence while KV grows 32 KB/token (bf16): state is
  most of the cache for short sequences and a small part for long ones. HybridQuant (2611.38968) picks one static
  KV x state cell per memory, StateTier / ElasticKV keep the running state fp32. No one has measured whether the
  accuracy cost per byte freed of compressing the state vs compressing KV changes order with sequence length; if it
  does, a length-aware joint allocator is justified; if not, hybrid work is KV-only with fp32 state (Q-046 line).
- Parent: PI-19 (PARK; Q-046), E-0100 r1 / r2 pilots, E-0096 (KV4 / KV3 fp32-state rows), E-0097 (fp rows, lengths).
- Premises: E-0096 p4: PACE48 state -19.0 [-25.5,-12.5] points at 32K for ~0.6 GiB at B16; E-0097: fp output length per
  item (bins <4K, 4-8K, 8-16K, 16-32K: 76 / 106 / 101 / 82 items + 35 fp-capped); KV bytes 16,384 values / token.
- Strongest comparator: none (a measurement of a trade); rivals are the two accounts below.
- Published reference numbers: HybridQuant Table 1 (teacher-forced, T 512): errors near-additive, state fragile; no
  free-generation cost by length published.
- Gate lines: none (user-prioritised PoC; PI-19 PARK recorded).
- Estimand: per length bin b (the item's fp output length, E-0097 bins), the paired accuracy cost of three whole-run
  compressions vs the reference R, each divided by the bytes it frees per sequence at that bin's mean total length:
  K: KV4 -> KV3 everywhere (frees 2 KB / token, so bytes grow with length); S: state fp32 -> GGA@44 (frees a fixed
  42.9 MB); Sb: state fp32 -> bf16 (fixed 25.2 MB). d(b) = cost_S(b) / MB_S - cost_K(b) / MB_K(b) (points per MB).
- Hypothesis: d(b) < 0 (state cheaper per MB) in the shortest bin and d(b) > 0 in the longest: the order flips.
- Rival mechanism: state error is re-injected every step, so its cost grows with length while K's cost per MB falls as
  MB grows: d(b) > 0 in every bin (KV always cheaper) -> state stays fp32.
- Code change: small (one engine for all four arms; packed paths exist: KV3 / KV4 engine97 arena, GGA@44 packed98).
- Inputs: E-0097 items (400: E-0090 200 + new200), E-0097 fp rows (lengths, bins), W4 awqclipstd packed, packed98 / engine
  (exec_7 / exec_10 of E-0098; the one that passes acceptance first; all four arms on the SAME engine and Tmax).
- Units: 400 items; paired. Units per arm: 400 (per bin 76-106).
- Arms: R = W4 + KV4 + fp32 state; K = W4 + KV3 + fp32 state; S = W4 + KV4 + GGA@44 state; Sb = W4 + KV4 + bf16 state.
  All packed, Hadamard KV as E-0096, cap 32,768, recommended sampler, per-item seeds as E-0097, largest batch that fits,
  same Tmax.
- Scorer: E-0087 finalize87.score (cap 32,768, capped = 0), as E-0097.
- Breakdown: length bin, level, finished / capped transitions vs R, failure types.
- Recorded: tokens, margins, entropies, log-probs (as E-0096), measured peak, bytes freed per arm per item.
- Sanity test: each arm B1 vs max-B identical on 8 items; stored packed values == the codec oracle on 2 items.
- Sample size: per bin ~100 paired items; costs resolvable to ~8-10 points per bin (E-0097 discordance 15-22%);
  d(b) is a fixed linear combination of two paired costs, bootstrap over items within the bin.
- Test: per bin paired bootstrap 95% CI (10k) of d(b); Holm over the bins. Pooled per-MB costs reported too.
- Decision rule: FLIP (win) = d < 0 resolved (upper bound < 0) in the shortest bin AND d > 0 resolved in the longest;
  KV-ALWAYS (kill) = d > 0 resolved in every bin; anything else = INCONCLUSIVE (report intervals; no allocation action).
- Threshold basis: the sign test is the decision; per-bin resolution ~8-10 points sets the detectable per-MB gap.
- Budget: <= 40 GPU-h (4 arms x 400 items; existing fp lengths reused; R / K new on the chosen engine).
- Where: gs15 free GPUs first, then Slurm RTXPro6000 (hybrid bitwise only there).
- Actions: FLIP -> a length-aware joint KV / state allocator prereg (vs HybridQuant grid, KV-only pressure scheduler,
  StateTier-style policy); KV-ALWAYS -> state fp32 in every G-31 hybrid method, hybrid = KV-only; INCONCLUSIVE ->
  report, no change.

```predictions
- {role: win, metric: d_per_mb, group: shortest_bin, direction: below, threshold: 0.0}
- {role: win, metric: d_per_mb, group: longest_bin, direction: above, threshold: 0.0}
- {role: kill, metric: d_per_mb, group: all_bins, direction: above, threshold: 0.0}
```

Addendum (PI 12-12 06:0x, before any of these arms ran; descriptive, not in the decision rule): dose arms K2 = W4 + KV2 +
fp32 state (frees 4 KB / token) and S5 = W4 + KV4 + GGA+PW state (5.78 b; HybridQuant 6-bit has no packed state path, S6 failed at start), on gs15 GPUs that were idle, to give each
length bin a second point per component (cost per MB vs MB freed).

Addendum 2 (PI 12-12 18:xx, user: "KV 를 2/3 으로 하고 state 랑 다시 분석"; descriptive, outside the locked rule): arms
K3S5 (KV3 + GGA+PW), K3Sb (KV3 + bf16 state), K2S5 (KV2 + GGA+PW), K2Sb (KV2 + bf16 state) on engine98g, 400 items, to
read the state cost and the KV3->KV2 cost per MB in the low-bit KV regime, by fp-length bin, and their additivity.
