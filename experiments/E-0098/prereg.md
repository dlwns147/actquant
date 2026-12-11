# E-0098 — G-31 baseline table at fixed W4: published KV / state methods on Qwen3.5-4B long thinking at equal measured runtime memory

- Id: E-0098
- Gap: G-31 (user 12-11) fixes weights first and targets runtime memory (dynamic KV; hybrid KV + state). No table compares
  the published fixed-W KV allocators (PM-KVQ 2505.18610, KVTuner 2502.04420, MultiAlloc 2610.18642, SealKV 2612.02036)
  and hybrid KV + state methods (HybridQuant 2611.38968, GGA+PW 2610.39931, PACE 2610.29545) on a hybrid in 32K
  generated reasoning at equal measured whole-engine peak; every later method contest needs this table as its rival set.
- Parent: E-0096 (uniform KIVI on the settled stack, locked), E-0097 (our long-trace knapsack vs our knapsack, locked;
  becomes a score ablation under G-31), Codex advice scouts/261211-0610-goal-baselines.md.
- Premises: E-0096 / E-0097 PI re-scores on E-0090's 200 items: FP 87.5; W4+KV4 77.0; W4+KV3 82.2 (n 191);
  W4+KV2 (fp32 state) 65.0; W4+KV2+PACE48 61.2 (n 170); E-0096 p3: PACE48 adds ~0.018 nats/token on long fp traces.
  engine97 (per-layer K / V widths, exact vs engine93hq), engine97pg (progressive), memory function (exec_1).
- Strongest comparator: each published method is a row; the strongest feasible one at the tier is the rival for every
  later contest. Rows that cannot be built in the packed engine are run on the fake path and labelled quality-only.
- Published reference numbers: per method, the executor records the paper's table / row and setting (model, task,
  budget); none is on Qwen3.5-4B 32K MATH, so every reproduction status is "not comparable" unless a row matches.
- Gate lines: Codex advice (G-31) baselines_a / baselines_b; not a gated new method.
- Estimand: per method, accuracy (and cap rate) on 400 MATH L3-5 items at the E-0097 decision tier Tc (equal measured
  whole-engine peak at B 16, 32K reservation, +1 %), with W4 awqclipstd fixed; paired differences vs the W4 + FP-KV +
  fp32-state anchor.
- Hypothesis: (descriptive table) methods that keep more bits where long-generation drift is largest (progressive,
  sensitivity-based) lose less to the anchor than uniform KIVI-2 / 3 at Tc; state codecs cost accuracy on top of KV.
- Rival mechanism: none (table); the reading rules below forbid ranking claims inside the noise.
- Code change: new (ports of published allocators / codecs into engine97; fake-path fallbacks).
- Inputs: E-0097 items (E-0090 items.json + new200.json), calib48 traces, engine97 / engine97pg, run97.py, E-0067
  statecodecs (GGA, GGA+PW), PACE48 (E-0096 kv2p path), published repos where available.
- Units: 400 MATH L3-5 items (E-0097 units). Units per arm: 400. Pairing: paired.
- Arms at Tc (all W4 awqclipstd packed, Hadamard as E-0096, B 16, cap 32,768): A0 anchor W4 + FP KV + fp32 state
  (not memory-matched: attribution only); A1 KIVI uniform (highest width that fits; E-0097 arm 1); A2 KVTuner
  (its published search, layerwise K / V widths); A3 PM-KVQ (published progressive schedule + block sensitivity, positional
  interpolation calibration on calib48); A4 E-0078 progressive 4->2 (E-0097 arm 6); A5 MultiAlloc (layer + token
  budgets) if buildable; A6 SealKV 2-bit codec at the width mix that fits; state rows, each with the best KV row of
  A1-A6 at the bytes left: S1 PACE48, S2 GGA+PW 5.78 b, S3 GGA@44 4.75 b; S4 HybridQuant (its uniform KV x state grid
  at Tc's bytes, its selection rule). E-0097 arms 2 / 4 are reported next to the table (same units), not as rows.
- Scorer: E-0087 finalize87.score (cap 32,768, capped = 0).
- Breakdown: level, length bin, finished vs capped, transitions vs A1.
- Recorded: tokens, margins, log-probs, entropies (as E-0096), picks / schedules, measured peaks.
- Sanity test: each port reproduces its method on a known answer: a published example or the method's own reference
  code on 2 prompts (stored codes / bits equal); engine rows: B 1 vs B 16 identical tokens on 8 items.
- Primary decision (review_1): ONE challenger C, frozen before any evaluation item is decoded: among the memory-matched
  rows A2-A6 and S1-S4, the one with the lowest teacher-forced mean dNLL on the 48 calibration traces (disjoint from the
  400; E-0097 scorer), ties -> fewer bytes. Primary contrast C - A1 on the 400 items, one test at 95 %.
- Sample size (review_2 probe, PI counts 12-11, challenger vs UNIFORM rows): hybrid E-0090 200 items, KV3 vs KV2
  (fp32 state): 36 / 9 only-correct (discordance 22.5 %), KV4 vs KV2 31 / 7 (19.0 %), KV4 vs KV3 14 / 17 (15.5 %); dense
  E-0094 T24a, every arm vs uniform: 3.3-5.3 %. At n = 400 a tie with 22.5 % discordance has half-width 1.96 x
  sqrt(0.225 / 400) = 4.6 < 5 (resolvable); +5 gives lb ~ +0.4. No discordance override: the win and kill
  predicates are applied to the observed gain and its paired bootstrap interval at every discordance; when neither holds,
  both rivals are carried (the registered third action).
- Test: paired bootstrap 95 % CI (10k) for C - A1; the other rows are descriptive (paired CIs vs A1 and A0, Holm over
  rows, no decision).
- Threshold basis: 5 points = the smallest gain worth carrying a published method as the rival (about a quarter of the
  A0 - A1 gap expected at Tc, 22.5 points for KV2 vs FP on 200 items).
- Budget: engineering <= 12 GPU-h; generation ~5 GPU-h per 200 items -> ~10 rows x 10 = 100 GPU-h max, rows dropped in
  the order A5, S4, A6 if the cap binds (named in the report); executor $ 10-15 per call.
- Where: local gs15 GPUs assigned per call.
- Actions: WIN (C - A1 >= 5, lb > 0) -> C is the rival of every G-31 method contest; KILL (ub < +5) -> A1 (uniform KIVI)
  is the rival, C reported as not better by a worthwhile margin; otherwise both C and A1 are carried as rivals.

```predictions
- {role: win, metric: acc, group: Tc/C, vs: Tc/A1, direction: above, threshold: 0.05}
- {role: kill, metric: acc, group: Tc/C, vs: Tc/A1, direction: below, threshold: 0.0}
```

## Review log
- review_1: 1 accepted: one challenger frozen on calibration-trace dNLL (disjoint), one primary contrast vs A1, win >= 5 / kill ub < +5 resolvable at n = 400 (E-0094 discordance), unresolved -> carry both; other rows descriptive.
- review_2: 1 accepted: discordance measured against uniform rows (hybrid KV widths 15.5-22.5 %, dense 3-5 %); resolvable up to 26 %, else carry both.
- review_3: 1 accepted: discordance override removed; win / kill predicates on the observed interval at every discordance, else carry both.
- Reviewed: review_4 (ok_to_lock, no issues; locked 2026-12-11 07:16 UTC)
