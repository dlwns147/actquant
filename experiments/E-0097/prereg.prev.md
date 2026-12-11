# E-0097 — Q-019 stage 3 (hybrid): long-trace drift score inside knapsack vs knapsack / grid / progressive KV for per-layer KV widths of Qwen3.5-4B in long thinking at equal memory

- Id: E-0097
- Gap: on the hybrid Qwen3.5-4B, uniform KIVI-4 + Hadamard still loses 10.5 points to FP on 200 MATH items with 32K
  thinking (E-0096 PI re-score 12-11, paired [5.0, 16.0]; cap hits 20.5 % vs 9.0 %): the loss is unfinished thinking.
  No published hybrid quantization / allocation method (Quamba2, QuaRot-style, KVTuner, PM-KVQ) allocates attention-KV
  width per layer of a hybrid model by a long-generation criterion; whether such allocation recovers the termination
  loss at equal memory is open.
- Parent: E-0094 (dense 8B, same method): knap_long beat knapsack by +5.0 at T1 (simultaneous lb -0.7, held) and
  +4.0 at T24c (preliminary), both through fewer cap hits. This prereg asks whether the same objective works where only
  8 of 32 layers hold KV and the recurrent state is not quantized (a different error path: KV errors only enter through
  8 layers and are mixed with an exact state).
- Premises: E-0096 per-arm results (FP 87.5; kv4 77.0; kv3 / kv2p final numbers due ~06:00 UTC 12-11; audit pending);
  engine93hq (E-0093 step 13 PASS, W4 awqclipstd packed + KIVI 2/3/4 + Hadamard, batch-invariant); E-0094 exec_10:
  the memory function must price sink / ring buffers per row.
- Strongest comparator: progressive KV4->KV2 (PM-KVQ idea, E-0078 / E-0094 arm 6; engine93pg is dense only, a hybrid
  port is part of this run) and KVTuner-style per-layer KV allocation by a short-context sensitivity (arm 2). Published
  numbers are not reproduced (different model family); superiority over the published methods themselves stays open.
- Published reference numbers: none comparable (no published hybrid long-thinking KV allocation result).
- Gate lines: none (stage 3 of the user's Q-019 plan; parent E-0094).
- Estimand: per decision tier, paired accuracy difference knap_long minus knapsack on the 200 E-0090 MATH items,
  Qwen3.5-4B thinking, cap 32,768, at equal modeled memory.
- Hypothesis: a per-component dNLL measured on full long fp traces ranks layers by their effect on late-trace drift
  and termination; spending KV bits where that drift is largest reduces cap hits more than a short-context ranking.
- Rival mechanism: on a hybrid the 8 attention layers matter about equally for long generation (the recurrent state
  carries most of the context), so any allocation near the tier's average width performs the same: knap_long =
  knapsack = grid within noise, and the gap to FP is set by the average width alone.
- Code change: new (per-layer K / V widths in engine93hq; hybrid long-trace scorer; hybrid progressive port).
- Inputs: E-0090 items (results/items/items.json), E-0096 code/run96.py and raw rows (fp, kv4, kv3, kv2p), engine93hq,
  E-0094 scorer (score94b / sim94) as the pattern, E-0095 awqclipstd W4 weights.
- Units: MATH-500 items, the 200 of E-0090 (levels 3-5); calibration: 48 MATH-train items (disjoint), fp traces.
- Units per arm: 200
- Pairing: paired
- Space: per attention layer (8) K width and V width in {2, 3, 4} (KIVI, Hadamard, groups as engine93hq), W4 fixed
  (awqclipstd), recurrent state fp32 in every arm (isolates KV; state codecs are a later question).
- Tiers (B = 16 at prompt reservation + 32,768): memory = weights + state + c + B x L x (layout bytes incl. sink / ring
  per row), measured on the deployment-sized engine as in E-0094 exec_10. Ta = midpoint of uniform KV3 and uniform KV4;
  Tc = midpoint of uniform KV2 and uniform KV3; +1 % tolerance (D-056). A tier is a decision tier only if its uniform
  arm loses >= 5 points to FP in E-0096 (tiers frozen from E-0096's final table before any E-0097 pick).
- Arms per tier: 0 fp (E-0096 rows reused); 1 uniform (highest uniform width that fits; E-0096 rows reused when the
  same config); 2 knapsack on a short-context sensitivity (per-component mean KL to fp over 32 x 2,048-token
  WikiText-2 windows, as KVTuner-style practice); 3 grid (same objective as 2, coarse K-width x V-width split product,
  shared across layers in groups of 2); 4 knap_long (per-component dNLL on the 48 full fp calibration traces, per-trace
  mean, equal trace weights); 5 knap_short (the same, first 1,024 trace tokens); 6 progressive KV4->KV2 (switch point
  s set so the tier fits, extra buffers charged). Identical picks are run once (tie).
- Scorer: E-0090 / E-0096 scorer (E-0087 finalize87.score, cap 32,768, capped = 0).
- Breakdown: level, length bin, finished vs capped, per tier.
- Recorded: generated tokens, margins, log-probs, entropies per token (as E-0096), pick files, per-component scores.
- Sanity test: (a) per-layer widths: a mixed config whose layers are all 4 equals engine93hq kv4 bitwise (tokens, 4
  items); stored codes per layer equal a fake KIVI quantizer at that layer's width (2 prompts). (b) scorer: dNLL of a
  single-component quantization from the teacher-forced pass vs production decode log-probs on 4 traces, |mean diff|
  <= 0.002 nats/token. (c) batch invariance B 1 vs B 16 identical tokens on 8 items for one mixed config.
- Sample size: E-0094 T1 paired difference SD ~0.45 per item -> 95 % half-width ~6.2 points at n = 200; Bonferroni
  over a tier's 4 comparisons widens it to ~7.5. Smallest detectable difference ~7.5 points; the uniform-to-FP gap at a
  decision tier is >= 5 points, so a full recovery is detectable only when the gap is >= ~8: said in the report.
- Test: paired bootstrap 95 % CI (10k), Bonferroni within a tier; non-inferiority by lower bounds as below.
- Decision rules (as E-0094): REPLACE at a tier = (4 - 2) >= 5 points with lower bound > 0 AND lower bound of (4 -
  rival) > -2 for rivals 1, 3, 6; LOSS = upper bound of (4 - 2) < +2; else UNRESOLVED. Claim supported if REPLACE at >= 1
  decision tier and LOSS at none; killed if LOSS at every decision tier; else held. Mechanism C: cap->correct vs
  correct->cap transitions vs arm 2.
- Threshold basis: 5 points = half the kv4 gap to FP; -2 non-inferiority = E-0094's.
- Budget: first test (sanity a-c + per-layer engine + scorer) <= 4 GPU-h; full run <= 60 GPU-h (E-0096 rate ~5 GPU-h per
  200-item arm; 2 tiers x 5 new arms + calibration + scoring), executor $ cap 10 per call.
- Where: local gs15 GPUs assigned per call (no co-location).
- Actions: win -> knap_long becomes the hybrid stage-3 method; next joint KV + state codec allocation. Kill -> on the
  hybrid, the average KV width sets the loss; next question is state / KV codec quality (rotation, PACE) rather than
  allocation.

```predictions
- {role: win, metric: acc, group: Ta/knap_long, vs: Ta/knap, direction: above, threshold: 0.05}
- {role: win, metric: acc, group: Tc/knap_long, vs: Tc/knap, direction: above, threshold: 0.05}
- {role: kill, metric: acc, group: Ta/knap_long, vs: Ta/knap, direction: below, threshold: 0.0}
```
