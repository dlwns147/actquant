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
- Estimand: at the decision tier, paired accuracy difference knap_long minus knapsack on the MATH-500 level 3-5 items
  (n = 367), Qwen3.5-4B thinking, cap 32,768, at equal measured-function memory.
- Hypothesis: a per-component dNLL measured on full long fp traces ranks layers by their effect on late-trace drift
  and termination; spending KV bits where that drift is largest reduces cap hits more than a short-context ranking.
- Rival mechanism: on a hybrid the 8 attention layers matter about equally for long generation (the recurrent state
  carries most of the context), so any allocation near the tier's average width performs the same: knap_long =
  knapsack = grid within noise, and the gap to FP is set by the average width alone.
- Code change: new (per-layer K / V widths in engine93hq; hybrid long-trace scorer; hybrid progressive port).
- Inputs: E-0090 items (results/items/items.json), E-0096 code/run96.py and raw rows (fp, kv4, kv3, kv2p), engine93hq,
  E-0094 scorer (score94b / sim94) as the pattern, E-0095 awqclipstd W4 weights.
- Units: MATH-500 items of levels 3-5 (367; the 200 E-0090 items are a subset, their E-0096 fp / uniform rows are
  reused, the other 167 are generated with the same runner); calibration: 48 MATH-train items (disjoint), fp traces.
- Units per arm: 367
- Pairing: paired
- Space: per attention layer (8) K width and V width in {2, 3, 4} (KIVI, Hadamard, groups as engine93hq), W4 fixed
  (awqclipstd), recurrent state fp32 in every arm (isolates KV; state codecs are a later question).
- Tiers (B = 16 at prompt reservation + 32,768): memory = weights + state + c + B x L x (layout bytes incl. sink / ring
  per row), measured on the deployment-sized engine as in E-0094 exec_10. Ta = midpoint of uniform KV3 and uniform KV4;
  Tc = midpoint of uniform KV2 and uniform KV3; +1 % tolerance (D-056). A tier is a decision tier only if its uniform
  arm loses >= 5 points to FP in E-0096. ONE decision tier (review_1): the tighter of Ta / Tc that passes this rule
  (frozen from E-0096's final table before any E-0097 pick); the other tier is not run.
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
- Sample size (review_1): the paired SD comes from item disagreements. E-0094 T1 knap_long vs knap: ~12 % discordant
  items (cap->correct 23, correct->cap 10, plus wrong<->correct) -> per-item SD of the difference ~0.35. At n = 367
  with Bonferroni over 4 comparisons (z ~2.5) the half-width is ~4.6 points. Rules below are set so that this width
  decides: an observed +5 gives lb ~+0.4 (REPLACE possible); an observed tie gives ub ~+4.6 < +5 (LOSS). The executor
  recomputes the discordance from the first 100 items of arms 2 and 4 and reports the realized half-width.
- Test: paired bootstrap 95 % CI (10k), Bonferroni within a tier; non-inferiority by lower bounds as below.
- Decision rules (review_1: win-kill gap matched to the measured precision): REPLACE = (4 - 2) >= 5 points with
  simultaneous lower bound > 0 AND simultaneous lower bound of (4 - rival) > -3 for rivals 1, 3, 6; LOSS = simultaneous
  upper bound of (4 - 2) < +5 (a gain of the size that matters is excluded); else UNRESOLVED. Claim supported on
  REPLACE, killed on LOSS, held otherwise. Mechanism C: cap->correct vs
  correct->cap transitions vs arm 2.
- Threshold basis: 5 points = half the kv4 gap to FP (the smallest gain worth adopting); kill excludes that gain;
  -3 non-inferiority ~ 2/3 of the half-width.
- Budget: first test (sanity a-c + per-layer engine + scorer) <= 4 GPU-h; full run <= 60 GPU-h (E-0096 rate ~5 GPU-h
  per 200 items -> ~9 GPU-h per 367-item arm; 1 tier x 5 arms + fp / uniform on 167 new items + calibration + scoring),
  executor $ cap 10 per call.
- Where: local gs15 GPUs assigned per call (no co-location).
- Actions: win -> knap_long becomes the hybrid stage-3 method; next joint KV + state codec allocation. Kill -> on the
  hybrid, the average KV width sets the loss; next question is state / KV codec quality (rotation, PACE) rather than
  allocation.

```predictions
- {role: win, metric: acc, group: T/knap_long, vs: T/knap, direction: above, threshold: 0.05}
- {role: kill, metric: acc, group: T/knap_long, vs: T/knap, direction: below, threshold: 0.0}
```

## Review log
- review_1: 1 accepted (detectable difference vs win-kill gap): n 200 -> 367 (all level 3-5 items), one decision tier,
  LOSS = upper bound < +5, non-inferiority -3, precision from item disagreements.
