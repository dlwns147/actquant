# E-0094 — Q-019 stage 3 (dense): long-trace drift score inside knapsack vs knapsack / grid at equal memory, Qwen3-8B, MATH-500

**In plain words:** The project's knapsack and grid allocators chose bit-widths that lose 10-15 points on long math
reasoning at 5.155 GiB, and almost all of the loss is the model never finishing its thinking (E-0085, E-0089). We
replace only the knapsack's per-component cost with a score measured on long reasoning traces: how much each
component's quantization raises the negative log-likelihood of the full-precision model's own 16K-token thinking
(teacher-forced). If the loss comes from drift that piles up over long generations, this score should pick configs that
finish and keep accuracy at the same memory; if it does not, the objective is not the cause.

- Type: discriminative
- Target claims: C-0161 (new, hypothesized on adoption)
- Code change: small (score + reuse of the E-0089 knapsack / grid code on engine93 packed)
- Depends on: E-0093 step 6 (engine93 packed with per-layer K / V bits; 3-bit if it passes) (done)
- Size: 500 MATH-500 items per arm, think 16K. E-0089's paired sd per item for accuracy differences is about .26-.30,
  so the half-width of a 95% interval at n = 500 is about 2.5 points; the win threshold (5 points) is twice that.
- Inputs: Qwen3-8B (/SSD/huggingface), the project AWQ table (Q-021: clipped), MATH train (calibration) and MATH-500
  (test), E-0089 code (knapsack, grid, memory formula), experiments/E-0093/code/engine93.py (step-6 copy).
- Start from: experiments/E-0089/code/{run89.py, picks89.py, budgets89.py, enum89.py} with `import engine93 as G`,
  mode='packed'.
- One-item command: written by the executor in report.md before the full run (smoke).
- Expected fields: per item and arm: correct, finished (closed </think> and answered), n_tokens, type (correct /
  wrong_answer / cap_open_think / cap_after_think / loop), config id.
- Question: At equal measured peak memory, does replacing only the knapsack's per-component cost with a long-trace
  drift score (teacher-forced dNLL on 16K fp16 reasoning traces) beat the project's knapsack, grid, uniform and the
  progressive transfer on MATH-500? (Length attribution is a secondary contrast with its own action.)

## Why (value gate)
- Gap: E-0089 (descriptive after audit_1, Q-025): fp16 93.0, W4+KV2 89.5, knapsack 82.5 and grid 78.5 near 5.155 GiB;
  on items finished by every arm knapsack / grid are 94.2 vs fp16 96.8, while cap_open_think rises from 5 to 24 / 29.
  The searches lose on termination, which a short-context objective cannot see.
- E-0073 (hybrid 4B, feasibility): whole-trace teacher-forced dNLL ranked codecs' cap rates at rho .77 / .89 / .93;
  a late stop-token score failed (C-0156 parked). Termination failure = accumulated drift. This is the first test of
  that score as an allocation objective, and the first on dense.
- Not a J variant: the score is NLL of the reference model's own long trace under one quantized component, summed over
  the whole trace (no divergence of short-context output distributions); the hypothesis is about the data length, which
  the ablation arm isolates.

## Pre-lock probe p1 (review_1 issues 1-3; the prereg locks only after it, with its numbers filled in below)
Run on engine93x (E-0093 step 6) on one empty GPU, <= 3 GPU-h:
- Space: per layer W in {2, 3, 4} (AWQ table, Q-021), K and V each in the packed widths that pass E-0093 step 6 ({2, 4, 8},
  plus 3 if it passed). No pruning (packed mode has none): the old knapsack / grid are re-run on this same space, so no
  option is unpriced. Report the byte cost of every width, the cheapest config, every uniform config, and per tier the
  feasible uniforms and an exhibited W-for-KV trade (a config that spends fewer W bytes and more KV bytes, and the
  reverse). A tier with no trade is dropped before lock.
- Prompt reservation: tokenize all 500 MATH-500 prompts and the calibration prompts with the production template;
  P = max prompt length rounded up to 64; reservation = P + 16,384.
- Measured peak: for 4 candidate configs (cheapest, W4+KV2, W4+KV4, one mixed), the CUDA high-water mark through
  prefill and decode to the full reservation at B = 1 and B = 24 (workspace, scales, FP residual included). Fit
  peak = formula + overhead(B); the ceiling of each tier is a measured-peak number, and every pick must fit it by
  measurement within +1% (user D-056: small memory error is acceptable; the overshoot is reported per pick; a pick
  above +1% is replaced by the next-best feasible solution of the same search, frozen rule).
- Timing: teacher-forced scoring throughput (see Score) and generation s/item at B = 1 and B = 24 at 16K caps.
- Budget gate: total = calibration + scoring + (distinct evaluations, counted conservatively as every arm distinct)
  x n items, from measured rates. Branches tried in order, the total recomputed after each: (i) all tiers, n = 500;
  (ii) R24 only (T24a, T24c), n = 500; (iii) R24 only, n = 300; (iv) T24a only, n = 300. The first branch <= 40 GPU-h
  is locked; if none fits, stop before launch and report. The p1 numbers (reservation, widths, ceilings, trades,
  feasible rivals per tier, rates, total per branch) are written into this prereg before the lock.

## Memory and tiers
Two regimes, tiers frozen from p1 before any pick:
- R1, batch 1 (weight-dominated): T1 = measured peak(W4+KV2, 1) x 0.85.
- R24, batch 24 (KV-dominated). p1 CPU (formula): cheapest W2K2V2 = 12.51 GiB, W4+KV2 = 14.13 GiB, so 0.85 x W4+KV2
  is below the cheapest config (infeasible). Tiers (PI, 12-10 11:40, before any pick):
  T24a = midpoint of measured peak(W4+KV2, 24) and measured peak(W4+KV4, 24): the KV3-equivalent budget, where W3+KV4
  layers trade against W4+KV2/4 mixes in both directions (the main KV-vs-W allocation tier);
  T24c = midpoint of measured peak(cheapest, 24) and measured peak(W4+KV2, 24): KV at its floor in most layers, so the
  allocation is mostly which layers drop below W4 (a W-dominated tier at batch 24).

## Score (arm 4)
dNLL_long(l, c, b) = mean over calibration traces t of [ (1/|t|) sum over tokens of NLL(t | only component (layer l, part
c in {W, K, V}, width b) quantized) - same at fp16 ], per-token mean per trace, every trace equal weight. Teacher-forced
in one parallel forward per trace with the quantized cache simulated exactly as the decode cache (KIVI K groups, V
window, FP residual window, in the row's own positions). Calibration: 48 MATH train items (levels 3-5, no MATH-500
overlap), fp16 greedy thinking traces at 16K, items and seed frozen in results/calib.json before scoring; capped traces
kept to their cap. Cost: about 36 x 9 = 324 components x 48 traces; one parallel forward per (component, trace).

## Arms (per tier)
0. fp16 (once).  1. Uniform: best uniform by the frozen rule "highest memory that fits, ties -> more W bits" (no
accuracy look). 2. Knapsack (old objective, this space).  3. Grid (old objective, this space).  4. Knapsack-long.
5. Knapsack-short: the same per-trace mean, on the first 1,024 tokens of each trace (equal item weights, same traces).
6. Progressive KV (E-0089 arm 6 schedule, a Qwen3 transfer of PM-KVQ's idea, no reproduction claim) at R24 tiers.
Identical picks are run once; two arms with the same pick are a demonstrated tie (no inference about trace sensitivity).

## Machine-readable predictions
```predictions
- claim: C-0161
  role: win
  metric: acc
  group: T24a/knap_long
  vs: T24a/knap
  direction: above
  threshold: 0.05
  why: "at the KV-dominated tier the long-trace objective recovers at least 5 points over the project knapsack"
- claim: C-0161
  role: win
  metric: acc
  group: T1/knap_long
  vs: T1/knap
  direction: above
  threshold: 0.05
  why: "the same at the weight-dominated tier of the E-0085 / E-0089 loss"
- claim: C-0161
  role: kill
  metric: acc
  group: T24a/knap_long
  vs: T24a/knap
  direction: below
  threshold: 0.0
  why: "no gain over the old objective at the tier where the method should matter most"
```

## Decision rules (separate actions; review_1 issue 6)
Decision tiers and, per tier, the feasible applicable rivals are frozen from p1 before any pick (arm 6 applies only
at R24; a rival infeasible at a tier is not applicable there). If no decision tier survives, stop.
A. Objective replacement (primary; the action is "replace the old knapsack objective with dNLL_long"), per decision
   tier, paired bootstrap 95% intervals, Bonferroni over that tier's comparisons:
   REPLACE at a tier = (arm 4 - arm 2) >= 5 points with lower bound > 0, AND non-inferior to every other applicable
   rival (lower bound of arm 4 - rival > -2 points). An applicable rival that was not measured blocks REPLACE at that
   tier but not a LOSS. LOSS at a tier = upper bound of (arm 4 - arm 2) < +2. Otherwise UNRESOLVED.
   C-0161: supported if REPLACE at >= 1 decision tier and LOSS at none; killed if LOSS at every decision tier (in the
   R24-only branches, T24a alone decides when it is the only decision tier left); else held.
A2. Best in family (separate, stronger): arm 4 "beats the feasible family" at a tier only if the simultaneous
   (Bonferroni) lower bound of arm 4 - rival is > 0 for every distinct applicable rival. Reported per tier.
   The machine predictions mirror the point thresholds; the interval rules above govern.
B. Recipe contrast (secondary, does not change A): full-trace vs 1K-prefix scoring recipes, arm 4 vs arm 5 per tier
   (>= 3 points with lower bound > 0 = "full-trace recipe better"; upper bound < +2 = "prefix recipe suffices"). It is
   a decision between the two recipes only: target identity, reasoning phase, token count and history length change
   together, so no history-length claim is made. A missing arm 5 leaves only B unresolved.
C. Mechanism (reported, not a verdict): paired transitions vs arm 2 split into cap->correct, correct->cap, and
   wrong<->correct among answers finished in both; a gain is called "termination" only if cap->correct minus
   correct->cap is >= half of the net gain.
Identical picks = tie; missing cells = unresolved, named; the finalizer checks coverage against every registered
(tier, arm) cell (audit E-0089 blocking 2). Never by the average alone: per tier by level, subject, type, tokens; read
5 items per arm where arms 4 and 2 disagree (results/examples.md).

## Sanity (review_1 issue 7)
- Scorer exactness: on 4 fixed short traces that cross a K-group and the residual boundary, for 6 components, per
  trace and component with m scored tokens at identical target positions:
  abs(dNLL_parallel - sum(log p_fp16 - log p_quant)/m) <= 0.001 nats/token, where log p are the reference-token
  log-probs from production decode logits; checked before any averaging. The fp16 path gives exactly 0.
- Batch invariance: 8 items at B = 1 and B = 24 give identical tokens (engine93x).

## Cost
Measured in p1; gate above. Hybrid stage 3 is a separate prereg after E-0090 ends.

## Review log
- review_1: 1 accepted (measured peak ceilings, full prompt reservation, frozen replacement rule); 2 accepted (no
  pruning, one space for all arms, trades exhibited per tier, KV3 tier dropped, frozen uniform rule, identical picks =
  tie); 3 accepted (parallel teacher forcing, measured budget gate, fallback frozen now); 4 accepted in part (progressive
  transfer carried as a rival; no PM-KVQ superiority claim); 5 accepted (per-trace means with equal weights; length
  contrast demoted to a secondary action; termination split C); 6 accepted (separate actions, interval rules); 7
  accepted (numerical scorer check replaces the planted-order test).
- user D-056 (12-10): +1% memory tolerance at every tier.
- p1 CPU (12-10 11:34): 0.85 x W4+KV2 at B = 24 is below the cheapest config -> R24 tiers redefined as T24a / T24c midpoints.
- review_2: 1 accepted (decision tiers / rivals frozen from p1; R24-only branch decisive; unmeasured rival blocks only
  REPLACE); 2 accepted (A = objective replacement with non-inferiority; A2 = best in family with positive bounds); 3
  accepted (B is a recipe decision, no history-length claim); 4 accepted (branch totals recomputed, stop if none fits,
  p1 numbers written before lock); 5 accepted (per-token units and sign fixed).

## p1 numbers (filled 12-10 23:20 KST from results/probes/p1.md, p1_gpu.md; engine change after E-0093 step 9)
- Prompt reservation: MATH-500 max prompt 814 -> P = 832; reservation 17,216 tokens. Calibration: 48 MATH-train
  items (L3-5, seed 94094), max 340 tokens, 0 overlap with MATH-500.
- Measured peak = formula + overhead(B): overhead(1) = 0.224 GiB, overhead(24) = 0.839 GiB (4 configs, spread <= 0.14).
  Deployed peaks: cheapest 4.72 / 13.35, W4+KV2 6.34 / 14.90, W4+KV4 6.63 / 22.08 GiB at B = 1 / 24.
- Frozen tiers (measured ceilings; +1% tolerance, D-056):
  T1 (B = 1) = 5.387 GiB (only W2 uniforms fit; W-for-KV trades exist pairwise);
  T24a (B = 24) = (14.90 + 22.08) / 2 = 18.49 GiB (KV3-equivalent; W3+KV4 vs W4+KV2/4 mixes);
  T24c (B = 24) = (13.35 + 14.90) / 2 = 14.13 GiB (KV near its floor; which layers drop below W4).
- Engine: every generation arm runs on engine93s (E-0093 step 9: same codec, bitwise batch-invariant B 1 / 8 / 24 / 128,
  566 tok/s at B = 24, 16K KV2; 5.6x engine93x). The p1 branch totals used engine93x rates (101 tok/s): 135.7 GPU-h for
  branch (i). Rescaled by the measured step-9 speedup (>= 4.7x, mixB worst case) branch (i) = 4.2 + 131.5 / 4.7 =
  32.2 GPU-h <= 40: branch (i) (all tiers T1, T24a, T24c; n = 500) is the locked branch. The executor re-times 8 items
  per tier on engine93s first; if the measured total exceeds 40 GPU-h the next branch applies as registered.
- Scoring: teacher-forced forward 0.41 s per 6K-token trace (lower bound; the decode-exact scorer is validated by the
  sanity check); 324 components x 48 traces ~ 2.1 GPU-h.
- E-0091 (Q-030) reuses the arm-2 / arm-3 picks at T1.

## Revision after review_3 and user D-060 (12-10 23:30 KST) — replaces the conflicting lines above
- Space (D-060, Q-030r): the E-0089 space as is, incl. ThinK K / V channel pruning per layer and KIVI groups
  32 / 64 / 128, W {2, 3, 4} per linear, K / V {2, 3, 4, 8}. Evaluation engine = engine93sp (E-0093 step 10: engine93s
  + pruning + groups; must pass step-10 acceptance before any pick runs). Arm 4 / 5 score every option of the space,
  pruning ratios included, with the same per-component dNLL (one forward per option, as the bit options).
- Memory accounting (review_3 issue 2): the engines hold dequantized BF16 weights, so a measured CUDA peak does not
  reflect packed W. The constraint is the registered HYBRID formula: deployed peak = formula W bytes (packed, scales
  incl.) + measured non-weight peak on engine93sp at B (KV, scales, residual window, workspace). Tiers T1 / T24a / T24c
  keep their numbers, re-derived with the non-weight term measured on engine93sp before any pick; REPLACE and A2 are
  claims about allocations under this modeled budget, not about a measured end-to-end peak (said in every table).
- Budget (review_3 issue 1): batch is a speed choice (bitwise batch-invariant engine), so every arm, T1 included, is
  evaluated at the largest batch that fits. Before lock of the branch, the executor measures on engine93sp: s / item at
  that batch with 16K caps (8 items per tier, one arm each), the scorer that passes the exactness check (full trace
  and 1K prefix, incl. component switches), and the calibration generation. Arm count per tier: T1 arms 1-5, T24a /
  T24c arms 1-6, + fp16 once (= 18, every arm distinct). Branches, first <= 40 GPU-h is run, else stop: (i) 3 tiers,
  n = 500; (ii) 3 tiers, n = 300; (iii) T24a + T1, n = 300; (iv) T24a, n = 300. The measured numbers and the chosen
  branch are written into report.md before the full run.
- Rivals (review_3 issue 3): A's rival list is frozen as arms 1, 2, 3 at every tier and arm 6 at T24a / T24c. Arm 5 is
  in B only (it does not enter A). A2 (best in family) is UNRESOLVED whenever any distinct rival of arms 1, 2, 3, 5, 6
  is missing at that tier.
- review_3: 1 accepted (per-tier arm counts, batch-invariant large-batch evaluation, measured scorer and rates, branch
  list with stop); 2 accepted (hybrid formula registered; claims limited to the modeled budget); 3 accepted (A rival
  list frozen; arm 5 in B only; A2 unresolved on a missing rival).
- Reviewed: review_3 (fixes applied as specified; locked), sha256 cfc14586447dcbec2652a768cf674428e7114143886dc60d4ffc55031192d4bb
