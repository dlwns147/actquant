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
- Question: At equal memory, does knapsack with a long-trace drift score (whole-trace teacher-forced dNLL) beat the
  project's knapsack and grid, and does the gain come from the long traces rather than from the score's form?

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

## Memory and tiers (fixes E-0089 audit_1 blocking 1)
memory(config, B) = weight bytes (incl. scales) + B * (P + G) * KV bytes per token (incl. scales and the FP residual
window), P + G = 16,896 reserved tokens (prompt 512 + generation 16,384), every config evaluated on engine93 packed.
Two regimes, each with its tiers fixed before any pick from the actual cost table (the executor enumerates the space
first and writes `results/tiers.json`; the table below is what to build, not the bytes):
- R1, batch 1 (weight-dominated): T1 = memory(W4+KV2, 1) * 0.85 (below every uniform W4; E-0089's 5.155 GiB regime).
- R24, batch 24 (KV-dominated): T24a = memory(W4+KV3, 24), T24b = memory(W4+KV2, 24), T24c = 0.85 * T24b.
A pick may not exceed its tier by a byte; slack is reported. Peak memory is also measured at B (packed engine) and
reported next to the formula.

## Arms (per tier)
0. fp16 (reference, once).
1. Uniform: the best uniform config (W bits one value, K = V one value) that fits the tier; none at T1 / T24c ->
   recorded "none".
2. Knapsack (old): the E-0089 knapsack, its space and objective unchanged, at the tier.
3. Grid (old): the E-0089 grid, same space and objective.
4. Knapsack-long (method): same space and solver as arm 2; the per-component cost is dNLL_long(l, c, b) = mean over
   calibration traces of [sum over trace tokens of NLL with only component (layer l, part c in {W, K, V}, bits b)
   quantized - same sum at fp16], teacher-forced on fp16 traces. Calibration: 64 MATH train items (levels 3-5, no
   MATH-500 overlap), fp16 greedy thinking traces at 16K (seed and items fixed in `results/calib.json` before scoring;
   capped traces kept to their cap). KV-component cost is computed with the quantized cache path used at decode
   (KIVI groups / residual window), not a prefill shortcut.
5. Knapsack-short (ablation): arm 4's score on the first 1,024 tokens of the same traces. Separates data length from
   score form.
Identical picks across arms are run once and counted for each.

## Machine-readable predictions
```predictions
- claim: C-0161
  role: win
  metric: acc
  group: T24c/knap_long
  vs: T24c/knap
  direction: above
  threshold: 0.05
  why: "at the KV-dominated tier no uniform fits, the long-trace score recovers at least 5 points over the project knapsack"
- claim: C-0161
  role: win
  metric: acc
  group: T1/knap_long
  vs: T1/knap
  direction: above
  threshold: 0.05
  why: "the same at the weight-dominated tier where E-0085 / E-0089 saw the 10-point loss"
- claim: C-0161
  role: kill
  metric: acc
  group: T24c/knap_long
  vs: T24c/knap_short
  direction: below
  threshold: 0.02
  why: "if the long-trace score is not at least 2 points better than the same score on 1K tokens, trace length is not what helps (score form only, or nothing)"
- claim: C-0161
  role: kill
  metric: acc
  group: T1/knap_long
  vs: T1/grid
  direction: below
  threshold: 0.0
  why: "losing to grid at the low tier means the score misprices components"
```

## Decision rules
- Per tier: each of arms 1-3, 5 vs arm 4: paired accuracy difference, bootstrap 95% interval, Bonferroni over the
  comparisons in the tier. Win at a tier = arm 4 >= every rival + 5 points with interval lower bound > 0, and its cap
  rate not higher than arm 2's. Kill as in the predictions. Mixed tiers are reported separately, never averaged.
- Never by the average alone: per tier, split by MATH level and subject, by finished vs unfinished (types), tokens
  mean / median; read 5 items per arm where arm 4 and arm 2 disagree (outputs in results/examples.md).
- Diagnosis when arm 4 loses: dNLL_long additivity check (predicted sum vs measured dNLL of the pick on 16 held-out
  traces); rank agreement of dNLL_long and the old objective with per-config cap rate across the picks.
- Coverage: the finalizer checks every registered (tier, arm) cell, distinct picks counted (fixes audit_1 blocking 2);
  missing cells = unresolved, named.

## Sanity
- Known-answer: plant one layer at 2-bit W in an otherwise fp16 model; dNLL_long must rank it above every 4-bit
  component (else the score pipeline is broken).
- engine93 batch invariance is assumed from E-0093; a smoke reruns 8 items at B = 1 and B = 24 and checks identical
  tokens.

## Cost
- Scoring: about 36 layers x (W {2,3,4} + K {2,3,4} + V {2,3,4}) = 324 teacher-forced passes over 64 traces (~6K tokens
  mean); calibration generation 64 items at fp16.
- Eval: up to 4 tiers x 5 arms + fp16 at 500 items, 16K (dedup expected). Estimate from E-0093 step-6 throughput; the
  executor stops and reports if the measured estimate exceeds 40 GPU-h.
- Hybrid stage 3 is a separate prereg after E-0090 ends.
