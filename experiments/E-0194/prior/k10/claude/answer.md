```
VERDICT: GO
Open loss (size unknown, so it is the first measurement): no published work sets per-head state widths
to gain a forgetting benefit. The best allocator, GGA+PW (2610.39931), treats every rounding residual as
damage, but it still leaves capped or repeating responses, and its §6 says the cause "require[s] further
study". Separately, a single global 2x decay edit cut thinking length 12–39% with no accuracy loss
(2611.40077). Nobody has measured how much of that gain a per-head width choice can capture.

Closest works:
- arxiv.org/abs/2611.40077 (2026-11), "Forget Faster, Think Shorter", HTML opened. §3: "For every
  recurrent head in every recurrent layer we set Ah ← Ah + ln κ." Limitations ask for "edits restricted
  to some layers". Shared: forgetting helps reasoning finish. Differs at step 1: it uses one global
  weight edit with FP32 state, "no rounding", and no width or budget.
- arxiv.org/abs/2612.29580 (2026-12), "Cannot Forget, Cannot Stop", HTML opened. App. A: fp32 heads are
  "chosen by the share of fp32 decode updates bf16 would discard". Table 1: the slowest 10% of heads
  remove 88% of excess budget hits. Shared: per-head width restores forgetting. Differs: 16/32-bit
  only, one fixed 10% share, no gradient term, no budget search. Its direction matters for the plan:
  coarser rounding *removes* forgetting in slow heads, so the "benefit" sign per width is not given.
- arxiv.org/abs/2610.39931 (2026-10), GGA, HTML opened. §4.2.3: "Both stages are solved by global
  dynamic programming". Eq. 8 weights residuals by a squared writeback gradient. Shared: per-head
  widths, gradient cost, budget, no task accuracy. Differs at the objective: it has no benefit term.
  Quantization is only harmful, and the shorter outputs are not attributed to forgetting.
- arxiv.org/abs/2608.27513 DAMP (2026-08), abstract only. Decay-based error retention plus quantization
  error under a storage budget. Differs: retention counts as damage, and it allocates FP16 or INT8
  key channels, not head widths.

Ids:
2611.40077 part (benefit of forgetting; step 1 width)
2612.29580 part (per-head width vs forgetting; step 2 objective)
2610.39931 part (damage term and DP = our cap; no benefit term)
2608.27513 part (decay in the criterion, as damage)
2609.30950 part (decay-driven FP16 rows; listing only)
QBitDelta researchsquare rs-12098009 part (retention-aware head bits; listing only, body would not open)
2610.29545 PACE different (retained-error head widths; listing only)
2609.38169 STEPQuant different (lifetime as damage)
2611.12127 different (bf16 vs FP32, no allocation)
2609.04098 different (weights, delta-rule forgetting explains robustness)
2610.15139 / NeurIPS173810 different (scale feedback, per layer)
2611.38968 different (uniform widths)
github inside-deltanet-hybrids different (imposed half-life, no quantization)
2611.35589, 2208.11580 different (weight knapsack)

Is the need real: yes. Low-bit state lengthens reasoning traces (2606.02011, 2611.12127, GGA §1).
Today, practitioners use GGA+PW, DAMP/PACE-style retention allocation, or fp32 for the slowest heads.
All of them minimise damage, and none exploits forgetting.

Baseline to compare with: GGA+PW-S8 at an equal budget (4B 69.83%, 9B 78.63% seven-task macro).
Also run two controls: the global κ=2 edit on top of the same codec (2611.40077) and slowest-10% fp32
(2612.29580). First check, per head and per width, whether rounding speeds or stalls effective decay.
```

Sources: [2611.40077](https://arxiv.org/html/2611.40077), [2612.29580](https://arxiv.org/html/2612.29580), [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/abs/2608.27513), [QBitDelta](https://www.researchsquare.com/article/rs-12098009/v1), [2609.30950](https://arxiv.org/pdf/2609.30950), [2610.29545](https://arxiv.org/pdf/2610.29545), [2609.38169](https://arxiv.org/pdf/2609.38169), [2609.04098](https://arxiv.org/html/2609.04098), [2611.12127](https://arxiv.org/pdf/2611.12127), [2611.38968](https://arxiv.org/pdf/2611.38968), [carrykernel](https://github.com/tomalmog/carrykernel)
