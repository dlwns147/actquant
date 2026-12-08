# E-0050 — Update-direction score vs faithful GGA for recurrent-state bit allocation (C-0146, T-4)

- Id: E-0050
- Gap: GGA (arXiv:2610.39931) allocates GDN recurrent-state bits by a gradient-weighted snapshot residual; E-0049
  reproduced its gain over uniform at equal bytes (trace NLL -0.012) but found it WORSE in the first 256 decode steps
  and best after step 1024, a position profile a snapshot-residual score does not model. arXiv:2610.15709 shows that
  lost / reversed small updates under rounding drive state-quantization damage but derives no allocation score.
- Estimand: paired difference in teacher-forced thinking-trace NLL (and greedy accuracy) between the allocation chosen
  by the direction score and the allocation chosen by faithful GGA, at equal state bytes, Qwen3.5-4B, 4 and 6 bits.
- Hypothesis: a head's damage is set by the share of its decode-time updates that rounding loses (below half a
  quantization step) or reverses, weighted by the reader's sensitivity along the key directions; an allocation chosen
  by this count (estimated on unlabeled free-running decode, no gradients) beats GGA at equal bytes, most where GGA is
  worst (early decode steps).
- Rival mechanism: (R1) GGA is right and the direction count is a noisier proxy of the same residual: direction <= GGA
  everywhere; (R2, Claude gate) accumulation, not direction, explains the position profile: a score = accumulated
  quantized-writeback deviation x future-loss gradient (no direction term) matches or beats the direction score.
- Code change: new (experiments/E-0050/code; the quantizer, pivots, DP allocator and calibration are E-0049's,
  unchanged; only the per-head score differs between arms).
- Inputs: Qwen3.5-4B (gs15 /SSD/actquant_rloop/models), E-0049's code and calibration recipe (32 x 2048 wikitext
  train), MATH-500 (fresh 200 problems disjoint from E-0049's 200 where possible; else the remaining 300), fresh
  synthetic lookups (seed 500501).
- Units: 200 MATH-500 problems (thinking traces generated once by the FP model, teacher-forced 2048 tokens) + the same
  200 for greedy accuracy (thinking off); paired by item across arms.
- Units per arm: 200
- Arms (all at equal state code bytes, same quantizer, same 32 FP16 pivots chosen by GGA's preliminary step, same DP):
  uniform; GGA (faithful, E-0049); DIR (direction count x reader sensitivity); ACC (accumulated-writeback deviation x
  future-loss gradient). Bits: nominal 4 and 6.
- Scorer: E-0049's trace NLL (per token, mean per item) and math_verify greedy accuracy.
- Breakdown: state bits (4 / 6); decode position bins [0,256) [256,1024) [1024,2048); MATH-500 subject / level.
- Recorded: per item and arm: per-position NLL, greedy output text, token count, correctness; per head: the three
  scores and the bits each allocation chose; the allocation disagreement between arms.
- Sanity test: GGA arm reproduces E-0049's gga4 - uni4 trace NLL on the overlapping items within 0.002.
- Threshold basis: E-0049's paired SE of a GGA-uniform contrast is ~0.0006 per item mean (CI half-width 0.0012 at
  200 items); a 0.003 NLL gap is ~25% of GGA's own gain over uniform, the smallest gap that would change which score
  an allocator should use.
- Budget: <= 24 GPU-h on gs15 free GPUs (tf5 image); executor Opus <= $15.
- Where: gs15 (tools/gs15), only GPUs free at launch.
- Actions: win -> C-0146 supported pending audit: DIR replaces GGA as the state-bit price; next, the joint W / KV /
  state allocation on hybrids; kill -> C-0146 refuted (GGA stays), record whether ACC explains the position profile.

```predictions
- {claim: C-0146, role: win, metric: trace_nll_4bit, group: DIR, vs: GGA, direction: below, threshold: -0.003}
- {claim: C-0146, role: win, metric: trace_nll_4bit, group: DIR, vs: ACC, direction: below, threshold: 0}
- {claim: C-0146, role: kill, metric: trace_nll_4bit, group: DIR, vs: GGA, direction: above, threshold: 0}
```
