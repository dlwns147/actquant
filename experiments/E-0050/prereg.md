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
- Units: the 300 MATH-500 problems NOT used by E-0049 (verdict panel): thinking traces generated once by the FP
  model, teacher-forced 2048 tokens; the same 300 for free-running greedy accuracy with a 4096-token cap (thinking
  on; cap hits counted); paired by item across arms. E-0049's 200 items are used only for the sanity check.
- Units per arm: 1          # mixed per-item and aggregate rows; per-item arms carry 300 units each
- Arms (all at equal state code bytes, same quantizer, same 32 FP16 pivots chosen by GGA's preliminary step, same DP):
  uniform; GGA (faithful, E-0049); DIR (direction count x reader sensitivity); ACC (accumulated-writeback deviation x
  future-loss gradient). Bits: nominal 4 and 6.
- Scorer: E-0049's trace NLL (per token, mean per item) and math_verify greedy accuracy.
- Breakdown: state bits (4 / 6); decode position bins [0,256) [256,1024) [1024,2048); MATH-500 subject / level.
- Recorded: per item and arm: per-position NLL, greedy output text, token count, correctness; per head: the three
  scores and the bits each allocation chose; the allocation disagreement between arms.
- Sanity test (separate, on E-0049's 200 items and archived traces, never in the verdict panel): this run's GGA4 -
  uniform4 trace NLL reproduces E-0049's -0.0117 within 0.002.
- Mechanism intervention (C-0146's own prediction, separates direction from magnitude): on the 64 heads with the
  largest DIR-vs-GGA bit disagreement, on 100 verdict items' decode prefixes, two paired edits of the realized 4-bit
  writebacks: (M1) remove reversed / lost updates while holding each head's residual error norm fixed (rescale the
  remaining error to the original norm); (M2) with the SAME edit budget as M1 on that writeback (the norm of M2's change from the original writeback
  equals the norm of M1's change, within 2%), reduce the residual error magnitude while keeping the lost and reversed
  update counts exactly unchanged. Verified on the realized writebacks: M1 norm fixed within 2%, M2 norm actually
  reduced, M2 counts exact, budgets matched; the common feasible (item, head, step) pairs are fixed before any NLL is
  scored. Estimand: NLL(M1) - NLL(M2), paired by item, with a paired item-level 95% interval: upper bound < 0 supports
  direction, lower bound > 0 supports magnitude, an interval spanning 0 leaves the mechanism unresolved.
- Threshold basis: E-0049's paired SE of a GGA-uniform contrast is ~0.0006 per item mean (CI half-width 0.0012 at
  200 items); a 0.003 NLL gap is ~25% of GGA's own gain over uniform, the smallest gap that would change which score
  an allocator should use.
- Budget: <= 24 GPU-h on gs15 free GPUs (tf5 image); executor Opus <= $15.
- Where: gs15 (tools/gs15), only GPUs free at launch.
- Decision scope: this run decides whether DIR ADVANCES to C-0146's adopted task test (bounded-output reasoning and
  code, >= 2 pp macro accuracy, fewer cap hits, no 6-bit loss) and whether the direction mechanism holds; a trace-NLL
  loss rejects DIR for the trace objective.
- Actions: win -> the adopted task test (MATH-500 + a code set, larger N, its own prereg); task kill (paired 4-bit
  greedy-accuracy upper bound below 0) -> C-0146 refuted for this allocator (GGA stays). A positive 4-bit trace-NLL
  difference alone rejects only the trace prediction: when trace NLL and greedy accuracy disagree, greedy accuracy
  decides advancement (score.py then shows hold; the PI applies this rule at close).
- Review 1 issues 1-3: accepted (task-accuracy / 6-bit / cap-hit rows added and the decision scoped to advancement;
  M1 / M2 mechanism intervention added; sanity moved to E-0049's items, verdict on the 300 fresh items).
- Revision 1: 2026-12-09, before any data.
- Review 2 issues 1-3: accepted (M2 matched non-zero edit budget; trace-NLL loss no longer a kill, accuracy decides advancement; mechanism decided by the paired upper bound).
- Revision 2: 2026-12-09, review 2's fixes verbatim; locked without review 3 (no new design element).

```predictions
- {claim: C-0146, role: win, metric: trace_nll_4bit, group: DIR, vs: GGA, direction: below, threshold: -0.003}
- {claim: C-0146, role: win, metric: trace_nll_4bit, group: DIR, vs: ACC, direction: below, threshold: 0}
- {claim: C-0146, role: win, metric: greedy_acc_4bit, group: DIR, vs: GGA, direction: above, threshold: 0}
- {claim: C-0146, role: win, metric: trace_nll_6bit, group: DIR, vs: GGA, direction: below, threshold: 0.0005}
- {claim: C-0146, role: win, metric: mech_m1_minus_m2_upper95, group: all, direction: below, threshold: 0}
- {claim: C-0146, role: kill, metric: greedy_acc_4bit_upper95, group: DIR_vs_GGA, direction: below, threshold: 0}
```
  (greedy_acc rows in accuracy units 0-1; mech row: removing reversals at fixed magnitude must lower NLL more than
  shrinking magnitude at fixed reversals; cap hits are a recorded breakdown, not a row.)
