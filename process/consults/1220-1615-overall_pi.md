# PI's own analysis (written before reading Codex's), 2026-12-20 16:1x

## Where the project stands
- Goal G-80 (our own state width cost model beats published state modelling at equal bytes): NOT MET. Cycles completed: 0.
- The only result credited to us is an ALLOCATOR result, not a cost model: DP over GGA's own Eq. 8 beats the GGA+PW rule at 7 MB
  (+27.8 MATH / +37.7 Zebra, E-0168), fades at 9.1 MB (+1.5 n.s. / +3.5), reverses nominally at 10.1 MB.
- The best system (HX1017 widths + quad subtractive dither, 77.8 MATH / 85.9 Zebra at 6,998,368 B) is an earlier-found allocation
  plus a published-style codec (user G-107 is right).
- ~178 experiments, ~85 open decision records, 35+ unreconciled job lines, RESEARCH.md over budget: the record/process load is
  large relative to the one modelling question.

## What the measurements already say about the model (constraints any width cost must satisfy)
1. Failure mode = non-termination: state error explains 0.95 (MATH) / 0.91 (Zebra) of the joint cap gap (E-0176); caps are open
   thinking / loops; restoring the state moves capped -> correct. Wrong-but-finished answers are a minor channel.
2. Eq. 8 (local per-token distortion) does not order the plans that matter: HX1017 had 2.88x the Eq. 8 cost of DB7 yet +14.1/+9.8 pp;
   Eq. 8 does not order exits (E-0172). So the right quantity is NOT a first-order per-token output distortion.
3. One width exchange moves outputs (TV 0.06) but not mean quality (E-0147): single-exchange local metrics are too noisy to calibrate.
4. Codec matters through accumulation: quad (subtractive dither) >> nearest; Weyl/SR = nearest at accuracy (E-0175). Under
   subtractive dither the per-write error is white and input-independent, so error in a decaying recurrence adds in variance.
5. KV at K3 amplifies state error ~100x first-order (E-0145) but KV's own effect on caps is unresolved (MDE 3-8 pp).

## Reading
The model the data asks for is a first-passage (hazard) model: P(cap) per plan = probability that accumulated state noise pushes the
decoding trajectory across a decision boundary into a loop / never-closing think, summed over the long horizon. Under subtractive dither
this has a clean form per head h: steady-state accumulated noise variance ~ Delta_h(b)^2/12 * sum_k ||prod decay||^2 ~ Delta_h^2/(12(1-a_h^2)),
times the readout gain onto logits, compared against the token decision margin. That is exactly the B1 (accumulated growth) x B2
(boundary exposure) pair running in E-0178 -- the right test, but split into two arms instead of the product, and B1 vs the engine's own
packed state is still unbuilt.

## Proposal (PI)
1. Finish E-0178 as the ONE model test; its frozen held-out exchange-ordering check is the deciding model evidence, accuracy is verdict.
   Build the missing B1-vs-engine check before scoring.
2. Next derivation regardless of E-0178's outcome: a hazard model, cost(plan) = sum_h exposure_h * noise_h(b_h) / margin, whose
   prediction target is the CAP RATE per plan (measured, continuous across items, benchmark-free proxy = loop/no-close rate on a
   non-benchmark prompt pool), checked on held-out plans incl. HX1017/DB7/R6/G7 ordering before any DP.
3. E-0177 (native published controls) finishes: needed for any claim regardless.
4. Stop all non-model branches (selectors, rounding variants, engine speed beyond the 6k bar, KV) until a model passes a held-out check.
5. Housekeeping: reconcile old jobs, close stale decisions, shrink RESEARCH.md; disk at 98 %.
6. Paper skeleton now: (i) allocation beats rule at tight budgets, (ii) state error causes non-termination (causal restore), (iii) dither
   in a recurrent loop -- so that a winning model drops into a frame.
Risk: the hazard model may need per-item trajectory info that a static per-head plan cannot use; then the honest gain ceiling is the
allocator + codec, and the contribution shifts to the causal account.
