# Round 16 — Claude (sealed; gap-finding, no PoC; written before reading R16_codex.md)

## 1. Observations (numbers from the record; R = robust, F = fragile)
O1 (R) Prose fidelity and task outcome disagree specifically at mid budgets.
- J, TR, S, H3 and D (5 readings, 3 mechanisms) all rank the knapsack below s0le at 5.155 / 5.762, yet the knapsack wins +0.87 [0.11, 1.60] / +1.06 [0.38, 1.75].
- At 4.548 / 5.357 the same readings agree with the verdict.
O2 (R) Calibration-family wins do not transfer to other families.
- The best near-cap pool members beat the knapsack on RULER (+0.71 / +1.09) and LongBench-E (+2.62 / +3.02).
- The prbf picks lost on the 8-family verdict (-1.07 / -1.41).
- AUDIT1: lower J lost 44-56 % of pairs in every family.
O3 (R) Failures are task-specific output events, not graded degradations:
- json_kv suffix copy errors with the first token right (69 / 178);
- qasper bare 'unanswerable' (knapsack 60 / 178 vs s0le 4);
- TREC valid-but-wrong labels (same 3 tokens);
- code restarts; re-rank list-length swings.
O4 (R) At 4.548 the 8-family macro hides opposite task effects (json_kv +19, qasper -10, code -5); the macro tie is a trade.
O5 (F) Length: Llama's lead grows 16K -> 32K -> 64K (+1.29 / +2.77 / +3.17 HELMET); Qwen3 shows four clear 32K losses, concentrated in recall; J's lead over the knapsack vanishes at 16K held-out gov_report from 5.357 up.
O6 (F) A model-agnostic price fails: Qwen3 and Llama have opposite estimated attention-W prices (+0.33 / -0.35); one price table cannot serve both models.
O7 (R) Reference-free context metrics invert: crossed-context M scores quantized configs ABOVE FP16 (0.77-0.89 vs 0.797) as own-span log-prob falls from -63 to -80. Losing local predictability increases reliance on distant context.
O8 (R) Measurement: per-budget verdict CI half-width ~1.06 (Qwen3); a perfect metric reaches ~0.95 concordance on the 19-pair panel; 40 configs have judged ~30 metrics.
O9 (R) Generator: no metric-free sample was ever verdict-scored; every verdict-scored pool is J- or metric-shaped. The oracle over five independent arms loses by 1.01 / 0.92.
Selection effects I see in my own list: O1, O3 and O4 come from where we chose to look (the two losing cells plus 4.548). O2 and O9 come from how pools were built. O5 and O6 are the least shaped by our choices.

## 2. Research gaps (verified literature; abstracts / snippets read, full texts not)
G1. Capability failure ORDER under compression.
- Wang & Bagci 2611.11695: short-answer abilities degrade in a shared order across damage methods (median rho 0.875-0.90 within model), associated with intact answer margin, answer frequency and answer format. The order did NOT hold across models under GPTQ, nor for long-form tasks.
- Gap: no mixed-precision ALLOCATION work uses a capability-order model, and none studies it for long-context (16K+) tasks or for joint W / KV / pruning allocation.
- Our O3 / O4 / O6 are exactly where it fails or is untested: long context, cross-model, mixed answer formats.
G2. Distributional vs representational damage.
- Thomas 2608.11786 (Language-Conditional Dequantization): perplexity-level damage is correctable at any depth; downstream accuracy only when the error sits near the output. Early-depth errors propagate and resist local correction (Llama), late-depth ones do not (Qwen). The double dissociation is the evidence.
- Gap: allocation searches (EvoPress 2410.14649, AMQ 2509.12019, TASA 2607.00908, TAQ 2511.06516, task-aware QUBO 2609.22238) price modules by perplexity / KL / gradient sensitivity. None separates the DEPTH at which an allocation leaves its error, nor prices the propagation regime.
- This bears on O1 (J sees distributional damage) and O6 (Qwen and Llama differ in where errors propagate).
G3. The perplexity illusion and the calibration mix.
- TASA 2607.00908: perplexity-based layer importance has little rank correlation with reasoning-relevant importance; target-only calibration data hurts, general data stabilises (an alignment-diversity tradeoff).
- Gap: TASA is weight-only, short-context, and calibrated on task data. Nothing addresses W + KV + pruning at long context without task data (our rule).
G4. Long-context degradation grows with length.
- Mekala et al. 2505.20276 (EMNLP 2025): 4-bit losses grow with input length on retrieval; the authors hypothesise RoPE rounding accumulation.
- KV Pareto 2512.01953 enumerates W + KV settings on LongBench but does not search per-layer allocations.
- Gap: no length-scaling model of allocation damage that predicts which modules matter more at longer contexts (O5). Our earlier EVR length law was mathematically wrong; the gap remains.
G5. Instance-level vs aggregate equivalence.
- 2607.08734 (Illusion of Equivalency) and 2609.18005 (a calibrated instrument; answer flips + KL as complements).
- Gap: none ties instance-level flip structure to an allocation objective. Our flip readings closed, so this gap may not be productive here.

## 3. Hypotheses (derived; ranked by expected value for the goal)
H-A (from O1, O6 + G2 theory): the knapsack's mid-budget advantage is a DEPTH-PROPAGATION effect.
- Allocations that leave error in layers whose errors propagate (model-specific: early in Llama, other depths in Qwen) damage representational, task-level computation while the final-logit (distributional) error stays small. J, TR, S and D read final-layer distributions and so miss it.
- Predicts what the alternatives do not:
  - (i) the s0le-vs-knapsack difference in a REPRESENTATION-level reading (e.g. linear probes or CKA of intermediate states against FP16) appears at mid budgets with the verdict's sign, while final-logit readings show the opposite sign;
  - (ii) the depth profile of that difference differs between Qwen and Llama in the direction G2 reports.
- Falsified if representation-level deviations at the mid budgets rank the configs the same way J does.
- Caveat: PRISM feature geometry (Nov 27) and lens JSD (Nov 9) were closed. The test must be depth-RESOLVED, not one geometry score, and its novelty against those rows must be argued.
H-B (from O3, O4 + G1): task outcomes depend on answer frequency and format.
- Failures concentrate on rare-token, closed-format answers (UUID suffixes, numeric labels '42' / '134', 'unanswerable').
- Allocations that protect rare-token prediction circuits (plausibly MLP key-value memories, Geva 2012.14913) win those tasks, while J on prose is dominated by frequent tokens.
- Predicts: prose-token errors binned by unigram frequency show the knapsack better on the rarest bin and worse on frequent bins.
- Falsified if no frequency bin reverses the J order.
- Risk: frequency weighting of J is a closed reweighting. This is a mechanism hypothesis, and its use as a metric would need a non-J form.
H-C (from O5 + G4): what is mispriced grows with length.
- The modules whose damage grows fastest with context (K precision, attention W) are under-priced by a 4K objective. The sign of the s0le-vs-knapsack difference should move monotonically with length (Qwen recall losses at 32K).
- Falsified if the per-family difference is length-flat over 16K-64K.
- Partly measured already (O5). Earlier length laws failed 3/6 (Nov 4), so the bar is high.
H-D (from O2, O8, O9): the barrier is irreducible.
- The 8-family macro at mid budgets is a sum of trades whose sign depends on family weights (R8). No benchmark-free scalar can rank it, and the right object is a family-vector Pareto set.
- Falsified by any frozen benchmark-free scalar that wins a prospective trial at both mid budgets.
Ranking: H-A first. It is mechanistic, model-dependent in a predicted way (it explains O6), backed by fresh external evidence (G2), and not a J reweighting. H-B second. H-C has prior failures. H-D is the null that every proposal must beat.
