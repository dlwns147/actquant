# S1 Diagnose — Thread T04 (C-0032: does the AWQ calibration draw change the paired gap?)

## Summary

This thread tests C-0032. The claim is that changing the calibration sample for activation-aware weight quantization (AWQ), with everything else held fixed, can reverse the archived lead of the knapsack baseline over `s0le` (the prose-fidelity J-search pick) at the two budgets where the knapsack wins: 5.155 and 5.762 GiB. All three proposals below are diagnostics. None proposes a method.

The best next step is a staged experiment with a gate:
- **Stage 1 (logit-only):** re-quantize both unchanged allocations under three calibration draws, and measure per-item gold log-probabilities on the tasks that carry the gap.
- **Stage 2 (full verdict):** run only if Stage 1 shows that draw-induced variance is comparable to the gap between the two arms.

I am moderately confident this is the highest-value use of GPU time for this thread. If the gap moves with the draw, every archived "knapsack wins" cell, and C-0003's ceiling on how well a fixed set of choices can do, would be partly calibration noise. That changes the picture for every other thread. If it does not move, C-0032 dies cheaply.

**One rules question the PI should confirm (not blocking).** The proposals re-quantize the knapsack's allocation, unchanged, with a different AWQ calibration sample. They do not seed from its allocation, swap parts, build hybrids or match allocations. Both arms get the identical procedural change, so I read this as an "unchanged comparator under a common procedure perturbation" and as allowed. It is still a new use of the knapsack config, so I flag it.

## Context and nearest previous attempts

- **Claim under test, C-0032.** It predicts that across 3 matched draws per target, the paired gap (knapsack minus `s0le`, 8-family macro) has a standard deviation of at least 0.7 macro points and changes sign at one or both targets. It is falsified if the standard deviation is below 0.3 points and the sign is stable at both targets. `[OBS:knowledge/claims.jsonl]`
- **Archived gaps** (single draw, enlarged verdict, paired 95 % CI): +0.87 [+0.11, +1.60] at 5.155 and +1.06 [+0.38, +1.75] at 5.762. `[OBS:CHARTER.md §4]` These CIs come from resampling items only. They contain no calibration-draw variance. `[INFER]`
- **Nearest previous attempts:**
  - FAC (Fisher-aligned calibration, Dec 1, LEDGER) changed the calibration tasks used to *price a metric*, not the AWQ calibration sample of the quantizer. It was closed for transfer failure. It does not cover this question. `[OBS:context/LEDGER.md]`
  - `jkqk` (Dec 2, graveyard G-0144) noted in passing that changing q/k bits "also changed the AWQ scale tuple". So AWQ scales are known to be config-dependent, but their sensitivity to the calibration sample was never measured. `[OBS:knowledge/graveyard.jsonl]`
- **Graveyard check.** No graveyard entry covers AWQ calibration-draw variance. Nothing is being revived.
- **Literature.** RESEARCH.md lists two calibration-sensitivity studies (arXiv:2311.09755, arXiv:2405.20835), recorded as verified in an earlier iteration. I did not re-verify them this session, so they stay out of any refs block. Per that record, neither measures a paired allocation gap. `[OBS:RESEARCH.md]`
- **Unknown:** the AWQ calibration setup in the codebase (source corpus, number of samples, sequence length, seed). I could not read `/login2-data/leesangjun/SJ/actquant/search` this session without approval. The cheapest check is to grep the AWQ entry point for the calibration loader and seed. This is a prerequisite for all three proposals, because "matched draw" means "same corpus and size, different seed (disjoint samples)".

---

## Proposal 1 (top): staged calibration-draw replication of the two target pairs

**Target.** C-0032. It also bears on C-0003 (the five-configuration ceiling): calibration noise would inflate how decisive the archived "oracle loses by 1.01 / 0.92" result looks.

**Design.**
- **Arms:** 2 arms (`s0le` pick, knapsack final), each with its archived allocation unchanged, at 2 targets (5.155 and 5.762 GiB).
- **Draws:** 3 AWQ calibration draws per arm, from the same corpus, sample count and length as production, with disjoint samples chosen by seed. Draw 0 is the archived quantization.
- **Pairing:** draw *d* is shared by both arms, so the gap is paired within a draw.
- **New quantized models:** 2 targets × 2 arms × 2 new draws = 8, plus 1 replay of draw 0 for the sanity check.
- No verdict data enters calibration. Verdict items only judge. `[INFER]`

**What is measured.**
- **Stage 1 (logit-only, gated):**
  - Per-item gold-span log-probability and the top-1 decision margin on the tasks that carried the archived gap. These are TREC coarse/fine (which survived taskwise Holm correction at 5.155 and 5.762, per G-0141) and `json_kv`, plus all other HELMET-200 and LongBench-16K items that support logit scoring.
  - Two quantities from those readings: the between-draw within-arm variance of per-item margins, and the between-arm difference, both item-paired.
- **Stage 2 (full verdict, only if the gate passes):**
  - The full HELMET-200 + LongBench-16K verdict for the 8 new models: per task, per budget, with generated tokens and logits.
  - The paired gap per draw, its standard deviation across the 3 draws, and its sign.
- **Additionally:** how often individual items flip between draws within an arm, compared with how often they flip between arms within a draw.

**Predictions.**

| Observation | C-0032 true (draw-sensitive gap) | C-0032 false (gap is an allocation effect) |
|---|---|---|
| Stage 1: draw-to-draw change in arm-mean gold log-prob on TREC, compared with the arm difference | Comparable: ratio ≥ 0.5 | Small: ratio < 0.2 |
| Stage 1: per-item flip rate within an arm vs between arms | Within-arm flips ≥ half of between-arm flips | Within-arm flips ≪ between-arm flips |
| Stage 2: SD of the paired macro gap over 3 draws | ≥ 0.7 points | < 0.3 points |
| Stage 2: sign of the gap at 5.155 and 5.762 | Reverses at ≥ 1 target | Knapsack ahead in all 3 draws at both targets |
| Per-task pattern | TREC / `json_kv` swings dominate the variance | Per-task deltas stable across draws |

**Gate.** Stage 2 runs only if the Stage 1 ratio is ≥ 0.2, i.e. not clearly allocation-dominated. If the ratio is < 0.2, C-0032 is recorded as weakened on logit evidence, and the 8 full verdicts are saved.

**Known-answer sanity checks.**
1. Re-quantizing with draw 0 must reproduce the stored model bit-for-bit, or at least reproduce the stored gold log-probs. The reference is `json_kv` at 4.548, `s0le` −6.06; the earlier L40S re-measurement gave −6.10. A tolerance of about 0.1 nats is consistent with that. If this fails, the AWQ path is not deterministic and nothing downstream can be interpreted.
2. The FP16 model is identical across "draws", because no quantization is applied. Its per-item flip rate must be 0.

**Cost** (estimates, A100-80GB):
- **Stage 1:** 9 quantizations plus logit passes, about 0.3–0.5 A100-h per model, so about 4–5 A100-h in total. The logit-pass cost is assumed from probes of similar size in PROJECT_recent; I have not timed it.
- **Stage 2:** about 2.75–3 A100-h per model for the full verdict. This is inferred from the 12-01 entry, where two hybrids' near-full verdict was registered at about 5.5 A100-h. So 8 models need about 24 A100-h.
- **Total:** at most about 30 A100-h, under the 64-GPU-h cap.

**What each outcome changes.**
- **SD ≥ 0.7 and a sign flip:** C-0032 becomes "supported (one experiment)". The archived 5.155 / 5.762 knapsack wins cannot be distinguished from calibration noise. C-0003 and the threads that read archived single-draw gaps must be reinterpreted: T01 and T02 (TREC coarse mechanisms) and C-0023 (power). The verdict protocol would need to average over calibration draws. This is a protocol change for the PI, and the next stage is S2 or an escalation, not a method.
- **SD < 0.3 with stable signs:** C-0032 is falsified and goes to the graveyard. Its `revive_if` should be "a different calibration corpus or a larger sample-size change shows draw sensitivity". This strengthens the reading that the knapsack's lead is an allocation effect.
- **In between:** report the measured SD as a nuisance-variance estimate for C-0023's power calculation. That is still useful.

---

## Proposal 2: draw sensitivity of the quantized weights themselves (no verdict)

**Target.** This addresses the mechanism behind C-0032: is the draw effect concentrated where the two allocations differ?

**What is measured.** For the same 2 arms × 2 targets × 3 draws:
- the per-linear relative change in AWQ scales and in the dequantized weights between draws;
- broken down by layer type (attention q/k/v/o, MLP gate/up/down) and by bit-width;
- compared with the between-arm weight difference on the layers where the arms share a bit-width.

**Predictions.**

| Observation | C-0032 true | C-0032 false |
|---|---|---|
| Between-draw weight perturbation at low bit-widths (3–4 bit) compared with higher bit-widths | Large, and concentrated in the low-bit MLP layers where the arms differ (gate/down for `s0le`, up for the knapsack) | Small everywhere relative to the quantization error itself |
| Asymmetry between arms | The arm with more low-bit layers is perturbed more | Similar, small perturbations in both arms |

**Known-answer sanity checks.** Draw 0 compared with itself must give 0. A layer kept at FP16 or 8 bits should show near-zero change.

**Cost.** This reuses Proposal 1's quantized models. On its own it is about 2 A100-h of quantization plus CPU analysis.

**Value and limits.** It explains *where* draw noise could enter, but it cannot show that any verdict changes. It is a cheap add-on to Proposal 1, not a substitute for it.

**Ledger effect.** It would add an observation-type claim about where AWQ draw noise is concentrated. That would inform C-0034 (key precision), if key projections turn out to be draw-sensitive.

---

## Proposal 3: draw noise relative to differences across the whole J archive (logit-only, broader)

**Target.** C-0032's generality: are archived verdict differences in general within calibration noise, not just for the two target pairs?

**Design.**
- Take the five knapsack-independent arms with verdicts (the C-0003 pool) at 5.155 and 5.762 GiB.
- Add one new draw per config.
- Compare the change in per-item gold log-prob between draws with the archived differences between configs.

**Predictions.** If C-0032 is true, the between-draw change is at least 0.5 × the typical between-config difference, and the C-0003 oracle ranking reshuffles. If C-0032 is false, the change is below 0.2 × and the ranking is preserved.

**Sanity check.** Same as Proposal 1: the draw-0 replay must reproduce the stored log-probs.

**Cost.** About 10 configs × 0.4 A100-h, roughly 4–5 A100-h.

**Ledger effect.** It would directly bound C-0003's reliability. It does not test the knapsack-vs-`s0le` sign, which is the actual C-0032 prediction, so it is a secondary measurement.

---

## Why the top proposal beats the others

- **It is the only one that tests C-0032's stated prediction.** That prediction is the standard deviation and sign of the paired macro gap. Proposals 2 and 3 measure proxies that every hypothesis can accommodate unless verdict data is added.
- **Its gate keeps the expected cost low.** About 5 A100-h of logit readings decides whether the 24 A100-h verdict stage is worth running.
- **Either outcome has consequences beyond this thread.**
  - A sign reversal would mean the two "losses" that drove about 100 failed metric attempts may partly be calibration noise. That matters to every thread and to the success criterion.
  - A stable gap kills C-0032 and strengthens the allocation-effect reading used by T01, T02 and T06.
- **Proposal 2 can ride along at near-zero marginal cost.** It reuses the quantized models, so I recommend running it inside Proposal 1.

## Parking lot

- If draw sensitivity is confirmed, averaging verdicts over calibration draws would be a protocol change for the success criterion. That is a PI decision, out of this thread's scope.

```brief
This thread asks whether the archived knapsack win over our prose-fidelity search pick (+0.87 macro points at 5.155 GiB and +1.06 at 5.762 GiB, each from a single calibration run) could flip if only the weight-quantization calibration sample changed. That is hypothesis C-0032 (the calibration draw changes the paired advantage). It is untested, and supported by reasoning only. The archived confidence intervals reflect only which benchmark items were drawn, not which calibration sample was used.

Top proposal: re-quantize both unchanged allocations at both target budgets with two new calibration samples, drawn from the same corpus at the same size with a different seed. Step one is a cheap logit-only reading of about 5 A100-hours: per-item gold-answer log-probabilities on TREC, json_kv and the other scoreable items. The full benchmark verdict, about 24 more A100-hours, runs only if the calibration-induced change is at least 20 % of the difference between the two configurations. Sanity check: re-quantizing with the original sample must reproduce the stored json_kv log-prob of about -6.06.

Outcomes:
- The gap varies by at least 0.7 points across samples and flips sign. Then the two knapsack wins that drove the last ~100 failed metric attempts may partly be calibration noise, and the verdict protocol should average over calibration samples.
- The gap varies by less than 0.3 points with a stable sign. Then C-0032 is dropped, and the knapsack lead is an allocation effect.

Please confirm one rules point: re-quantizing the knapsack's allocation unchanged, with the same new calibration sample given to both sides, counts as fair use of an unchanged comparator.

We don't know yet how the codebase sets up calibration (corpus, sample count, seed). The cheapest check is to read the AWQ loader before registering.
```