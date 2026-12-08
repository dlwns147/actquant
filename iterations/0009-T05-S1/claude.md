Status: I've read the charter, directives, ledger and the C-0033 context. Writing the S1 proposals now.

# S1 Diagnose: thread T05, C-0033 (search seeds select distinct near-ties)

## Summary
C-0033 claims that if the fixed-budget stage-2 search (the archive search that produced the J-minimum pick `s0le`) is re-run with a different random seed, it would pick a materially different Qwen3 allocation with an indistinguishable J score and a different benchmark score. Part of this is already known. The MAD study (G-0112) found that pairs of configs with tied J differ by a mean of 1.10 macro points, while random pairs differ by 1.08 [OBS:context/LEDGER.md]. G-0123 found an in-band arm only 0.001 ln J from the minimum that lost 2.54 macro at 4.548 GiB [OBS:context/LEDGER.md]. So "J near-ties differ on the verdict" is already observed. What nobody has measured is whether the **search itself** is seed-unstable, meaning `s0le` is one draw from a distribution of picks rather than a converged optimum. That matters for the charter in two ways: it bears on whether a better search **method** could help, and it sets the noise floor any prospective selection trial has to beat. I propose one CPU-only diagnostic and one GPU seed re-run, ranked in that order. I'm moderately confident the CPU diagnostic alone will move the prior a lot.

A flaw in the claim as written: its prediction of a verdict span of at least 1 macro point does not tell C-0033 apart from "seeds converge, and the verdict is just noisy". This is because random config pairs already differ by about 1.08 macro [OBS:context/LEDGER.md] and item-half reliability is 0.84 [OBS:context/LEDGER.md]. The verdict threshold has to be stated relative to verdict re-score noise (see P2) [INFER].

## Competing hypotheses
| id | Statement |
|---|---|
| H-NT (C-0033) | Seeds reach **different allocations** whose J values are within J's document noise (about 0.02 ln J, G-0117), and whose verdicts differ beyond verdict noise. |
| H-CV | Seeds **converge**: their picks lie within the allocation spread of re-scoring noise, and `s0le` is stable. |
| H-UC | The search is **under-converged**: seeds reach different allocations whose J values are *resolvably* different (more than 0.02 ln J apart). This would be a search-method gap, not a metric tie. |
| H-VN | The picks differ in allocation and tie on J, but their verdict differences stay **within verdict re-score noise**. The tie is real, but nothing in it is worth searching for. |

---

## P1 (top): Pick stability under J's own noise, plus near-tie geometry in the existing archive (CPU only, 0 GPU-h)

**Target:** C-0033 (prior check). It also gives the null distribution that P2 needs.

**Nearest previous attempts:**
- Rashomon R1/R2 (G-0106/G-0107) and MAD (G-0112) *selected* configs inside the J band.
- G-0117 measured the document-noise floor only to set a stopping rule.

This proposal selects nothing. It measures how stable the archive argmin is and how the near-tie set is shaped. It is not a selector, so no retrospective oracle bound is required [INFER].

**What is measured.** This uses the per-document J values stored in the archive `iter_200.stats` (10,520 configs). If they are not stored per document, that is the first thing to check. For each of the 10 budgets:
1. Run a document bootstrap of J (resampling the 16 gov_report documents, B = 2000) and record **P(argmin = c)** for every feasible config. The summary statistic is the effective number of picks, exp(entropy).
2. Define the band of configs whose bootstrap probability of being the argmin is at least 1 %. Compute the **within-band allocation dispersion**, measured in within-budget allocation standard deviations as C-0033 defines them, over the axes W bits, K/V bits and group sizes, and ThinK keep.
3. Use the search trace to find the round at which each band member was first found. This shows whether band members come from different trajectories or from the late rounds 149–174.

| Outcome | H-NT | H-CV | H-UC | H-VN |
|---|---|---|---|---|
| Effective number of picks at 5.155 / 5.762 GiB | >3 | about 1 | about 1 (a clear argmin), but the band is sparse | >3 |
| Band dispersion | >0.3 SD | <0.1 SD | not applicable | >0.3 SD |
| Band members' origins | many rounds | one neighbourhood | the argmin was found late, with large J gaps before it | many rounds |

P1 cannot tell H-NT from H-VN. P2 does that. P1 does tell H-CV and H-UC apart from the tie hypotheses, which is enough to decide whether P2 is worth its cost [INFER].

**Smallest setup:** existing stats only. CPU job on cpu-max10.
**Sanity check:** a synthetic archive where one config is separated by 10× the noise floor must give an effective pick count of about 1. A synthetic archive with 5 configs that have identical per-document J must give about 5.
**Cost:** 0 GPU-h, under 1 CPU-hour.
**Ledger effect:**
- Effective picks about 1 and dispersion below 0.1 SD at both targets: mark C-0033 as weakened (H-CV favoured) and drop P2.
- Effective picks above 3 with high dispersion: C-0033 gains reasoning-level support and P2 goes ahead.

Either way, the result goes in as a new observation for T04 (calibration-draw sensitivity) and main (prospective trial noise floor).

## P2: Seed re-run of the stage-2 search plus verdict re-score noise (≈55 GPU-h, below the 64 GPU-h cap)

**Target:** C-0033, H-NT versus H-CV, H-UC and H-VN.
**Nearest previous attempt:** G-0093 (stage-2 search, 50 × 200). A different search seed has never been run. Directive 11-24 fixes the budget at 50 × 200, and this re-run keeps it unchanged.

**What is measured.** Run one new stage-2 seed on Qwen3-8B at 16K, using the identical procedure and budget. The ledger records 31–48 GPU-h per model. A single run gives picks at all 10 budgets. For the new picks at 5.155 and 5.762 GiB, measure:
- (a) the allocation distance from `s0le` in within-budget SD;
- (b) the J gap from `s0le` against the 0.02 ln J noise floor, with a document-bootstrap CI;
- (c) the HELMET-200 plus LongBench-16K 8-family macro on the **existing** verdict items. This is labelled diagnosis only, and no pick is adopted from it.
- (d) **Verdict re-score noise:** re-run `s0le` at both targets on the same items and GPU type, which measures the run-to-run spread of the macro.

| Outcome | H-NT | H-CV | H-UC | H-VN |
|---|---|---|---|---|
| Allocation distance | >0.3 SD | <0.1 SD | >0.3 SD | >0.3 SD |
| J gap vs 0.02 noise floor | within | within | outside | within |
| Macro gap vs (d) noise and the random-pair baseline (1.08) | larger than both | none | any | within noise |

**Smallest setup:** 1 seed instead of 3. Three seeds would need about 100–145 GPU-h, which exceeds the 64 GPU-h cap. A second seed should be its own experiment and only if this one is ambiguous.
**Sanity checks:**
- Before the full run, replay 2 rounds with the archive seed. They must reproduce the archived J of the configs they evaluate, to within the stored precision.
- Re-scoring `s0le` J must match the archive within 0.005 ln J.

**Cost:**
- Search: about 31–48 GPU-h on L40S.
- Verdict: 2 new picks plus 2 `s0le` re-scores at about 4.4 A100-h each. This is extrapolated from 8 configs costing about 35 A100-h in the power check [OBS:context/PROJECT_recent.md].
- Total: about 50–57 GPU-h.

**Ledger effect:**
- H-NT pattern: C-0033 is supported for one seed at one model, which bears on the main thread's trial design.
- H-UC pattern: open a search-method question (the search has not converged at 50 × 200) and hand it to S3.
- H-CV or H-VN: send C-0033 to the graveyard with a revive_if condition of "a second model shows a nonzero effective-picks band".

## Dropped
- **Verdict-scoring archived in-band configs:** MAD (G-0112) and G-0123 already did this, and all four hypotheses predict the same answer.
- **Three-seed design:** over the per-experiment cap, and 1 seed plus a noise control answers the same question.

## Why the top proposal beats the others
P1 costs nothing on GPU, runs in under an hour, and can rule out H-CV and H-UC outright. If `s0le` turns out to be a clear, stable argmin under J's own document noise, the 55 GPU-h seed re-run becomes pointless. If it is unstable, P1 gives P2 its null distribution and its success threshold. In terms of information per GPU-hour, it is far ahead.

```brief
Thread T05 tests claim C-0033: re-running the fixed-budget allocation search with a different random seed would pick a quite different Qwen3 configuration with the same prose-fidelity score (J) but a different benchmark score. Two parts are already known. Configurations tied on J differ by about 1.1 macro points on the benchmarks, but random pairs differ by about the same (1.08). An in-band arm only 0.001 ln J away lost 2.54 points at 4.548 GiB. What has never been measured is whether the search itself is seed-unstable. As written, the claim's prediction ("at least 1 macro point of spread") cannot tell this apart from ordinary benchmark noise, so the threshold has to be stated against measured re-score noise.
Top proposal (CPU only, no GPU): bootstrap the 16 J documents over the existing 10,520-config archive. This measures how often each config would be the J-minimum pick and how spread out the near-tied configurations are. If the current pick (s0le) is a clear, stable minimum, the claim is weakened and the expensive test is skipped.
Second proposal (about 55 GPU-hours, below the 64 GPU-hour cap): one new search seed at the unchanged 50 x 200 budget. Its picks at 5.155 and 5.762 GiB are scored on the existing benchmark items for diagnosis only, next to a repeat scoring of s0le that measures benchmark re-score noise. The two possible results point different ways. Different picks with a resolvably different J would mean the search has not converged, which is a search-method gap. Different picks with tied J and a benchmark gap larger than the noise would support C-0033.
Support so far: reasoning only for the seed instability, plus logged observations that J-tied configurations differ on the benchmarks. We don't know yet whether the search is seed-stable; the CPU bootstrap is the cheapest way to find out.
```