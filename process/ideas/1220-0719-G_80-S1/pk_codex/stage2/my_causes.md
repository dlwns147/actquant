## What failed

E-0169 assumed that replaying a bf16 reasoning prefix would expose the width allocation’s effect on finishing. Instead, DB7 and HX1017 tied at 869/1,024 missing exits. The Eq. 8 tie-break selected DB7. The forecast underestimated HX1017 by **12.04 pp on MATH and 10.81 pp on ZebraLogic**.

The first visible failure in `mathtrain|algebra|1026` and `1083` is continued checking after reaching the correct result. The reverse happens on `1003` and `1037`, where HX1017 caps. Finished-answer accuracy stays near 97% for both plans. Similar head-growth slopes weaken a simple norm-growth explanation. The easiest and hardest ZebraLogic grids leave little room for either mechanism to move accuracy.

**Closed quantity:** the static per-head width vector. S1 requires that output. The open question is which information establishes a head’s importance and when it must be observed.

I take the distinction between **incidence and latency** from [statistical mixture cure models](https://search.r-project.org/CRAN/refmans/smcure/html/smcure.html). Here the event is natural completion. A capped generation could have entered a persistent checking loop or could simply be progressing more slowly. The existing endpoint counts cannot distinguish them.

## C1 — Early entry into persistent checking

Eq. 8 prices individual writeback errors on a reference trajectory. A head that preserves the fact that a check has already succeeded can have little reference-path cost. Giving it too few bits could erase that information. The model then generates another verification, whose text reinforces the same behavior. Once established, this feedback can persist through the remaining allowance.

Teacher midpoint replay replaces the generated history in which this behavior developed. That explains why the empty-history gap of 3.223 pp disappears under conditioning. The outside principle is to identify **entry into a persistent state** from self-generated histories.

**Prediction.** Assume allocation changes the fraction entering persistent checking while leaving the completion-time distribution of the remaining population unchanged. At the token position by which half of DB7’s eventual MATH finishers have finished, HX1017 should have finished **34.17%** of all rows, calculated as \(0.5(100-31.67)\). On ZebraLogic the corresponding prediction is **39.93%**, from \(0.5(100-20.15)\).

The paired natural-finish timestamps would refute this model if the normalized completion curves separate systematically. `1026` and `1083` fit repeated checking. The reverse cases require stochastic entry under either plan. The excerpts cannot establish when entry occurred or whether it was persistent.

**Share — guess.** Potentially the full 14.09/9.80 pp. No persistent-loop fraction has been measured.

## C2 — Repeated delay at each opportunity to finish

A different possibility is that the compressed state still records progress, but repeatedly weakens the transition from reasoning to finalization. Eq. 8 gives little protection to small, consistently directed changes at these transitions. Each missed opportunity consumes additional tokens. Longer self-generated histories expose more opportunities for delay. The relevant information is the **conditional rate of finishing while still reasoning**, following [proportional hazards analysis](https://stat.ethz.ch/R-manual/R-devel/library/survival/html/coxph.html).

**Prediction.** Suppose HX1017 multiplies DB7’s instantaneous completion rate by a constant within each task. The MATH rate multiplier implied by the endpoint is \(\log(0.3167)/\log(0.4645)=1.50\). At the same DB7 halfway position, HX1017 should therefore have finished \(1-(1-0.5355/2)^{1.50}=37.3\%\). ZebraLogic gives a multiplier of 1.33 and **43.6%** finished. Both exceed C1’s predictions.

Refute this account if the paired timestamp records show proportional cumulative completion fractions instead, or if the estimated rate advantage vanishes after early reasoning. `1026` and `1083` show repeated opportunities to finalize. The reverse cases are compatible with random delays. This cause leaves the exact midpoint tie unexplained unless teacher conditioning changes the opportunity sequence.

**Share — guess.** Potentially the full 14.09/9.80 pp, overlapping C1. The measured cap differences are 14.78/9.71 pp. Their causal split is unidentified.

These are retrospective diagnostic predictions from `E-0169/results/p5/cap_table.md`. The full gs15 row file was unavailable locally. The stored excerpts establish neither timing law. Any prospective cost must derive its parameters independently on nonbenchmark histories.

```causes
causes:
- {id: C1, mechanism: "Width-dependent loss of completed-check information causes early entry into persistent checking.", predicts: "34.17% MATH / 39.93% Zebra finished at DB7 finisher median, E-0169 cap_table.md", rival_predicts: "37.3% / 43.6%", refuted_by: "Systematically different normalized natural-completion curves in rows169.jsonl", share: "Up to 14.09 / 9.80 pp (guess)"}
- {id: C2, mechanism: "Repeated state-induced delays reduce the conditional completion rate throughout reasoning.", predicts: "37.3% MATH / 43.6% Zebra finished at DB7 finisher median, E-0169 cap_table.md", rival_predicts: "34.17% / 39.93%", refuted_by: "Natural-finish timestamps showing equal normalized completion curves or an early-only rate advantage", share: "Up to 14.09 / 9.80 pp (guess)"}
```