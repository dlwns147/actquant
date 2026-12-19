## Where DB7 loses

E-0169 contradicts the assumption that conditioning on a teacher’s reasoning history preserves the allocation ranking. The conditional selector tied DB7, RS and HX1017 at 869/1,024 missing exits. Eq. 8 broke the tie in DB7’s favor, pricing it at 1.8681 against HX1017’s 5.3846. The forecast of 55.3% MATH missed by −3.15 points. The predicted 1.1-point advantage over the empty-history control became a 14.09-point loss.

The first visible failure in `algebra|1026` and `algebra|1083` is continued checking after reaching the correct answer. Both DB7 outputs exhaust the budget. The reverse happens in `1003` and `1037`. All twelve archived discordances have capped losers.

DB7’s excess caps account for 14.78 MATH and 9.71 ZebraLogic points. Finished-answer accuracy differs by less than half a point. This weakens explanations based on pervasive arithmetic corruption. The MATH gap already appears in the 2–4K stratum, and neither allocation rescues the hardest Zebra grids. A universal late-length threshold is unlikely.

## C1. The allocation changes which reasoning histories are reached

Eq. 8 prices a head’s rounding residual on externally supplied histories. A small perturbation can instead change an early token, initiating another verification branch. Subsequent state updates then encode that branch. Even perfectly preserved later states can faithfully prolong unnecessary reasoning.

For allocation \(p\), let \(H_p\) denote its generated history at a fixed midpoint and \(q_p(h)\) its probability of missing the exit given history \(h\), counting prior exits as successes. Its relevant risk is

\[
R_p=\mathbb E_{H_p}[q_p(H_p)].
\]

A common teacher history removes the dependence of the history distribution on the allocation. Thus DB7 can minimize local damage while HX1017 minimizes exposure to histories from which neither plan readily exits.

**Distinct prediction.** E-0169 `select_ctl.json` gives 935 versus 902 missing exits, a difference of \(33/1024=3.22\) points, paired SE 0.80. Conditional replay removes all 33. Under pure history mediation, switching from DB7-generated to HX1017-generated prefixes while holding the continuation allocation fixed should recover approximately 3.22 points on comparable nonbenchmark prompts. C2 predicts approximately zero from the prefix source alone.

Refute this with crossed prefix-source and continuation-plan records, rebuilding each continuation cache from the supplied tokens and preserving early exits. A negligible prefix effect alongside a substantial continuation effect rejects C1.

This explains the repeated checking in `1026` and `1083` and permits reverse discordances. It does not establish when those trajectories diverged or why layers 10–17 matter.

**Share — guess.** Potentially the entire 14.09/9.80-point gap. The calibration difference cannot be converted directly into benchmark points.

## C2. The criterion misses accumulated damage at a fixed history

Repeated nearest rounding can discard successive small updates in the same direction. Eq. 8 adds individual squared costs, losing the distinction between persistent and cancelling errors. For signed contributions \(u_t\) from write \(t\) to a later exit-relevant model response,

\[
(\sum_t u_t)^2=\sum_t u_t^2+2\sum_{s<t}u_su_t.
\]

The omitted cross-products can reverse the ranking. A head with smaller individual residuals but persistent signs can deserve more bits than one with larger cancelling residuals. The relevant comparison is accumulated response damage under the actual write schedule. Simply extending gradient calibration already failed.

The teacher-prefix result does not settle this. E-0169 p2 processes the prefix in 128-token prefill pieces, changing its write history relative to generation. Equal text need not reproduce equal accumulated damage.

**Distinct prediction.** Under pure accumulated-state mediation, forcing identical generated tokens through the generation write schedule should restore approximately \(935-902=33\) missing-exit differences per 1,024 continuations between allocations, versus zero under teacher-prefix replay. C1 predicts approximately zero with text fixed. A paired replay record showing negligible allocation separation despite faithful write reconstruction would reject C2.

The prior is E-0170’s fixed-text quad result. Zebra state error changes from +0.7% at write 63 to −29.2% at write 511, a 29.9-point swing. This establishes accumulation sensitivity, without establishing the DB7–HX1017 contrast. The nearly identical L22 H16 drift slopes also argue against attributing everything to that head.

C2 accommodates late checking in `1026` and `1083`. It leaves the reverse cases and the precise vulnerable heads unexplained. Quad’s Zebra finished-error increase of 10.07 points shows why suppressing caps alone is insufficient.

**Share — guess.** Up to the full observed gap, overlapping C1. Neither mechanism has an identified causal share.

```causes
causes:
- {id: C1, mechanism: "Width choices alter entry into persistent verification histories.", predicts: "3.22 pp prefix-source effect, E-0169 select_ctl.json, 33/1024", rival_predicts: "Approximately zero prefix-source effect", refuted_by: "Crossed replay finds negligible history effect and substantial continuation-plan effect.", share: "Up to 14.09 MATH / 9.80 Zebra pp (guess)"}
- {id: C2, mechanism: "Persistent rounding contributions accumulate at identical text and are underpriced by additive squared residuals.", predicts: "3.22 pp allocation effect with identical text and generation writes, E-0169 p2/p4 and select_ctl.json", rival_predicts: "Approximately zero fixed-text allocation effect", refuted_by: "Faithful generation-write replay retains the allocation tie with sufficient paired precision.", share: "Up to 14.09 MATH / 9.80 Zebra pp, overlapping C1 (guess)"}
```