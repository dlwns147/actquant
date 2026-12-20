## E-0183 — Measure whether the width objective can preserve both decisions

**Possible gain unknown.** B2 establishes that changing the width objective can improve MATH under quad. Whether the same allocation can preserve ZebraLogic remains unresolved. The existing records already rule out one explanation for the entire deficit.

### 1. Bound the gain from restoring prompt format

E-0178 confirmation, identical 6,998,368-byte state budgets, quad/PW, K3, two seeds:

| Measure | B2 | HX1017 |
|---|---:|---:|
| MATH accuracy | 84.5% | 78.3% |
| ZebraLogic accuracy | 24.2% | 85.9% |
| ZebraLogic cap rate | 21.5% | 12.3% |
| ZebraLogic finished accuracy | 30.8% | 97.9% |

Of 1,092 Zebra generations, B2 has 435 finished errors missing the required `solution` object. Even granting every one a correct answer raises accuracy to approximately **64.0%**, still 21.9 percentage points below HX1017. Granting every capped answer correctness as well raises the ceiling to approximately **85.5%**. Neither calculation establishes that the missing answers were recoverable.

First, reuse the stored generations. For each missing-object answer, reconstruct a candidate grid only when the final reasoning explicitly assigns every required entity and attribute unambiguously. Lock the extraction rules before checking gold answers. Report correct reconstructions, contradictory assignments and incomplete assignments separately. Recompute the paired accuracy ceiling with item-cluster bootstrap intervals, keeping both seeds together. No generation or GPU time required. This is a labelled diagnosis only.

If even perfect format restoration leaves a significant deficit, a width objective based solely on format retention cannot close the gap.

### 2. Identify what B2’s layer sensitivity actually buys

B2 prices head \(h\) at width \(b\) by \(S_{\ell(h)}F_{hb}\), where \(F\) is the mean replay readout error and \(S\) is layer boundary sensitivity. For two feasible exchanges within one layer, multiplying both prices by the same positive \(S_\ell\) cannot reverse their ordering. Its distinctive decision is **where to spend bits across layers**.

The existing 200-item result compares B2 at 87.5% with B1 at 23.5%. B1 uses endpoint extrapolation. The actual unit-sensitivity control is B2c, identical to B1c. The record explicitly leaves B1/B2c equivalence unverified.

Compare their frozen 768-width vectors exactly. If identical, reuse B1 outcomes. Otherwise score B2c on the original paired 200-item MATH panel with seed 162001 and the full 16,384-token cap. Report B2 minus B2c with paired intervals and the number of heads whose widths change across layers. Estimated additional cost **0–0.5 GPU-hours**, from E-0178’s PoC estimate. No serving overhead.

A positive lower bound supports retaining layer sensitivity in the model. An unresolved or reversed contrast withdraws the attribution to \(S_\ell\).

### 3. Measure C5’s attainable gain before proposing another objective

Freeze the template+W4 label-gradient C5 DP allocation at the same exact bytes, codec and KV setting. Compare its width vector with B2, DB7 and HX1017 before generation. Deduplicate exact matches.

Score the four distinct plans on common development items with identical seeds, full cap and unchanged task scorers. Use 200 MATH and 200 Zebra items, one seed, reusing compatible rows. Estimate MATH cost at 0.5 GPU-hours per new arm. Measure Zebra cost in the required smoke run and project before submission.

For each task report:

- Paired accuracy differences against both DB7 and HX1017.
- The maximum observed fixed-plan accuracy and its paired advantage over the strongest comparator.
- The fraction of comparator failures that any candidate solves, an optimistic item-wise oracle ceiling for this finite pool.
- Simultaneous item-bootstrap intervals, recomputing the maximum inside each replicate.

The finite-pool ceiling cannot bound unseen allocations. It determines whether these cost models expose useful choices above scorer noise. E-0178’s 200-item MATH contrast had a roughly five-point confidence half-width, so smaller apparent gains remain unresolved.

Advance C5 only if it improves on the strongest comparator without sacrificing the other task. If C5 reproduces B2’s tradeoff, investigate which cross-layer width exchanges cause that tradeoff before deriving another price. If the candidate ceiling itself is indistinguishable from zero, retire this pool as evidence for a better objective.

**No new remedy yet.** The record supplies neither C5’s realized allocation nor a demonstrated equal-byte exchange that improves both tasks. Predicting its accuracy or claiming a corrected head ordering would be premature.

*Sources: E-0178 `report.md`, `results/conf178.log`, `code/dp178.py`; `tried.md` E-0174 and E-0147; user directives G-62, G-85, G-110 and G-113.*