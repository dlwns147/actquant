## Independent check — E-0179 S4

**The reported comparisons are plausible, but the interpretation overstates what was established.** I found one factual error and incomplete evidence for independently reproducing the new scores.

### Numerical verification

| Measurement | Check |
|---|---|
| 12 traces, 4,016 reads | Confirmed in `results/agg3/plan_sums3.json:2-16` |
| SHA prefix `4646d471` | Matches `results/agg3/SHA256SUMS:1` |
| 4.1 GPU-h | Unverified. Job submissions are recorded without completion timings. |
| C2 nearest and quad | Confirmed in `results/agg2/gate2.json:2-15` |
| Flat error | Confirmed in `results/agg2/gate2b.json:2-8` |
| Eq. 8 | Independently recomputed both comparisons |
| C5 and CF | Partially verified. Complete plan-level scores are absent. |

I counted missing exits across the original E-0172 short and long JSONL outputs for both seeds. All 16 counts match `../E-0172/results/probes/p1.md:17-32` and the rounded values in `code/gate3_179.py:3`.

The 2 pp threshold corresponds to at least 21 missing exits out of 1,024. Recounting gives **63 eligible pairs, 50 without G7**. Using the recorded Eq. 8 costs gives 25/63 and 13/50, with Spearman −0.2235 and −0.4464 respectively. Both match.

The archived S4 plan sums contain only four distinct evaluation plans. For HX1017, R6, DB7 and G7, nearest C5 and CF both correctly order all five eligible pairs. Quad pricing correctly orders three of five for each. The remaining twelve plans cannot be checked from those sums (`results/agg3/plan_sums3.json:25-98`).

### Problems and limitations

1. **The baseline model was BF16.** `../E-0128/code/calib152.py:30` explicitly loads `torch.bfloat16`, corroborated by `../E-0128/report.md:1044`. The FP16 description in `finding.md:9,13` is incorrect.

2. **The cost formula also changed.** Published Eq. 8 sums coordinatewise squared products (`../E-0128/code/calib152.py:48-49`). S4 squares a projected dot product (`code/rep3_179.py:99-101`, `code/aggregate3_179.py:24`). These differ through cross terms, in addition to the changed perturbation, horizon, data and model. The claim attributing most of the improvement to measurement conditions is therefore unsupported.

3. **Fisher is estimated with four draws.** The sampling and averaging implementation is consistent (`code/grad3_179.py:136,157-162`, `code/aggregate3_179.py:24`). However, 39/63 versus 38/63 establishes similar observed performance. It does not establish that distribution-wide sensitivity carries no useful signal. Sampling uncertainty was not measured.

4. **The generalization claim needs qualification.** The same 16 previously examined plans are reused. The notebook also records that optimizing the earlier C2-quad table produced a 17 pp MATH accuracy loss (`log.md:19-20`). The ordering result remains descriptive of this panel.

5. **Codec matching is demonstrated for three costs only.** Neither flat error nor published Eq. 8 has both pricing variants reported. “Every cost” exceeds the comparison in `finding.md:10,16`.

The most informative additional measurement would be a matched coordinatewise Eq. 8 control using the same S4 gradients, perturbations, reads and codec, saving all 16 plan scores for every variant. Existing projections alone cannot recover the coordinatewise products. Estimated cost is one S4 replay, approximately 4.1 GPU-h using the reported run cost, potentially less with retained intermediates.

```text
verdict: problem
level: recomputed
problems: [finding.md:9,13 incorrect FP16 baseline; finding.md:11-13 unaccounted cost-form change; finding.md:14-16 unsupported Fisher and codec generalizations; code/aggregate3_179.py:34 incomplete archived evaluation-panel sums]
settle_by: One matched coordinatewise Eq. 8 replay with all 16 plan scores archived, approximately 4.1 GPU-h or less with cached intermediates.
```