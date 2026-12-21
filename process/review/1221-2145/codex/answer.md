**Make the next six hours about separating which layers need precision from which heads within those layers deserve it.** Keep E-0185’s forced intervention running, but start a prospective, equal-byte width experiment alongside it. The latest result gives a specific reason to do this now.

### What changed in this review window

E-0185 produced three consequential findings.

- **Future read error is predictable.** At 21:45, r32 achieved within-width Spearman correlation 0.953 against the future-read oracle, versus 0.919 for static weighting and 0.839 for residual energy. Against the Fisher-weighted oracle, however, the new predictor scored **0.338 versus 0.386 for residual energy**, a difference of −0.048 [−0.054, −0.042]. The loss-weighted reference uses only two gradient samples and has an unverified scale assumption. This is a strong reason to investigate where sensitivity enters the calculation, with uncertainty about the reference itself. (`E-0185/results.jsonl:32`)
- **More precision can reduce termination.** On 200 fresh prompts, making layers 11, 12 and 14 exact reduced nontermination by 11.5 points. Making the other 21 layers exact increased it by 8.0 [3.0, 13.0] points. The all-exact versus three-layer difference reproduced in sign but remained unresolved. This makes a universally positive error price questionable. (`E-0185/log.md:48`, r7–10)
- **The retention proxy failed its transfer test.** B2T retained the requested JSON format on 89.4% of fresh structured prompts versus HX1017’s 85.0%. On Zebra, its finished-answer retention was 31.5% versus 97.7%. The fresh panel cannot presently detect the failure that disqualified B2T. (`E-0185/log.md:49,54–55`, r11–12; `E-0183/results/finding.md`)

The investigator made reasonable decisions to drop the uninformative answer window and distinguish the idealized correction channel from actual codec feedback. The remaining opportunity is to turn these findings into a test of the requested width cost.

### Why this is the bottleneck

The user wants an original benchmark-free recurrent-state width cost that improves generated accuracy at equal memory, with KV following later. The incumbent is HX1017+quad at 6,997,856 bytes. Benchmark accuracy supplies the verdict only. (`process/goal_sources.md:143–149`, `process/goal_card.md`)

Over the preceding three days, the project has progressively isolated the missing component.

| Evidence | Implication |
|---|---|
| E-0173 p4 and E-0175 p5 established quad’s substantial advantage over nearest, Weyl and stochastic rounding at fixed widths. | Keep the codec fixed while testing allocation. |
| E-0178 B2 gained 6.2 MATH points on confirmation. E-0183’s exact-budget B2T scored 83.5 versus 21.0 for its unit-sensitivity twin B2cT. | Layer sensitivity has unusually strong experimental support. |
| E-0179 C2DP lost 17 MATH points. E-0182 C2q nevertheless predicted 10/12 resolved local exchange pairs correctly, tying Eq. 8. | Local ranking alone does not establish that optimization will produce a good allocation. |
| E-0182’s signed propagated-error model achieved 0.968 correlation with replay readout error, yet its favored exchange D increased missing exits by 15 points. | Excellent prediction of readout error has already failed once as a width-selection criterion. |
| E-0184’s corrected donor experiment found future donor damage of 41.7 [20.8, 64.6] points. Funding the recipient increase from layers 0–3 alone restored 7.5 [2.5, 12.5] points on batch-a. | There is a concrete allocation neighborhood where better marginal prices could matter. |

Sources are `E-0173/report.md:7`, `E-0175/report.md:11`, `E-0178/report.md:17–26`, `E-0179/log.md:33–38`, `E-0182/results/finding.md`, `E-0183/results/finding.md` and `E-0184/results/d1/finding_{donor,wq03}.md`, including corrected runs `dn*f_00`.

**The weakest link is experimental selection.** The project has generated several good ideas. It repeatedly selects a test that establishes one intermediate property, then discovers after optimization that the property omitted another determinant of accuracy.

DEC-1221-c selected finite-width replay and a Wq03 accuracy verdict. E-0185 subsequently deferred the width exchanges until after the mechanism experiment (`plan_v2.md:3–7,109–113`). That was defensible given the causal question. With r32 available, extending that dependency would delay the most informative comparison again.

### The next experiment

My hypothesis is that the new read predictor captures useful **within-layer head differences**, while its across-layer weighting is wrong. A layer’s sensitivity to changes in token decisions could supply the missing scale. This would explain both the strong B2/B2c contrast and r32’s reversal against the loss-weighted target.

**1. Reanalyze r32 before spending more GPU time.** Separate the reported across-head correlations into within-layer, within-width comparisons and between-layer comparisons. Compare causal, static omega, residual energy and the future-read oracle against Fisher sensitivity. Report history-paired intervals and the agreement of the two Fisher draws separately.

This cheaply distinguishes three possibilities. The predictor might rank heads well within a layer, fail even there, or be judged against an excessively noisy target. The published aggregate cannot distinguish them.

**2. Price actual width changes.** On benchmark-free traces, replay adjacent widths with the real quad codec and PW queue. For each head, estimate the change in propagated read error per byte, including the accumulated effect of repeated writes. Use the existing B2 boundary sensitivity as a separate layer weight. Freeze three candidate orderings before generation.

- The new finite-width read price alone.
- The same price weighted by B2’s layer sensitivity.
- B2’s original projected-error price and Eq. 8 as controls.

First verify the layer-level prices against the existing W+, Wc, Weq03, Weq46 and Wq03 evidence. Treat this as retrospective development evidence.

**3. Make the decisive comparison prospective.** Construct two disagreement experiments at 6,997,856 bytes.

- Keep each layer’s width histogram identical and exchange which heads receive those widths. Compare the read-based ranking against the strongest competing ranking.
- Hold the head-ranking rule fixed and change the amount of precision assigned across layers. Compare the sensitivity-weighted and unweighted allocations.

Use matched movement sizes and common seeds on fresh non-benchmark histories, including ordinary finished histories. Score full-cap exit and required-format retention separately. Freeze predictions for both comparisons before observing outcomes. If the methods select nearly identical plans, report that immediately and move to the largest feasible disagreement.

Run Wq03 versus HX1017+quad on the previously proposed 200 MATH and 150 Zebra development items in parallel, subject to the coordinator’s current authorization. This supplies the outstanding accuracy verdict on the most promising existing equal-byte intervention. Keep it isolated from cost construction.

The estimated initial cost is **3–6 GPU-hours** for replay and the disagreement experiments, plus **2–4 GPU-hours** for the development verdict. E-0182 measured approximately 0.1 GPU-hours for its small replay and 1.75 GPU-hours for six generated arms. E-0183 used approximately 4.9 GPU-hours for nine development lines. Actual elapsed time depends on the new hardware and queue availability (`E-0185/log.md:97–108`).

### Why this beats the alternatives

**Continuing E-0185 alone** can establish whether directional removal changes logits and behavior. Preserve that evidence and its amended gates. Its principal limitation is that correction-channel behavior does not establish what a purchasable width change achieves. G0q failed, and r13’s mismatch grew from 0.0023 to 0.037 across perturbation sizes. The subsequent matched re-encoding controls are valuable, but the width experiment answers an independent question. (`E-0185/log.md:33,42,44,50–52`)

**The strongest alternative is a signed termination-effect model.** The outside-J result suggests that quantization can sometimes assist exit. A direct test would randomize small precision increases and decreases around HX1017 and estimate their signed effects on termination. I would promote this if the proposed within-layer comparison succeeds while layer weighting fails. Starting with it immediately risks spending many full-length generations estimating small effects without knowing which heads to perturb.

External work reinforces the value of testing accumulated error and retention of past errors. [DAMP](https://arxiv.org/abs/2608.27513) combines decay and quantization error to select vulnerable state channels, reporting results at 9.9 bits per state value. Its evidence supports a useful competing hypothesis, although transfer to this much tighter budget and repeated quad writeback remains unestablished.

The practical acceleration is to run the width comparison concurrently with the causal investigation. A failed head-ranking test would retire an entire proposed mechanism for allocation. A successful one would identify exactly which component deserves further development. Either result advances the cost model within this review cycle.

```review
direction: {next: "Separate within-layer head ranking from across-layer sensitivity. Reanalyze E-0185 r32, then test actual quad width-step prices with and without B2 boundary sensitivity in prospective matched equal-byte exchanges. Preserve the running forced experiment and obtain the outstanding Wq03 development verdict.", why: "The latest predictor ranks future read energy extremely well but loses against the Fisher-weighted target. Previous experiments show both that layer sensitivity matters enormously and that high read-error correlation can select damaging allocations. A crossed comparison isolates which component is useful.", evidence: "E-0185/results.jsonl:32 r32 causal rho 0.953 vs e2 0.839 on read energy, 0.338 vs 0.386 on Fisher. E-0185/log.md:48-49 r7-12 outside-J exact rescue -8.0 pp and fresh B2T deficit absent. E-0183/results/finding.md B2T 83.5 vs B2cT 21.0 MATH, B2T Zebra retention 31.5 finished. E-0182/results/finding.md Gsigned replay rho 0.968 but D exit loss +15 pp. E-0184/results/d1/finding_wq03.md d1nbWq03_00 rescue +7.5 [2.5,12.5] pp.", test: "First decompose existing r32 correlations within layer and width and check Fisher draw agreement. Freeze finite-width price forecasts. Compare head rankings at identical per-layer width histograms, then compare layer sensitivity weighting at fixed head-ranking rule. Use fresh paired non-benchmark full-cap generations at 6,997,856 bytes. Independently score Wq03 vs HX1017+quad on MATH200 and Zebra150 as development verdict only.", cost: "Existing-output analysis first. Estimated 3-6 GPU-hours for replay and exchanges plus 2-4 GPU-hours for the development verdict, conditional on hardware availability.", decide: "If within-layer ranking and layer weighting both win prospectively, optimize the combined cost and test generated accuracy. If only head ranking wins, replace the layer weight with signed finite-width termination effects. If head ranking fails, retire read energy as the allocation price and investigate downstream decision sensitivity. If Fisher draws disagree strongly, withhold the Fisher interpretation. A Wq03 retention loss prevents adoption and makes a discriminating benchmark-free retention probe necessary."}
blockers: []
```