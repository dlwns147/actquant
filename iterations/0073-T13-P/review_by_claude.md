## Gate review of the T13 proposal (iteration 73, stage P)

**Summary.** The draft proposes C-0096 (task tradeoffs limit common-allocation headroom), with one preregistered test that costs no GPU. It would take the first-panel scores of the 20 uniform allocations per cap in E-0022 and compare two quantities:
- **F**: the best six-task mean from a single allocation.
- **T**: the mean of the per-task best scores, with a different allocation allowed for each task.

The decision uses a 280-cell simultaneous bootstrap envelope.

The idea is sound as a diagnostic, and it adds no GPU cost. My main objection is that the preregistered decision rule cannot fire. With 100 clusters per task and 20 draws, both the win flag and the kill flag will almost surely be silent. The result would be HOLD whatever the data show. I also doubt that either outcome changes the next action. The fixes below are cheap and keep the idea.

### Is it worth a PoC?

**Novelty.** I searched under different terminology. The quantity G is the "virtual best solver minus single best solver" gap from algorithm selection. The virtual best solver (VBS) picks the best solver per instance. The single best solver (SBS) is the best fixed choice. ASlib (*ASlib: A Benchmark Library for Algorithm Selection*, arXiv:1506.02465) is the standard benchmark library, and it reports this gap as the headroom for selection. This is a known concept, not a new idea. The literature also notes that a VBS estimated from single noisy runs is optimistic (search snippet only; I did not open the paper). That is exactly the maximum-over-noisy-draws bias the draft worries about. I recommend citing the VBS/SBS framing. The contribution is a measurement on our pool, not a new mechanism. [FACT:arXiv:1506.02465] [INFER]

**Significance.** The `if_true` field says designers "would measure whether one feasible allocation can combine the available task gains". That is a measurement of our own pool, not an action someone outside would take differently. It is close to the "further measurement of our own earlier finding" case, which the stage rules classify as a supporting task. Its useful content is F against intact knapsack. E-0022's primary analysis already delivers that, since it measures the prevalence of knapsack-matching draws. G adds a within-pool decomposition. [INFER]

**Falsifiability and the trivial explanation.** The trivial explanation is selection noise. The draft names it, but its decision rule does not handle it (see I1).

### Issues

```verdict
pass: false
rank: [C-0096-crossfit, C-0096, C-0094-J-vs-downstream-rank]
issues:
  - id: I1
    issue: "The decision rule is unreachable, so the PoC cannot produce its win or kill flag. The draft bounds G by [max(0, T_lower - F_upper), T_upper - F_lower] using ONE common half-width h from a 280-cell simultaneous bootstrap envelope. Per-task paired SDs are up to 30 pp, and the draft's own Size section gives about 3 pp standard error for one task mean. The 95th percentile of the maximum displacement over 280 cells will therefore be several pp, plausibly 6-10 pp, because the task cells dominate. The lower bound on G is roughly G_obs - 2h. Passing the win rule (G_lower >= 2) needs G_obs of about 14-22 pp, which is implausible. The kill rule (G_upper < 2) needs G_obs + 2h < 2, which is impossible unless G is near 0 and h is under 1 pp. Both flags almost surely stay at 0 and the outcome is always HOLD. Applying one half-width to six-task means (SE about 1 pp) and to single-task cells (SE up to 3 pp) is also needlessly loose for the means that F and T actually use. T is an average of maxima of noisy cells, so it is biased upward under pure noise. The draft observes this but does not correct it."
    counter_proposal: "Replace the envelope with a cross-fitted estimate. Randomly split each task's 100 question clusters into halves A and B, stratified by task, with the same split across draws and caps. Choose the best common draw and the best draw per task on A. Score those choices on B. This gives an unbiased held-out F_B, T_B and G_B. Repeat for 200 random splits and report the mean G_B with a cluster-bootstrap CI that includes the split-to-split variability. Add a permutation null: within each task, shuffle draw labels independently and recompute G under the same procedure. This gives the amount of G that selection noise alone produces on this pool, so the headline becomes G_B minus the null G. Keep the 2 pp threshold as a descriptive reference, but make the win and kill flags rest on this CI. Pin the thresholds against the CI half-width at registration, using the E-0023 task SDs, so the registered thresholds can be shown to separate 'G_B - null >= 2' from 'G_B - null < 2'."
    severity: fatal
    changes: "Today every outcome maps to HOLD, so the next action never changes. With the cross-fitted estimate, a clear G_B above the permutation null sends the thread toward a method that proposes common allocations combining task gains. A G_B at the null sends it toward pool coverage and calibration-objective checks (I3)."
    replaces: "The 280-cell simultaneous envelope, the common half-width and the [max(0, T_lower - F_upper), T_upper - F_lower] bound on G in the Metrics section. Also the win and kill flags built on them."
  - id: I2
    issue: "The predicted outcome is set so narrowly that the preregistration cannot separate rivals, and G is not linked to the quantity the charter cares about. The win flag requires BOTH T > 0 versus knapsack AND G >= 2 at BOTH caps. This is a four-way conjunction, and the draft predicts it on 'reasoning only' with no archived quantity behind the 2 pp level. The charter's first question for a pool is whether any single allocation beats knapsack. That is F, and E-0022's own primary readout covers it. The new information is only the part of T minus F that exceeds noise. Making F and T separate registered claims lets one number reject 'pool too weak' (F and T both negative) separately from 'noise only'. A bare G threshold cannot do that."
    counter_proposal: "Register two flags per cap, not a conjunction. (a) Coverage: cross-fitted F_B has a lower bound above 0 (a single draw beats knapsack), and 'pool too weak' is the case where the upper bound on T_B is at or below 0. (b) Tradeoff: G_B exceeds the permutation null by a bound above 1 pp, with 2 pp kept as the practical level. Cite the VBS/SBS gap (arXiv:1506.02465) as the framing. Report the two caps separately and say that a result at one cap is not evidence for the other, since each cap has its own draws."
    severity: major
    changes: "A positive F_B at either cap is a direct hit for the charter's first-phase question and moves the thread to P for a selector; a negative T_B points to the pivot-to-search-space criterion in the charter (section 8). A hypothesis that only says 'G >= 2 at both caps' cannot distinguish these."
    replaces: "The single conjunction flag 'supported_flag' and the matching 'refuted_flag' in the predictions block."
  - id: I3
    issue: "The proposal leaves the third branch of C-0094 (a stable calibration objective that misorders candidates on fresh tasks) untouched, and that branch has a one-step cheap test on the very same panel. The draft defers calibration to 'only if a strong common allocation exists', but the cheaper and sharper check is a direct rank test across all 40 draws. J (token-averaged JSD to FP16 on 16 gov_report documents) already exists as the project's calibration statistic. Used only as a labelled diagnostic of existing intact draws, not as a new metric, it is not an out-of-scope J variant. Computing J for 40 draws is a few GPU-hours at most, one forward-pass scoring of 16 documents per draw. If J's rank over the 20 draws per cap is uncorrelated with, or inversely related to, the held-out downstream rank, the calibration-objective explanation gains evidence; if J orders the pool well, it loses it."
    counter_proposal: "Add a second small prereg (Type: diagnostic, Code change: small, about 2-4 GPU-h on the L40S): score J on the 40 frozen draws and report, per cap, Spearman rank correlation of J with the cross-fitted six-task downstream score, with a cluster-bootstrap CI over questions and a permutation CI over the 20 draws. Pre-state that the explanation 'J misorders the pool' is supported only if the CI excludes positive correlation of rank and the held-out score at both caps. Note the limit: this is a rank test on a uniformly sampled pool, not a test of J near the knapsack. The result bounds the objective's value only within that pool. Do not use verdict items to fit anything; they serve only to judge."
    severity: major
    changes: "A J rank near zero or negative on this pool moves the thread toward a different benchmark-free objective (the charter's in-scope work). A strong positive rank moves it toward proposal coverage as the limiting factor, and the draft's G result then decides whether a selector is plausible at all."
    replaces: "The draft's ranking item 2 'test calibration preference only if a strong common allocation exists'. The two checks become independent and run on the same data."
  - id: I4
    issue: "The One-item command and Inputs are not runnable as written. The command calls `tests/rloop/task_tradeoff_bounds.py`, which does not exist (the prereg itself says it is a new standalone script), yet `Code change` is 'small', not 'new'. The Inputs list gives the host root `/login2-data/leesangjun/SJ/actquant/rloop/experiments`, while the command uses `/NAS/SJ/actquant/rloop/experiments`. The charter notes that E-0023's prose one-item line failed with rc 127, and about a third of past runs failed on missing inputs. The depended-on E-0022 outputs (`results/p1/{draw-name}.jsonl`, `panel_items.jsonl`) do not exist yet, since E-0022 is still running."
    counter_proposal: "Set Code change to 'new'. Provide a runnable one-item command that writes its own fixture, for example `python3 -u tests/rloop/task_tradeoff_bounds.py --selftest` that builds a synthetic 6-task, 20-draw matrix with a planted specialist structure and checks cross-fitted G against the planted value. Use a single path root for both the Inputs and the command, and say which E-0022 files are checked at run time (Depends on E-0022 until its first panel is complete). The draft's known-answer test with two tasks and two draws is a good start but needs the cross-fit and permutation null added."
    severity: minor
  - id: I5
    issue: "The 'Open questions' paragraph reports 249 reserved json_kv clusters against a plan of 423 and treats this as 'already 174 short'. 423 was derived for an equal-count four-contrast design; the paragraph is a side check on supply, not part of this PoC, and the run was not asked to resolve it."
    counter_proposal: "Move it to a supporting task under C-0089/C-0090 or keep it as a one-line parking-lot item, and do not let it drive ranking."
    severity: minor
endorse: []
```

### Counter-proposals in short

Ranking, best first:
1. **C-0096-crossfit** (counter-proposal): the same hypothesis and the same free data, with held-out selection and a permutation null in place of the envelope (I1 and I2). It costs the same and can actually return a decision.
2. **C-0096**, as drafted. Its flags cannot fire, so this is a weaker version of the first item.
3. **C-0094-J-vs-downstream-rank** (counter-proposal, I3): a small GPU diagnostic that tests the calibration-objective branch directly on the same 40 draws.

The draft's "no endorsements" stance is right, because no claim moves status in this iteration.

```searches-jsonl
{"query":"virtual best solver single best solver gap algorithm selection ASlib benchmark library","where":"web","purpose":"Find the same quantity (best-per-instance versus best single choice) under the terminology of algorithm selection, to test whether the proposed gap G is already a known measure.","found":[{"id":"arXiv:1506.02465","title":"ASlib: A Benchmark Library for Algorithm Selection","relevance":"partial","note":"Standard benchmark library for algorithm selection. Search results describe the virtual-best versus single-best gap as the headroom for selection and note that estimating the virtual best from single noisy runs is optimistic. Read from search snippets only; I did not open the full text."}],"conclusion":"G is the virtual-best minus single-best gap, a known concept. The contribution of the draft is a measurement on the joint weight, cache and pruning pool, not a new idea. The optimism bias of single-run estimates supports the cross-fit and permutation-null counter-proposal.","iter":73,"stage":"P","thread":"T13","by":"claude","role":"review"}
```