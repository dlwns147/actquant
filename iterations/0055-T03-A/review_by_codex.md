**C-0031 is refuted for the historical comparison.** E-0004 tested whether drawing all occurrences of the same question together would make the archived Qwen3-8B knapsack advantage over `s0le`, the prose-search configuration, include zero at 5.155 GiB. Clustering widened the interval by 4.7% against the matched row control, but its lower endpoint remained positive at both target budgets, satisfying the registered falsifier. The signs are resolved at the measured bootstrap precision. The principal remaining uncertainty is the reconstruction of question identities for eight tasks. [OBS:results_inbox/E-0004/prereg.md] [OBS:results_inbox/E-0004/results/final/endpoints.json] [OBS:results_inbox/E-0004/results/final/key_provenance.json]

### Decision rule and engine record

The preregistration supports the claim if the original lower bound is positive, the point estimate is preserved, and the wider query-clustered interval includes zero at 5.155 GiB. It refutes the claim if the query-clustered lower bounds are positive at both 5.155 and 5.762 GiB. A crossing only at 5.762 GiB, another unmatched pattern, a failed validation, or simulation uncertainty that could change the decision leaves the claim open. Document clustering is a separate sensitivity. [OBS:results_inbox/E-0004/prereg.md]

The supplied bundle contains no `verdict.json`, so the engine’s PROMOTE/KILL/HOLD call is **unavailable**. The engine recorded a passed audit and routed the experiment to the analysis inbox. Applying the locked rule to the numerical results independently gives **refuted**. [OBS:prev/decision.yaml] [OBS:results_inbox/E-0004/audit.json] [OBS:results_inbox/E-0004/results/final/decision_inputs.json]

### Independent numerical check

All values below are eight-family macro-score points, knapsack minus `s0le`. Each seed contributed 10,000 bootstrap draws from the same stored comparisons. The mean and sample standard deviation describe variation in the *lower endpoint* across seeds. The pooled interval uses all 30,000 draws. [OBS:results_inbox/E-0004/results/final/endpoints.json]

| Memory budget | Observed difference | Lower endpoint, seed 17 | Seed 31 | Seed 53 | Mean ± sample SD | Pooled 95% query interval | 95% simulation bounds on lower endpoint |
|---|---:|---:|---:|---:|---:|---:|---:|
| 5.155 GiB | +0.8673 | +0.0662 | +0.0468 | +0.0541 | +0.0557 ± 0.0098 | [+0.0544, +1.6597] | [+0.0447, +0.0655] |
| 5.762 GiB | +1.0555 | +0.3927 | +0.3966 | +0.3892 | +0.3929 ± 0.0037 | [+0.3919, +1.7232] | [+0.3817, +0.4025] |

At 5.155 GiB, the exact archive replay recovered +0.8673 with interval [+0.1129, +1.5973]. With the same point estimate, the joint-query interval measured 1.60538 points wide versus 1.53375 for the matched row control. Their ratio was 1.0467. Keeping the benchmark sampling frames separate gave lower endpoints of +0.0581 and +0.3844 at the two targets. Document clustering gave +0.0661 and +0.3869. The execution report agrees with the stored decision numbers. [OBS:results_inbox/E-0004/results/final/archive_replay.json] [OBS:results_inbox/E-0004/results/final/endpoints.json] [OBS:results_inbox/E-0004/exec_report.md]

### Validation, limitations, and follow-up

All known-answer tests passed. Row and query draws agreed exactly with one question per row. Duplicating rows under their existing question ID left clustered draws unchanged. Doubling independently sampled synthetic rows gave a width ratio of 0.7061 against the expected 0.7071. The shared-question test recovered exact cross-task covariance of \(1/18\), and the corrected row control preserved each task’s row count. Pair validation recorded zero exclusions at the four decision budgets. These checks address resampling bugs and conditioning differences. [OBS:results_inbox/E-0004/results/final/sanity.json] [OBS:results_inbox/E-0004/results/final/decision_inputs.json]

Eight HELMET benchmark tasks depended on reconstructed prompt-hash mappings. A mapping that split repeated questions could understate dependence even if the bootstrap code passed every synthetic test. The cheapest decisive follow-up, if original source identifiers become available, is to compare cluster memberships by source ID and rerun the frozen CPU analysis if any differ. Additional bootstrap seeds would only refine simulation precision. [OBS:results_inbox/E-0004/results/final/key_provenance.json] [INFER]

The auxiliary ten-budget inventory used one seed and 2,000 draws per task. Family-level diagnostics and per-task width ratios were incomplete, winner agreement was aggregate, and stored logits did not cover discordant pairs. These gaps limit attribution of the widening to particular tasks or answer changes. The two registered endpoints used the full sampling schedule and verified scored pairs. I would close the historical claim under its falsifier. [OBS:results_inbox/E-0004/audit_codex.md] [OBS:results_inbox/E-0004/results/final/endpoints.json] [INFER]

```verdict
pass: true
claims:
  C-0031: refuted
issues:
  - issue: "Eight HELMET tasks rely on reconstructed question identities, so an undetected split of repeated questions could understate dependence. [OBS:results_inbox/E-0004/results/final/key_provenance.json]"
    counter_proposal: "When original source identifiers become available, compare cluster memberships and repeat the frozen two-budget bootstrap if any membership differs. [INFER]"
    severity: minor
  - issue: "The supplied bundle omits verdict.json, so the engine's categorical call cannot be independently reported. The audit pass and inbox routing are documented. [OBS:prev/decision.yaml]"
    counter_proposal: "Recover the original engine verdict record and compare its call with the registered two-positive-lower-bounds falsifier. [INFER]"
    severity: minor
```