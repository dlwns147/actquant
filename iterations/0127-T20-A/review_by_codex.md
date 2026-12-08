E-0042, the read-only trace of value-cache option screening, found zero active per-head value screens in the audited Qwen3-8B search paths. The required run manifest was present and the known-answer check passed, so the preregistered decision table supports C-0142 (absence of an active per-head value screen) for those paths. C-0136 (whether shared value errors can reverse an allocation ranking) remains open because the trace measured how options were admitted and selected, while the ranking claim requires complete-answer and logit measurements. [OBS:E-0042] [INFER]

### E-0042 decision and evidence

The locked rule supports C-0142 and parks C-0141 (whether a joint-head screen selects better complete answers) if the trace finds zero screens and the manifests are present. Finding one per-head scoring expression that rejects an admissible value option would refute C-0142 and advance the follow-up. Missing manifests would leave the premise unverified and also advance the follow-up. The engine recorded `none` because the preregistration had no machine-readable win or kill rows. The audit separately passed, and the observed result meets the written zero-screen row. [OBS:results_inbox/E-0042/prereg.md] [OBS:results_inbox/E-0042/verdict.json] [OBS:results_inbox/E-0042/audit.json] [INFER]

I recomputed the field counts from the three source archives. Every archived configuration had 36 layer-level value-cache settings. The single static inspection produced one observation of zero screens, confirmed by the per-unit row and the metrics file. Seed-level spread and confidence intervals do not apply to that inspection. [OBS:results_inbox/E-0042/results/trace_bo3.json] [OBS:results_inbox/E-0042/results/per_unit.jsonl] [OBS:results_inbox/E-0042/results/metrics.json]

| Archive | Configuration records | Records with the per-head precision field |
|---|---:|---:|
| Stage-two search used to select `s0le` | 10,520 | 0 |
| Rescored key/value candidate pool | 5,196 | 0 |
| Upstream stage-one key/value search | 9,767 | 0 |

A screen could score a layer-level option using per-head terms without saving any per-head precision field. The stronger evidence is the scoring trace. Stage one scores complete configurations, the rescored pool uses a whole-model Jensen–Shannon divergence admission rule, stage two takes complete key/value pool members, and `s0le` selects the lowest stored divergence under the memory cap. The known-answer check located layer-specific value perturbations and their reference-loss comparison in the knapsack source code. [OBS:results_inbox/E-0042/results/trace.yaml] [OBS:results_inbox/E-0042/audit_codex.md] [INFER]

The executor’s report agrees with the recomputed counts. One trace label needs correction: stage one uses layer-level value settings and **whole-model scoring**. The historical stage-two trace relies on later source snapshots plus contemporaneous records, which leaves room for an unrecorded historical filter. The executor inspected the alternate search path by keyword, and the audit and my source read confirmed that its screen ranks scalar candidate-cell scores. The local CPU execution and omitted project-notes entry affect provenance and tracking. I found no discrepancy that changes the decision for the audited paths. [OBS:results_inbox/E-0042/exec_report.md] [OBS:results_inbox/E-0042/audit_codex.md] [INFER]

### Follow-up disposition

E-0043, the matched-memory test of the two screens, is listed as running, and the supplied workspace contains a submission record but no completed result. The zero-screen row closes its prerequisite, so I recommend cancelling it under the locked dependency and parking C-0141. C-0136 stays open. There are no paired complete-answer scores, signed gold-versus-rival logit margins, or alignment-control measurements with which to judge it. [OBS:experiment/prereg.md] [OBS:experiment/results/jobs/submitted.jsonl] [INFER]

The cheapest follow-up is a read-only replay of option admission at the exact historical revision, if recoverable, or in an allocator with a documented per-head value screen. Capture an admissible option that the screen rejects and verify that joint scoring changes that decision. If such a decision exists, freeze two byte-matched disagreement pairs before scoring fresh lookup items. Use the registered shared-value exposure and parser checks, simultaneous paired intervals for complete-answer exact match, and a norm-matched control that intervenes on the same shared value tensor consumed by the sibling heads. That control would help distinguish a shared-value alignment effect from other configuration differences that could explain an accuracy gap. [OBS:knowledge/claims.jsonl] [OBS:experiment/prereg.md] [INFER]

```verdict
pass: true
claims:
  C-0142: supported
  C-0136: open
issues:
  - issue: "Later source snapshots and saved run records support the zero-screen finding for the audited search paths, but they cannot exclude an unrecorded filter in an unavailable historical revision or a filter in an unaudited run."
    counter_proposal: "Recover the historical source revision and replay value-option admission with the saved arguments. Record the scoring expression, its granularity, and any admissible option it rejects."
    severity: minor
  - issue: "The matched-memory answer test still appears in the running queue even though the audited zero-screen result closes its preregistered prerequisite."
    counter_proposal: "Apply the registered cancellation and park the joint-screen hypothesis. Resume a fresh matched-memory test only if a verified allocator exposes a value-option decision that joint scoring changes."
    severity: minor
```