The loop produced a clear negative result for answer stability under prompt shuffling, but two other experiments consumed 45 jobs and ended with their claims untested. [OBS:experiment/audit_codex.md] [OBS:process/metrics.jsonl] The clearest process defect is that the human-readable audit and machine-readable record disagree about the shuffle experiment’s final status. Resolving that discrepancy would protect the next research decision at little cost. [OBS:experiment/audit.json] [INFER]

### What worked

In iteration 25, E-0012 tested whether the compression configuration whose answers changed least when demonstrations were reordered also won on the historical benchmark. Across 201 synthetic prompts from three generator seeds, shuffle agreement picked the historical winner at only one of four memory budgets. The preregistration required four matches. Even at the sole matching budget, the paired 95% interval for the agreement difference included zero. The written audit traced all eight configuration runs to execution transcripts, so a reader can inspect why the prediction failed. [OBS:experiment/audit_codex.md]

### Waste and failure patterns

Iteration 22 spent 39 jobs and 0.296 measured GPU-hours on E-0009, the module-precision threshold test. Iteration 19 spent six jobs and 1.574 measured GPU-hours on E-0002, the class-preference offset test. Both ended with failed audits after two fix rounds. The proposal stage could have challenged the hand-set threshold before E-0009 reached execution. For E-0002, the records establish failed verification but do not establish that the hypothesis should have died earlier. [OBS:process/metrics.jsonl] [OBS:process/directives.md] [INFER]

Iteration 31 added seven hypotheses about projected compression error while the parent experiment was pending. Its apply log records four verified references, but verification does not establish that the follow-ups deserved experiments. The current proposal prompt already limits each thread to three untested claims without experiments and defers mechanism probes until the first comparison returns. Check that existing rule before adding another gate. [OBS:recent/0031-T10-S3/apply_log.md] [OBS:recent/0031-T10-S3/decision.yaml] [OBS:rloop/prompts/P_propose.md] [INFER]

Both reviewers preferred their own drafts in all four reviews across iterations 1 and 2. That small sample warrants checking the reviewers’ stated objections against later outcomes. It cannot establish systematic self-preference or executor bias. The zero-round queue decisions also contain empty votes, so their `agreed: true` fields provide no evidence of independent endorsement. I found no demonstrated fabricated citation or graveyard revival in these examples. [OBS:process/metrics.jsonl] [OBS:recent/0019-S7/decision.yaml] [OBS:recent/0031-T10-S3/apply_log.md] [INFER]

### Directive conflicts and proposed changes

1. **`prompt-wording` — make the PI’s search priority explicit.** The PI requires at least three theory-derived search metrics or methods before further diagnostics. The proposal prompt permits two solutions and asks for the single most discriminating measurement. Append to `rloop/prompts/P_propose.md`: “When the search-priority directive applies, evaluate at least three distinct search metrics or methods. State each derivation, nearest previous attempt, falsifier, and smallest feasible comparison. Assign independent survivors to separate threads and queue up to three within capacity.” The risk is padding a weak third candidate. Measure the fraction of applicable proposals with three distinct derivations and report how many survive review. [OBS:process/directives.md] [OBS:rloop/prompts/P_propose.md] [INFER]

2. **`gate/budget/rule` — reconcile audit status before changing a claim.** For E-0012, the final written audit and iteration decision report a pass, while `audit.json` records both `pass: false` and `decisive_pass: false`. Add to the analysis admission rule: “If final audit records disagree, retain the existing claim status and reconcile the records against the final signed-off audit before applying a status change.” This requires human approval. A stale record could delay a valid update. Measure unresolved discrepancies and claim changes applied during a discrepancy. [OBS:experiment/audit.json] [OBS:experiment/audit_codex.md] [OBS:recent/0025-S7/decision.yaml] [INFER]

### Roadmap check

- **R1, reviewed prompt patches.** The changelog does not document three unchanged, unreverted retro proposals. [OBS:process/CHANGELOG.md]
- **R2, prompt replay.** Six prompt versions satisfy the history requirement, but both current regression measures are null. Deterioration is unknown. [OBS:process/signals.json]
- **R3, candidate tournament.** The second-round rate is 0.20 against a 0.30 trigger. The supplied decisions do not establish repeated reversals where lower-ranked candidates survived adversarial review and the leaders failed. [OBS:process/signals.json] [OBS:recent/]
- **R4, aggregate charts.** The engine counts 431 of 2,000 metric records and 35 of 40 iterations. Iteration label 40 is an identifier, while the trigger uses the computed count. [OBS:process/signals.json] [OBS:process/ROADMAP.md]

```roadmap
triggered: []
```