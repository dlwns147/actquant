The clearest avoidable expense was auditing a power calculation after the project already knew the historical data could not deliver the required benchmark verdict. Blind review also deserves less weight as a ranking signal. Across 19 paired reviews, both reviewers preferred their own answer in 17 pairs. The execution audits still found concrete defects, and none of the four deferred tooling items meets its trigger. [OBS:process/directives.md] [OBS:process/metrics.jsonl] [OBS:experiment/audit_codex.md] [OBS:process/signals.json]

### What worked

Iteration 18 assigned one archive-only experiment to distinguish three explanations for the knapsack baseline’s wins. Splitting examples by whether the full-precision reference was correct could distinguish correction of reference errors from preservation of correct answers, using outputs already collected. Iteration 16 likewise routed the claim that a small candidate pool hid better configurations to its existing uniform-sampling experiment. Both decisions identified a result that could change the conclusion and avoided commissioning a duplicate test. [OBS:recent/0018-T09-S1/decision.yaml] [OBS:recent/0016-T07-S1/decision.yaml]

### Waste and failure patterns

E-0001, the fresh-item eligibility and statistical-power diagnostic, stopped after one failed audit and part of a repair round. Its eligibility counts were informative. Its full-grid verdict was already inconclusive because the required 200-item HELMET grid comparison was unavailable at every memory budget. Preregistration should have separated the deliverable counts from the power calculation whose repair could no longer change that verdict. The records do not establish a comparable pattern of hypotheses repeatedly surviving adversarial review only to die at final analysis. [OBS:process/directives.md] [OBS:process/signals.json]

Codex preferred its own answer in 19 of 19 reviews and Claude in 17 of 19. This establishes self-preference in the recorded choices, while its cause remains unknown. Citation checks verified all 24 entries checked across seven batches, which establishes bibliographic verification only. The supplied records do not establish systematic graveyard violations or executor bias. [OBS:process/metrics.jsonl] [INFER]

Iteration 28 waited for E-0012, the test of whether answer stability under prompt reordering predicts the better compression configuration. Its audit found that the predicted winner matched the archived winner at only one of four memory budgets, against a requirement of four. The auditor also found all ten execution logs missing and a bar chart with a truncated baseline. The result remains audit-failed. This is concrete evidence that an executor’s completed report can receive substantive scrutiny. [OBS:recent/0028-T11-S1/decision.yaml] [OBS:experiment/audit_codex.md]

### Directive conflict and proposed changes

- **gate/budget/rule — require explicit commit authorization.** The roadmap implementation procedure calls for a commit after tests and peer review pass. The PI requires an explicit request to commit. Amend the roadmap rule in `rloop/PROCESS.md` to read “After tests and peer review pass, leave the reviewed patch uncommitted unless the PI explicitly requests a commit.” The risk is an approved patch awaiting integration. Measure roadmap commits lacking a recorded PI request, with a target of zero. [OBS:process/PROCESS.md] [OBS:process/directives.md]
- **prompt-wording — identify an impossible verdict before execution.** Add to `S6_prereg.md` “For each primary verdict, name the required comparator and eligible observations. If either is already unavailable, state which remaining outputs can still change a decision.” The risk is prematurely dismissing a recoverable input. Track repair rounds spent on verdicts documented as impossible before submission. [OBS:process/directives.md] [INFER]
- **prompt-wording — make queue decisions executable.** Iteration 30 parked a hypothesis and requested its split in the same decision. The engine ignored the split. Add to `decide.md` “Check every requested split against the claim status after applying the same vote’s status changes.” The risk is a small increase in vote length. Count ignored splits per split request in subsequent apply logs. [OBS:recent/0030-S3/apply_log.md]

### Roadmap check

**R1, automatic prompt patches**, lacks three documented unchanged, unreverted retro adoptions. **R2, regression replay**, has five prompt versions, but fabrication flags per review remained zero and both late-kill rates are unavailable. **R3, candidate tournaments**, has a second-round rate of 0.20 against a 0.30 trigger, without documented repeated ranking reversals at adversarial review. **R4, metric charts**, has 349 metric records and 30 iterations against respective triggers of 2,000 and 40. [OBS:process/CHANGELOG.md] [OBS:process/signals.json] [OBS:process/ROADMAP.md]

```roadmap
triggered: []
```