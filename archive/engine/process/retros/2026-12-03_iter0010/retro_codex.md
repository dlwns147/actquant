Iteration 2’s audit of fresh benchmark items found a missing grid-search comparison that made its preregistered verdict necessarily inconclusive. Iteration 10 exposed a second weakness when a retrieval diagnostic reached execution with its outcome measure and memory-matching rule still disputed. Both failures are documented. The benefit of catching them before preregistration remains untested. [OBS:process/directives.md] [OBS:prev/decision.yaml] [INFER]

### What worked

Iteration 2 established which tasks lacked fresh, independent queries. The principal investigator (PI) used that information to distinguish a prospective six-task verdict from historical reporting, while leaving the experiment’s power estimate unresolved pending audit. Iteration 10 also preserved the checker’s specific objections in the decision record, and subsequent coordination paused the retrieval thread before any recorded GPU expenditure. [OBS:process/directives.md] [OBS:prev/decision.yaml] [OBS:process/metrics.jsonl] [OBS:process/signals.json]

### Waste and failure patterns

- **A decisive prerequisite surfaced during execution.** E-0001, the fresh-item and statistical-power audit, went through one failed audit and part of a fix round despite the absence of HELMET-200 grid outputs at every budget. Checking comparator coverage during diagnosis would have preserved the useful item inventory and identified the unreachable verdict before simulation work. The aggregate record shows zero GPU-hours used. The attributable token cost is unknown. [OBS:process/directives.md] [OBS:process/signals.json] [INFER]
- **Agreement concealed unresolved objections.** Across ten iterations, each model preferred its own answer in all ten blind reviews, yet all seven recorded decisions agreed in round one. Iteration 10 illustrates the distinction: both voted to execute E-0005, the archived key-precision retrieval diagnostic, while one explicitly escalated two unresolved design objections after two synthesis rejections. These counts establish self-preference and a gap in the execution guard. They do not establish which reviewer was right. [OBS:process/metrics.jsonl] [OBS:prev/decision.yaml] [OBS:process/PROCESS.md]
- **Other failure modes have weaker evidence.** The engine verified all 17 references it checked across iterations 1–3, and all 20 reviews recorded zero fabrication flags. Those checks establish reference identity only. The supplied records do not establish a graveyard revival or executor bias, and the metrics contain no execution-audit rows from which to estimate the latter. [OBS:process/metrics.jsonl] [INFER]

### Directive conflicts

Iteration 3 split six diagnostic threads while the charter called for a new search metric or method. The PI subsequently required at least three mathematically derived alternatives in each upcoming problem-framing or hypothesis answer. That requirement is feasible, but counting thread splits as progress allowed diagnostics to fill the portfolio. For iteration 10 specifically, the later pause supersedes the earlier execution vote until the key-precision heuristic is derived or dropped. [OBS:recent/0003-S3/apply_log.md] [OBS:process/directives.md] [OBS:process/metrics.jsonl]

### Proposed changes for PI decision

| Class and target | Exact addition | Risk and measure |
|---|---|---|
| `prompt-wording` · `S1_diagnose.md` | “For every required comparator, name the stored artifact and verified coverage by task and budget. Mark unknown coverage explicitly and identify which verdict remains reachable.” | Inventory work can grow. Count locked experiments later forced inconclusive by a prerequisite discoverable at diagnosis, as in iteration 2. [INFER] |
| `prompt-wording` · `S2_problem.md` and `S3_hypothesis.md` | “For each of at least three competing methods or metrics, give the derived decision quantity, what it selects, a falsifier, and the smallest fresh-item GPU test. List diagnostics separately.” | Quotas can encourage superficial variants. Count distinct compliant procedures reaching a locked test after each split. [INFER] |
| `gate/budget/rule` · `rloop/PROCESS.md` §6, requires PI approval | “After two synthesis rejections, hold execution of that experiment if an unresolved objection changes the measured outcome or eligible comparisons. Resume after checker-confirmed correction or explicit PI disposition. Other threads continue.” | Disputed objections can delay valid work. Track affected-thread delay and executions begun with either objection unresolved. [INFER] |

### Roadmap check

All four items remain deferred. R1, automatic adoption of retro proposals, lacks three documented unchanged adoptions. R2, prompt-version regression testing, has two versions, but both late-kill rates are unknown and both fabrication-flag rates are zero. R3, pairwise candidate ranking, has a second-round decision rate of zero against a 0.30 trigger and no documented repeated ranking reversals at adversarial review. R4, aggregate reporting charts, has 142 metric records and 10 iterations against thresholds of 2,000 records or 40 iterations. [OBS:process/CHANGELOG.md] [OBS:process/ROADMAP.md] [OBS:process/signals.json]

```roadmap
triggered: []
```