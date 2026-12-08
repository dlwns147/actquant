The random-allocation study reached analysis before the team discovered that its baseline used less memory than the knapsack allocation. The redesigned experiment then stopped before launch because a required input was missing. Confidence is high in both process findings. Whether a small candidate pool hides better allocations, or knapsack already lies in the far tail of feasible performance, remains unknown. [OBS:recent/0049-T07-A/decision.yaml] [OBS:experiment/exec_report.md] [OBS:knowledge/INDEX.md]

### What worked and where effort was lost

Iteration 49 identified a consequential ambiguity in E-0013 (the comparison of random compression allocations with knapsack). At the 5.762 GiB cap, sampled allocations used about 5.3 GiB while knapsack used 5.762 GiB. Sampling under a shared cap answers how uniform feasible sampling performs. It cannot isolate allocation quality at equal memory use. Iteration 50 specified a new comparison within 0.05 GiB below each cap. The design stage could have distinguished those questions before the first run. [OBS:recent/0049-T07-A/decision.yaml] [OBS:recent/0050-T07-D/decision.yaml] [INFER]

Iteration 56 caught a different problem in E-0020 (the memory-matched follow-up). The preregistration pointed to a missing panel-item manifest. The input check stopped the ticket with zero jobs and zero GPU-hours, against an estimate of 26 GPU-hours for one completed experiment. The documented waste was a design and queue cycle. Neither C-0038 (a small, noisy pool hides winners) nor C-0046 (knapsack lies in the far tail) received a test from that ticket. [OBS:experiment/exec_report.md] [OBS:experiment/audit.json] [OBS:recent/0050-T07-D/decision.yaml]

### Failure patterns and directive conflicts

Iteration 52 requested an audit of E-0019 (the prose experiment testing whether compression error avoids answer-separating directions), yet its decision already described the hypothesis as refuted and moved the thread to STOP. The decision itself records that the final audit and verdict were missing. That conflicts with the rule requiring audited evidence for a claim-status change. The cheapest resolution is to audit the completed attempt against its frozen inputs and analysis. [OBS:recent/0052-T10-A/decision.yaml] [OBS:process/PROCESS.md]

Iteration 50 records `agreed: true` for a single owner vote. The zero disagreement rate therefore cannot establish independent agreement or diagnose rubber-stamping or self-preference. The current fabrication metric is missing, and the cited decisions establish neither executor bias nor graveyard reuse. [OBS:recent/0050-T07-D/decision.yaml] [OBS:process/signals.json] [INFER]

The PI requested multiple independent proposals at discovery. Iteration 48 records an owner choosing proposal development while the scout remained in discovery. Parallel child threads can satisfy that directive, so stage retention alone does not demonstrate a conflict. Whether the requested breadth was delivered should be checked against actual child-thread creation. [OBS:recent/0048-S2/decision.yaml] [OBS:process/directives.md] [INFER]

### Proposed changes

1. **`prompt-wording`** — Append to `rloop/prompts/D_design.md`: “For a resource-capped comparison, state whether the target is performance under a shared cap or at matched realized usage. Give each arm’s expected usage and the cheapest check that distinguishes those questions.” Iteration 49 motivates the change. Matching can alter the sampling distribution, so the wording preserves both scientific questions. Track redesigns caused by resource mismatch per capped comparison. [OBS:recent/0049-T07-A/decision.yaml] [INFER]
2. **`prompt-wording`** — Extend the existing input-existence instruction in the same prompt: “For each reused result, record the observed filename from the producing run. If you cannot inspect it, identify the producer or reconstruction step as an unresolved dependency.” The risk is extra bookkeeping for large input sets. Track missing-input rejections per queued redesign. [OBS:rloop/prompts/D_design.md] [OBS:experiment/exec_report.md] [INFER]
3. **`gate/budget/rule` — human approval required.** Add to the analysis decision rule: “When experimental evidence needed for a claim update lacks a passing audit, retain the prior claim status and request an audit of the existing attempt.” This can delay closure. Track premature status changes and time awaiting audit. [OBS:recent/0052-T10-A/decision.yaml] [INFER]

### Roadmap check

- **R1, automatic prompt patches:** The changelog does not document three unchanged, unreverted retro proposals. [OBS:process/CHANGELOG.md]
- **R2, prompt replay:** Nine prompt versions meet the history threshold. The earlier late-kill rate and current fabrication rate are missing, so neither comparison establishes deterioration. [OBS:process/signals.json]
- **R3, ranking tournament:** The second-round rate is 0.0 against a 0.3 threshold. The reviewed decisions do not establish repeated survival of lower-ranked candidates after higher-ranked candidates failed screening. [OBS:process/signals.json] [INFER]
- **R4, aggregate charts:** The engine counts 50 iterations against a threshold of 40. That independently triggers the item at 521 metric records. [OBS:process/signals.json] [OBS:process/ROADMAP.md]

```roadmap
triggered:
  - id: R4
    evidence: "signals.iterations = 50 >= 40"
```