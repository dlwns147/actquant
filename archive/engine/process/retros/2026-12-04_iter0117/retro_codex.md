# Process retro

The audit and verdict machinery closed a search proposal at zero GPU-hours and established a corrected baseline comparison. The clearest waste came from a pilot whose outcomes could not answer its research question, a size check that mistook evaluations for independent units, and a provenance check that arrived after a thread had already opened. These findings are grounded in the execution records and ledger. The roadmap signals meet only the reporting trigger. [OBS:process/metrics.jsonl] [OBS:knowledge/graveyard.jsonl] [OBS:process/signals.json]

## What worked

- **Iterations 66 and 130.** The corrected-grid comparison (E-0023) passed audit after one fix at zero GPU-hours. The compound compression-exchange test (E-0039) also passed after one fix at zero GPU-hours, and the engine applied its preregistered kill rule. [OBS:process/metrics.jsonl] [OBS:recent/0130-S7/decision.yaml] [OBS:knowledge/graveyard.jsonl]
- **Iterations 74 and 82.** The uniform-allocation test (E-0022) used 25.80 measured GPU-hours across 16 jobs and passed audit with zero audit fix rounds. Its negative result narrowed the case for uniform sampling. The PI kept structured search open because the test sampled the bulk of the space and left the high-performing tail unresolved. [OBS:process/metrics.jsonl] [OBS:process/directives.md]

## Waste and failure patterns

- **Iterations 79, 80 and 92.** The redundant-evidence pilot (E-0027) failed after two fix rounds and 18 self-reported GPU-hours, with zero jobs recorded in the execution metric. The PI identified parser failures on verbose reference answers and a compressed arm at the scoring floor. The design review should have required evidence that the scorer could register the proposed reversal before the full pilot. [OBS:process/metrics.jsonl] [OBS:process/directives.md] [INFER]
- **Iteration 105.** The allocation-coverage replay (E-0034) spent two fix rounds on repeated size warnings. The 520 seed evaluations belonged to one trajectory, which was the decision unit. The PI authorized a re-audit of existing artifacts at zero GPU-hours. Separately, iterations 66 and 131 logged the same JSON serialization error in the corrected-grid comparison and the incumbent-search experiment (E-0040). [OBS:process/metrics.jsonl] [OBS:process/directives.md]
- **Iterations 117, 126 and 127.** The shared-value ranking question (C-0136) opened a thread before the audited code trace (E-0042) established that the traced search paths had no per-head filter. Discovery could have requested that trace before opening the thread. [OBS:prev/decision.yaml] [OBS:recent/0126-S7/decision.yaml] [OBS:knowledge/graveyard.jsonl] [INFER]
- Across 44 parsed reviews with a recorded preference, Claude preferred its own work in 20 of 22 and Codex in 21 of 22. That warrants tracking alongside concrete objections and their dispositions. Iteration 104 verified one of two checked citations. The verification log does not establish fabrication. The reviewed records do not establish rubber-stamping, executor favoritism, or graveyard evasion. [OBS:process/metrics.jsonl] [INFER]

## Directive conflict and proposed changes

- **Scout output — gate/budget/rule.** The PI requires four independent thread splits per main discovery scan, each with a derived proposal and minimal proof of concept. The discovery prompt forbids proposing methods, permits zero gaps, and routes thread creation through a configurable cap. Iteration 117 split one. Replace the opening prohibition with “For each qualifying gap, state a theory-derived metric or method, a falsifier, and the cheapest proof of concept with win and kill rows.” Set the main-scan split allowance to four and have the PI resolve how to handle scans with fewer than four defensible gaps. Risk is quota-driven duplication. Track distinct qualifying splits per scan and closures for overlap or missing prerequisites. [OBS:rloop/prompts/S2_problem.md] [OBS:process/directives.md] [OBS:prev/decision.yaml] [INFER]
- **Design review — prompt-wording.** Add to `D_design.md` the sentence “For a ranking reversal, demonstrate scorer behavior on known correct and incorrect rendered outputs, and report whether every required arm has measurable headroom on a small non-verdict fixture.” This addresses the parser and floor failure. Risk is added pilot effort and fixture overconfidence. Track parser- or floor-related failures first discovered after admission. [OBS:process/directives.md] [INFER]
- **Preregistration and smoke test — prompt-wording.** Add to `D_design.md` the sentences “Name the independent decision unit and its count. List nested evaluations separately. The one-item command must write and read back the actual result schema.” This addresses the trajectory-count ambiguity and recurring serialization crash. Risk is extra fixture maintenance. Track repeated size warnings and serialization failures after the one-item check. [OBS:process/metrics.jsonl] [INFER]

## Roadmap check

- **R1** lacks three documented, unchanged, unreverted retro patches. **R2** has 11 prompt versions, but the late-kill rate is unchanged at 1.0 and the current fabrication rate is unavailable. **R3** has a round-two rate of 0.0 and the supplied decisions do not establish repeated rank reversals at adversarial review. **R4** meets its iteration threshold with 117 iterations. [OBS:process/CHANGELOG.md] [OBS:process/ROADMAP.md] [OBS:process/signals.json] [OBS:recent/]

```roadmap
triggered:
  - id: R4
    evidence: "signals.iterations = 117 >= 40"
```