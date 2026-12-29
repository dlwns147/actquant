# Research Charter

> Written by the person who owns the project. Every session and every model call follows it first.
> Change it whenever you want; record the change in one line at the bottom.

## 1. Goal
<!-- Organized, not a list of messages: when the user adds or changes research direction (a goal, an area, a
priority, a criterion), the researcher folds it into the right subsection below at once, rewriting it so the whole section
reads as one current goal, and appends the user's words verbatim with the date to process/goal_sources.md
(templates/goal_sources.md), citing its id here, e.g. "(G-7)". Scouts, gates and reviews read this section. -->
### 1.1 Main goal
<!-- the question this project answers / what it must achieve, 1-3 sentences, with the success criterion -->
**Deliverable components.** For each: its user goal source (G-id), the artifact or answer required, its acceptance
criterion and the evidence still missing. A component must be necessary to satisfy the user's goal; a candidate,
comparison, setting, benchmark or intermediate claim is not a component unless the user explicitly requires that
output. The researcher records status and evidence in RESEARCH.md Now and revalidates components and assignments whenever the
goal changes.
Each component also says how it is closed: `deliverable: experiment` (the default: a measured result) or
`deliverable: math` (a derivation reviewed as a proof: assumptions, statement, proof; measurements for its constants
and assumption checks, for the predictive assessment of every model it proposes (scored against a simple strong rival
before the model is relied on or credited), and for the final acceptance test if this line names one).
**Component structure** (when a goal has several parts that share a budget or interact): the parts and the decision
unit of each; what is shared (budget, memory, time); the measure that fits each part and how it was validated for
that part; how part costs convert to one objective (and its check); known interactions. Designs choose the shared
parts jointly and attribute one part's effect with the others matched (prereg `Contrast:`).
<!-- - D1 (G-..): <artifact / answer> — deliverable: experiment | math — acceptance: ... — missing: ... — open | in progress | done (evidence) -->
### 1.2 Areas
<!-- the sub-goals / areas in scope, each one line with its priority and the user's source id -->
### 1.3 How work is chosen
<!-- priorities between areas, what runs in parallel, what is suspended (only by the user's explicit words) -->
### 1.4 Rules the user set for the research
<!-- e.g. "differences must show on benchmark accuracy", "no baselines below the published recipe"; process rules go to process/directives.md -->

## 2. Scope
- In scope:
- Search for problems: <!-- the user's: how far it may go (inside the goal / adjacent areas / anywhere), the most GPU-h it may take, and whether the
  researcher may change the goal or must ask; empty = inside the goal -->
- Contributions: <!-- explanations / methods / both. Explanation-only scopes run dry when candidate and rival
  predictions keep coinciding; methods derived from established mechanisms are a common way out -->
- Out of scope (never propose): heuristic, incremental or superficial ideas;

## 2b. Weak for this project
<!-- Patterns that look like research here but are not (the value gate and the scouts read this). Add one whenever
you reject an idea, with an example id. e.g. "moving a restart trigger between reminders (C-0181 / C-0190): a knob" -->

## 3. Baselines
<!-- the strongest measured baselines every result is compared with (paper / repo, command, reported value) -->

## 3b. Evaluation suite (versioned: Suite v1)
<!-- One place where the comparison is fixed; every prereg cites `Suite: vN` and lists only its deviations. Per decision
the project makes: the representative tasks and why they decide it (cover the settings the goal names, not one
benchmark); source command / harness revision; dataset, split and the independent unit; model / checkpoint and
precision; rendered prompt, shots, chat template; decoding, generation cap, stops and fallback; scorer and aggregation;
each baseline's recipe (released code or stated deviations), its resource unit (bytes, compute, latency) and the
runtime it must run on; rows that are smoke-only or proxies, marked. A change bumps the version (## Changes). -->

## 4. Resources
- Compute: <!-- e.g. SLURM partition, ssh server gs15 GPUs 6-7 -->
- Idle lanes: fill  <!-- fill | report: report keeps idle GPU lanes as a Now line (no wake, no batch for them); for math-first projects -->
- Cycle: 4 h  <!-- wall clock from submission to a readable result per run; a longer value needs a reason -->
- Per-experiment cap: <!-- GPU-hours, only when the owner gave a number, in their words; empty = no cap, and nothing waits for one -->
- Model budget: <!-- e.g. an agent or model call <= $10 -->

## 5. What counts as a result
<!-- the endpoint and paired intervals against the measured baselines; for methods, the matched-cost unit; the
Breakdown factors every result is read by -->

## Changes
<!-- date · what changed -->
