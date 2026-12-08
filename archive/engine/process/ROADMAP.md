# Roadmap — tooling to build only when this project's evidence says it is needed

Items here are deliberately **not implemented** in the template. Each has a trigger that can be checked against
`process/signals.json` (computed by the engine from `metrics.jsonl` and `STATE.yaml` before every retro).

How an item gets built:
1. Retros run automatically every `retro_every` iterations (`rloop.json`, default 10) or on `python -m rloop retro`.
   Each model independently checks the triggers below and reports which are met, with the signal values as evidence.
2. If **both** retros report the same item as triggered, the engine raises a non-blocking escalation (the loop keeps running).
3. The human approves by running `python -m rloop roadmap implement <ID>`. Claude implements it in this project's
   copy, the test commands run, and Codex reviews the diff. The change is committed only if tests pass **and** the review
   passes; otherwise it stays uncommitted for the human to inspect. Claude updates the item's status and
   `process/CHANGELOG.md`.

Status values: `deferred` → `proposed` (trigger met) → `done` | `rejected` (human decided not to build it; say why).

---

## R1 — Retro proposals as reviewed prompt patches
- Status: deferred
- What: retro emits concrete prompt diffs; the other model reviews them; `prompt-wording` diffs that both approve are
  applied automatically and logged in `process/CHANGELOG.md`. Gate/budget/rule changes still need the human.
- Why deferred: we do not yet know whether retro proposals are good enough to apply without a human reading them.
- Trigger: `process/CHANGELOG.md` has **≥ 3 entries** that applied a retro proposal unchanged, **and** none of them was
  later reverted.
- Acceptance: a test where a mock retro proposes a wording diff, the peer approves, and the prompt file + CHANGELOG change;
  a rule-level diff is never auto-applied.

## R2 — Prompt regression check by replay
- Status: deferred
- What: `python -m rloop replay --iters N` re-runs the independent + review phases of past iterations with the current
  prompts (read-only, outputs under `process/replays/`) and compares fatal-flaw counts, fabrication flags and vote
  agreement against the original run.
- Why deferred: needs a history of real iterations under at least two prompt versions.
- Trigger: `signals.prompt_versions ≥ 2` **and** after the latest prompt change, `late_kill_rate` (kills at S8 vs. S5)
  or `fabrication_flags_per_review` is worse than before the change.
- Acceptance: replay of 2 recorded iterations in mock mode produces a comparison table; never modifies knowledge/ or STATE.

## R3 — Pairwise tournament for ranking many candidates
- Status: deferred
- What: when a stage produces more than ~6 candidates, rank them by pairwise comparisons (both models, blind, both orders)
  instead of a single ranked shortlist in the synthesis.
- Why deferred: with few candidates the synthesis ranking is enough and a tournament multiplies model calls.
- Trigger: `signals.round2_rate ≥ 0.3` over the last 10 decisions (frequent disagreement on what to do next), **or** a
  retro shows top-ranked candidates were repeatedly killed in S5 while lower-ranked ones survived.
- Acceptance: mock test with 8 candidates yields a total order; the call count is bounded and logged in metrics.

## R4 — Aggregate metric charts in the report
- Status: deferred
- What: add a metrics tab to `process/report.html` (already built by `python -m rloop report`, which shows the history,
  the stage track and cumulative spend): decisions per stage, agreement / round-2 rate over time, self-preference in
  blind reviews, citation verification rate, audit fix rounds, kills per stage, each with the prompt version marked.
- Why deferred: the timeline and `python -m rloop roadmap signals` are enough while the history is short.
- Trigger: `signals.metrics_lines ≥ 2000` **or** `signals.iterations ≥ 40`.
- Acceptance: report builds from the smoke-test project; works offline; no new dependencies.
