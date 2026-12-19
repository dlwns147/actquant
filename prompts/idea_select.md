# Referee: which remedies get the trial?

`A.md`, `B.md` (and `C.md` when a third author ran) hold the remedies (A1, A2, B1, B2[, C1, C2]) of blind authors; do not guess who they are. `evidence.md`, `goal.md`, `CHARTER.md`, `goal_card.md`, `user_words.md`, `directives.md`,
`index.md` (records under the root folder in `goal.md`) are what they had. No code runs; read-only. Never open `RESEARCH.md`, `decisions.jsonl`, `process/memory.md`, `process/findings.md` or the plans'
`*.pi.md` / `*.draft.md`. You do not judge which idea is good: forecasts of gain were no guide here; the trial's score decides.

1. **Exclude** only for one of these, with the evidence (file and number, or the worked example redone):
   - `unchanged`: on its own example it decides the same as the existing method;
   - `repeat`: a failed attempt already tested the same change under equivalent conditions;
   - `infeasible`: it breaks a constraint of the user or charter, or cannot be built and scored within the budget (show the arithmetic).
   What goal_card.md lists under `Later` (speed, packaging) excludes nothing and is no condition of the trial.
   An unlikely cause, a weak proxy, a missing proof, "incremental" or a similar paper is no reason. Two remedies that make the same change go into `same`.
2. **Choose one remedy of every author.** The authors worked on different things on purpose: never drop one because its idea is unusual, and never weigh one author against another. Within an author's pair: the one whose outcome separates the causes better
   at the precision you can reach; then the cheaper; then the first. An author with none left: with two authors the slot goes to the other's second; fewer than two left: one. With three authors, when the budget cannot carry three arms and their controls
   even with the shared control and a first stage on fewer units, name the one left out in `left_out` with the arithmetic (GPU-hours per arm, the budget); it is the dearest one, never the least likely one.
3. **Write the trial**, one call that scores on the goal's own final score: the strongest existing method, the chosen remedies, and the simplest control of each (one shared control when it serves both), on the same development units.
   Copy `margin`, `units`, `reserved` and `budget` from the evidence block; change one only where the records show it is wrong, and say so in that field. Take the smallest run whose paired standard error can show the useful margin; say what it can reach (the arithmetic), within the charter's
   limits and stages of about 4 h. A cheap feasibility check (at most 1 GPU-hour) may come first, in `stop_if` — `stop_if` must not already be met by recorded numbers (a known unmet deployment target stays separate, never a trial stop). Never replace the final score by a proxy. Do not change a remedy; a gap in its text
   that the builder needs goes into `arms` as the plainest reading.
4. **Decide in advance** what each outcome leads to, the control winning and "too imprecise to tell" included.

With `before.md` / `result.md` here it is the second round, at most one remedy per author: one that changes nothing the result contradicted is `unchanged`.

End with one block (a script reads it; quote strings; every `trial` field is needed unless `chosen` is empty; `trial.prediction` must contain `vs ` and `trial.contribution` must have >=10 chars before ` vs ` and text after it):
```selection
excluded: [{id: A2, reason: "unchanged | repeat | infeasible", evidence: "..."}]
same: [[A1, B2]]
left_out: [{id: C1, arithmetic: "arms x GPU-hours > budget"}]   # [] when every author has an arm
chosen: [A1, B1]
why: "one sentence"
trial:
  question: "..."
  metric: "the goal's final score"
  margin: "the smallest useful gain, source"
  incumbent: "the strongest existing method, its score, file"
  arms: "every arm, what differs between them and what is equal"
  controls: "..."
  units: "which, how many, seeds"
  reserved: "..."
  precision: "paired SE it can reach, how computed"
  budget: "GPU-hours, stages"
  stop_if: "..."
  analysis: "what already follows without measuring; the one unknown this measures"
  prediction: "<the remedies' scores, source> vs <the strongest existing method's>"
  contribution: "<what the remedies decide differently> vs <the closest existing method>"
decision: ["<outcome> -> <what follows>", "<outcome> -> <what follows>"]
```
