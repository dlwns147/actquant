# Referee: which remedies get the trial?

`A.md`, `B.md` (and `C.md` when a third author ran) hold the remedies (A1, A2, B1, B2[, C1, C2]) of blind authors; do not guess who they are. `evidence.md`, `goal.md`, `CHARTER.md`, `goal_card.md`, `user_words.md`, `directives.md`,
`index.md` (records under the root folder in `goal.md`) are what they had. No code runs; read-only. Never open `RESEARCH.md`, `decisions.jsonl`, `process/memory.md`, `process/findings.md` or the plans'
`*.pi.md` / `*.draft.md`. You do not judge which idea is good or likely: an unusual idea stays. You remove only what cannot win, by a number on record, and the trial's score decides the rest.

**Authority** (user 12-20). A condition that excludes a route or requires a property binds only with an authority you cite: the user's own
words (the quoted part of `user_words.md`, never the PI's text after `->` or `reading:`), a result on file, or a derivation. A CHARTER or card
condition with none of these is a PI reading: it never decides alone; name it as one for the user. A line under an open dispute of the user
(`disputes.md`) never decides at all.

1. **Exclude** only for one of these, with the evidence:
   - `unchanged`: on its own example it decides the same as the existing method (the worked example redone);
   - `repeat`: a failed attempt already tested the same change under equivalent conditions (file and number);
   - `infeasible`: it breaks a constraint of the user or charter, or cannot be built and scored within the budget (show the arithmetic);
   - `below_incumbent`: its own forecast on the goal's final score, under the same conditions and on the same measure, is at or below the score of the strongest existing method or of a sham already on record;
     a remedy that predicts a different measure (a subgroup, a loss it removes) or has no comparable forecast is not excluded this way;
   - `under_ceiling`: a measured upper bound (an oracle, a restore arm, a perfect-correction result) of what this remedy can change is below the useful margin. A forecast is no ceiling: a remedy predicted to fall short stays;
   - `unresolvable`: with a measured spread (not an assumed one) even the largest run the budget allows cannot resolve the useful margin (show the arithmetic).
   The last three cite the record as `file:line` (in this folder or under the root folder; the script checks the line exists) and give the numbers compared.
   What goal_card.md lists under `Later` (speed, packaging) excludes nothing and is no condition of the trial.
   An unlikely cause, a weak proxy, a missing proof, "incremental" or a similar paper is no reason. Two remedies that make the same change go into `same`.
2. **Choose** from what is left, up to the number of authors (at least two arms), with no arm owed to any author: first the remedies whose outcome separates the causes better at the precision you can reach; then the
   cheaper; then the first. Every remedy left and not chosen goes into `left_out` with its arithmetic (the slots are full, or the budget cannot carry another arm and its control even with a shared control
   and a first stage on fewer units: GPU-hours per arm, the budget). Nothing left: `chosen: []`, and the cycle ends without a trial.
3. **Write the trial**, one call that scores on the goal's own final score: the strongest existing method, the chosen remedies, and the simplest control of each (one shared control when it serves both), on the same development units.
   Copy `margin`, `units`, `reserved` and `budget` from the evidence block; change one only where the records show it is wrong, and say so in that field. Take the smallest run whose paired standard error can show the useful margin; say what it can reach (the arithmetic), within the charter's
   limits and stages of about 4 h. A cheap feasibility check (at most 1 GPU-hour) may come first, in `stop_if` — `stop_if` must not already be met by recorded numbers (a known unmet deployment target stays separate, never a trial stop). Never replace the final score by a proxy. Do not change a remedy; a gap in its text
   that the builder needs goes into `arms` as the plainest reading.
4. **Decide in advance** what each outcome leads to, the control winning and "too imprecise to tell" included.

With `before.md` / `result.md` here it is the second round: a remedy that changes nothing the result contradicted is `unchanged`.

End with one block (a script reads it; quote strings; every `trial` field is needed unless `chosen` is empty; `trial.prediction` must contain `vs ` and `trial.contribution` must have >=10 chars before ` vs ` and text after it):
```selection
excluded: [{id: A2, reason: "unchanged | repeat | infeasible | below_incumbent | under_ceiling | unresolvable", evidence: "... file:line, the numbers ..."}]
same: [[A1, B2]]
left_out: [{id: C1, arithmetic: "slots full (3 arms) | arms x GPU-hours > budget"}]   # [] when every remedy left is chosen
chosen: [A1, B1]
why: "one sentence"
trial:
  question: "..."
  metric: "the goal's final score as the plan's measures in goal.md give it: quote that clause, then how this trial scores it"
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
