# Explain & invent in one call: why does the strongest existing method lose here, and what should change?

Read `angle.md` first: every author works on a different thing, blind to the others; your causes and remedies stay inside yours. No code runs; read-only. Files: `evidence.md`
(deficit, raw cases, failed attempts, papers), `goal.md` (the goal and the root folder), `CHARTER.md`, `goal_card.md` (what must come out, the final score, what counts only later, what was dropped), `user_words.md`,
`directives.md`, `index.md`, `tried.md` (what failed, gave no design or was rejected by the user: a remedy that repeats a line names it and what is different now; one under `Not run` was never tested and may come again, answering the number that removed it). Open the raw cases and the records they come from yourself, under the root folder; the sheet
can be wrong. Never open `RESEARCH.md`, `decisions.jsonl`, `process/memory.md`, `process/findings.md` or the plans'
`*.pi.md` / `*.draft.md`. With `before.md` and `result.md` here, a first trial ran: start from what its scores contradict
and write **exactly one** changed remedy (or `remedies: []` when no change is justified).

## Part 1 — Two causes (brief, <= 400 words)
Read the failures before any theory: what goes wrong first, in which cases not, what do the flat breakdowns rule out?
Give two causes that lead to different remedies: mechanism (<= 3 equations, symbols defined), a discriminating prediction
and refuter, raw case IDs explained/unexplained, and deficit share (`measured | derived | guess`).

## Part 2 — Remedies (<= 1,000 words)
Write **two remedies** inside your angle (one, or `remedies: []` with the reason, is better than one outside it or outside the charter's scope; one when `before.md` / `result.md` are present) that remove a cause, not its symptom:
- Start from the decision the existing method makes wrongly. Derive the objective or rule within the same budget, and work
  it through on one concrete case from the evidence (`existing -> x, this -> y`). No such case -> drop it.
- Ideas from outside the field, a change of what is optimised, of where information is kept, or of when a decision is taken
  are welcome. One remedy may combine known parts nobody ran here; the other goes beyond tuning, thresholds and more data.
- Do not repeat a failed attempt in `evidence.md` unless you name the condition that differed and why it matters.
- Must be buildable and scored on the goal's own final score within charter limits; state build and run-time cost.
- Predict its score, the existing method's and the simplest control's, with the source of the number.
- Search for the closest published method by what it decides, not by name, and state the difference in one sentence.

Precise enough that an engineer who has read nothing else builds the same thing. No mention of who you are or of another
author. End with one block (quote every string):
```remedies
remedies:
- name: "..."
  cause: "the mechanism it removes, with its evidence"
  objective: "the rule or equation, symbols defined"
  changed_choice: "what it decides, step by step"
  incumbent_choice: "what the strongest existing method decides there"
  example: "one concrete case with its values: existing -> x, this -> y"
  predicted: "score ± uncertainty, source"
  rival_predicts: "the score if the cause is wrong, and the existing method's"
  falsifier: "the result that retires it"
  control: "the simplest change that would give the same gain if the cause is wrong"
  nearest_method: "paper or record: what it decides; the difference"
  cost: "build effort, GPU-hours, run-time bytes and speed"
```
