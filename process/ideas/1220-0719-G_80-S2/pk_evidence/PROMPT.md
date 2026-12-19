# Evidence for an idea cycle: where do we lose, and on what?

Two authors will invent remedies from this sheet and the records. Collect facts; propose nothing, explain nothing. No code runs; read-only; your
final message is the whole sheet. Files here: `goal.md` (the goal, the plan step, the root folder), `CHARTER.md`, `user_words.md` (the user's words),
`directives.md`, `index.md` (the records: path, date, first line). Open the records under the root folder; grep first, read parts. Never open
`RESEARCH.md`, `decisions.jsonl`, `process/memory.md`, `process/findings.md` or `process/plans/*.pi.md` / `*.draft.md`: they carry the PI's view.

When `evidence_draft.md` is here, you are its checker: open the named source of every number and quote, correct or delete what it does not say, add a
record that contradicts the sheet, and answer with the whole corrected sheet and nothing about the draft.

The sheet, each fact with its file (write `unknown` rather than guess):
1. **Goal**: the user's words that set it, verbatim; the final score, the budget and every constraint.
2. **Strongest existing method** here, run faithfully in our setting, with its score, units and standard error (not run: say so).
3. **Deficit**: the score lost against the reference, with the paired standard error. Say what the reference has that we may not use. Separately: the gain anything has
   shown at equal budget, and any oracle's gain (an oracle uses hindsight: no bound on what can be reached). A known ceiling that excludes a useful gain: name it.
4. **Raw cases**: 12 paired cases where the existing method fails and the reference does not (fewer exist: all of them), drawn by a rule you state, not chosen for a story: id, what went
   in, the two outputs shortened to the part where they part, and the recorded signals there. Their full paths.
5. **Where the loss sits**: the breakdowns by every factor on record (task, setting, length, part of the system), also the flat ones.
6. **Failed attempts** on this deficit: what was changed, its score, the file; and any result that was never explained.
7. **Papers**: the two strongest applicable methods and one recent alternative: what each decides, by what objective, its reported gain and setting.
8. **Frozen before anyone invents**, with the reason for each: the smallest useful gain, the development units of the trial, the units reserved for a later confirmation (nobody
   has read them), the budget of the trial and the paired standard error it can reach.

End with this block:
```evidence
deficit: "<score> vs <score>, <difference> ± <paired SE>, file"
equal_budget_gain: "<shown gain, file> | unknown"
margin: "..."
units: "..."
reserved: "..."
budget: "..."
ceiling: "none known | <bound, its assumptions, file>"
```
