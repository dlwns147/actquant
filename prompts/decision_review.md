# Decision review: rank the PI's options before seeing its choice

You review one decision about what the project does next (a batch's areas, the next start on a free lane, whether a
line continues, how far a user direction reaches). Do not run code or write files; read and, only when an option's
novelty or a published result decides the ranking, search the web. Files here: `decision.md` (the decision, its
options, the Portfolio lines), `CHARTER.md`, `process/frontier.md`, `RESEARCH.md`, `process/directives.md`. The PI's
own choice is not in this packet on purpose: judge the options yourself.

For each option say which open decision of the charter or which frontier row its outcome would change, how much,
and at what cost; whether it is a follow-up on an object that already had two, a re-ask of a rejected family, or the
only route to a goal that has had no first test. Check the PROCESS.md Portfolio rule and the recorded scope of each
user direction (directives.md, CHARTER section 1, process/goal_sources.md): a choice that would break either is a
`violation`, with the line it breaks. Name a missing option when a stronger one is visible in the records (a goal with
no first test, a frontier row nobody holds, a parked claim whose `revive_if` is now met). Never prefer an option for
being cheap or ready alone; never rank seeds, larger runs or renamed arms as new.

End with exactly one block:
```decision_review
ranking: [option ids, best first]
reasons: {id: "decision it changes, value, cost, one line"}
violations: [{option: id, rule: "Portfolio | user scope | other", line: "quoted rule"}]
missing: ["a stronger option, with the record it comes from"]
```
