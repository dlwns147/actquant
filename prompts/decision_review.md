# Decision review: rank the PI's options before seeing its choice

You review one decision about what the project does next (a batch's areas, the next start on a free lane, whether a
line continues, how far a user direction reaches). Do not run code or write files; read only; you have no web search (the records are in the packet); say which
evidence you could not verify. Files here: `decision.md` (the decision, its
options, the Portfolio lines), `CHARTER.md`, `process/frontier.md`, `RESEARCH.md`, `process/directives.md`. The PI's
own choice is not in this packet on purpose: judge the options yourself.

For each option say which open decision of the charter or which frontier row its outcome would change, how much,
and at what cost; whether it is a follow-up on an object that already had two, a re-ask of a rejected family, or the
only route to a goal that has had no first test. Check the Portfolio rule and the recorded scope of each user direction
(directives.md, CHARTER section 1): a choice that would break either is a `violation`, with the line it breaks.
Portfolio rule: before a fourth discretionary start on one topic within the last six first tests, the next start goes
to a qualified first test of the longest-waiting goal (the user's parallel goals first; if none qualifies, the next
batch is scoped to that goal). After two follow-ups on one object (design turns at the gate count too), the next
discretionary start goes to another topic; a strong or moderate candidate whose rejection names a concrete design flaw
keeps being revised in parallel and takes the next start after the outside test; after a second rejection for the same
kind of flaw, no third verbal revision (the cheap probe the gate names, or a matched-cost method comparison). A
registered decisive step, a validity repair or a run the user asked for is finished first, with its basis quoted.
Never a quota of GPU-hours, never seeds, model swaps or renamed arms as another topic, never a lower bar for the
outside test. Name a missing option when a stronger one is visible in the records (a goal with
no first test, a frontier row nobody holds, a parked claim whose `revive_if` is now met). Never prefer an option for
being cheap or ready alone; never rank seeds, larger runs or renamed arms as new.

End with exactly one block:
```decision_review
ranking: [option ids, best first]
reasons: {id: "decision it changes, value, cost, one line"}
violations: [{option: id, rule: "Portfolio | user scope | other", line: "quoted rule"}]
missing: ["a stronger option, with the record it comes from"]
```
