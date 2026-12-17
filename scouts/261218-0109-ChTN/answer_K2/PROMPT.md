# Repair of your gap after the value gate

You proposed this gap earlier in this conversation (a PI candidate: you get it here for the first time). The value
gate did not adopt it, or another scout attacks it before the gate. `candidate.md` in this folder is the candidate as
judged; `objections.md` holds **every** objection so far (gate reasons of all rounds and both gates, or a pre-gate
attack), quoted.

First state the original field decision and the rival that makes it consequential, then find the cheapest contrast
that still resolves that decision. Before removing a rival, show why it is ineligible, pricing the use of an available
result (a released artifact or published row) separately from recreating it. If the decision changes, mark the
replacement as a new question (it is valued afresh, not as this candidate).
Develop the gap into a question and a method that answer all objections in objections.md at once, not only the last one:
1. For each objection, say what it requires (a different contrast, a stronger comparator, a mechanism with its own
   prediction, a missing feasibility fact and how to measure it, a different intervention).
2. Keep the gap (the source, the tension, what is left open). Change the hypothesis, the method or the test: up to
   two genuinely different mechanisms or interventions that follow from the gap; keep the stronger and say why the
   other is weaker. A method is designed from the mechanism (what it changes and why that should beat the strongest
   existing method at matched cost), not tuned.
3. Run the counterexample test on the result (stage 2's: for a method, an outcome that should select the incumbent or
   a cheaper recipe while WIN fires): build the strongest case in which the rival is true and your WIN rule still fires, one concrete outcome on the same eligible units, and evaluate every WIN clause against it. If one survives, change the contrast again. Then apply WIN, KILL and inconclusive to every
   eligible recipe, not only the last objection's example: a third recipe that serves both settings, a cheaper
   qualified recipe, an interval crossing the margin; say what ships or retires in each case.
4. Search only for what the repair adds (a new component, operation or comparator), through today.

When objections say a rival cause also satisfies WIN, recast a method as a method contest (stage 2's rule: beat the
strongest eligible recipe at matched cost, which recipe each outcome selects, the cause as a secondary read) instead
of defending the cause.

If the objections show the question is already answered (a cited passage settles this intervention on these units,
endpoint and cost) or nothing in the gap can carry a method or decisive test, say so: `dropped: <reason>`. For a drop on a cap or
feasibility, give the required precision or resource, the attainable one and its source (another model, workload or
an unverified record is a projection, say so) and what would revive it; for any drop, the strongest surviving
alternative and what rules it out. That is
a good answer; a reworded candidate that leaves an objection standing is not.

## Output
One `## K<n>` section, same id, in English, with the fields title, root_question, contribution, source_type, source,
first_pass, thesis, hypothesis, rival, estimand, poc, win_kill, secondary, arithmetic (`win_kill` holds only the
contest; causes go in `secondary`), then
```repair
repair:
- {id: "K<n>", answers: ["objection (short) -> the clause that answers it", ...], changed: "what is new: mechanism / method / test", dropped: ""}
```
and a ```searches block for anything new you read.
Site note: your original scout thread was lost when the login node went down (12-18); this is a fresh call; the candidate is yours (Claude seat, K2).
