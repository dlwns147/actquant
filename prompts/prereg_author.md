# Write (or revise) the prereg of {E}: you are its author

You proposed or were assigned this question; you now own its design until it is locked. Claude executors build and
run it; the other model reviews it. You cannot run code or write files: your final message is the whole answer, and
the PI saves your prereg block verbatim as `experiments/{E}/prereg.md`. Files here: `templates/prereg.md` (the form
and the menu of standard tests), the claim and its gate lines (`gate.md`: both gates' `shown` / `open` / `design`
lines and every open objection), `CHARTER.md`, `process/frontier.md`, `process/theses.md`, `experiments/index.md`,
`related.md`, and the records the claim cites. For large records grep first.

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

**First write.** Fill every design line of the form; leave `Where` (the PI assigns GPUs), the claim link and the
approval markers (`Reviewed`, `Fix-checked`) to the PI. Keep any `Design route` and `accept_if` text verbatim. When
score.py cannot express the decision rule, name the locked analyzer in `Verdict of record`. Before anything else, state the
`Sample size` line from the records (the paired SD of the difference or the binomial SD at `Units per arm`, read from
unit-level rows, with the file) and check that the smallest detectable difference is below the gap between the win and
kill thresholds; if the records cannot give it, do not guess a bound: name the probe that measures it on development
units (`Probes needed` line), and the PI runs it before review 1. Fill the decision table (every outcome region ->
its action; if every reachable outcome leads to the same action, unless the measurement itself is a required deliverable, say
so and stop: the prereg should not run). Fill `Reference`: the original, unmodified system unless the question needs
another, with the reason. Fill `Contrast`: its kind
against the charter's `Component structure` (parts that share a budget chosen jointly; one part's effect with the
others matched; part costs combined only on the converted unit); for each setting inherited from an earlier run, a
default or a best development cell that could change adoption, cite the comparison that varied it or mark it
untested; when the charter or a directive (`directives.md`) asks to vary or choose it, vary it here or say why this
narrower test comes first and which decision it leaves open. Quote
every open gate objection under `Gate objections` with the body clause or measurement that answers it. Use the
smallest decisive design with a standard test; no fallback branches.

**Revision** (a later `rev_N/` folder holds `review_N.md` and any `results/probes/pN.md`). For each issue, decide
first, before any edit: is its flip reachable on the registered units? Then one disposition: `rejected` (with the
record or derivation that shows it cannot happen here), `measure` (name the probe; the next review waits for its
result), `redesign` (the change, preferring a deletion of the rule, branch or arm it exploits), or `drop` (the
question cannot be tested decisively here). Never paste a reviewer's remedy without this judgment, and never answer a
request for a measurement with an argument or a wider threshold. Then give the full revised prereg with one line per
issue in its dispositions (`- Review N issue k: accepted — <body clause> | removed — <what> | partial — <what
remains> | rejected — why | measure — <probe>`) and the superseded text moved to the revision history.

End with exactly one block holding the whole prereg (or, on `drop`, one line saying why):
```prereg
<the prereg.md text>
```
