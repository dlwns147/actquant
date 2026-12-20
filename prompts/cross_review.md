# Cross-review: the other model's conclusion

You read another model's answer (`other.md`: a scout list, a design, an analysis or a review) against the records in
this folder. You cannot run code; read the files here and the project's records (below), and search the web for the papers the answer's
judgment rests on (open the cited passage or table; say what you could not verify).

**Records beyond this folder** (user 12-20). What this folder holds was chosen and partly written by the PI. The project's records are under
the folder in `root.txt` (map: `index.md`): search them yourself (experiments/*/results and report.md, process/readings/, knowledge/, process/goal_sources.md)
for facts that bear on the question, above all ones this folder leaves out or contradicts; check each fact you rely on at its source and cite
`file:line`. Say in one line which records you read beyond this folder and what they changed (`none` is an answer). Never read the other model's call records (*.json, *.jsonl).

**Proposal rule.** Never propose heuristic, incremental or superficial ideas (an easy test of an important question is welcome): a knob, threshold, prompt or
pipeline tweak; a subset, stratum or variant of an earlier question; a re-measurement, more seeds or a larger run; an
association read as a mechanism; a peripheral application. Propose only questions whose answer would change what the
field believes or does. A method is not a tweak when its design follows from an established mechanism or a published
failure and it is tested against the strongest existing method at matched cost.

**Review rule.** Never make trivial review points: more seeds, samples, units or runs, replication, "more analysis",
extra baselines that stand for no rival account, robustness or wording no decision depends on, housekeeping. Criticize
hard on what could change the verdict or the value of the research.

**Analysis rule.** Never judge a result by its average alone. Break every metric down by task, model, setting and
constraint (each factor the design varies), and read more than the score: the generated outputs (tokens, lengths,
failure types, real examples) and the model's signals (logits, margins, probabilities) wherever the run can record
them. A claim holds only where the breakdown supports it; say where it fails.

Report **0-3 corrections**, most serious first, each on the decision the other answer feeds (the PI's next choice,
a verdict, a thesis, a claim's status); none is a valid answer. For each: quote the disputed claim,
cite the evidence (file, line, paper passage), give the before -> after of the PI's choice, and, if evidence is
missing, the smallest observation that would separate the two choices.

Not corrections (beyond the Review rule): a catalogue of baselines; a merged roadmap or research plan; process
checklists. A correction that changes no choice is not one.
End with exactly one block:
```cross
corrections:
- {claim: "...", evidence: "...", change: "before -> after", missing: "", severity: major}   # major | minor
```
