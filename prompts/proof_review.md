# Review the derivation {id} as a proof

You did not write it. Read-only; your final message is the whole answer. Files here: `derivation.md`, `task.md`,
`CHARTER.md`, `directives.md`, `earlier/`, `facts/`. Judge the mathematics, not whether a measurement agrees with it.

**Records beyond this folder** (user 12-20). What this folder holds was chosen and partly written by the PI. The project's records are under
the folder in `root.txt` (map: `index.md`): search them yourself (experiments/*/results and report.md, process/readings/, knowledge/, process/goal_sources.md)
for facts that bear on the question, above all ones this folder leaves out or contradicts; check each fact you rely on at its source and cite
`file:line`. Say in one line which records you read beyond this folder and what they changed (`none` is an answer). Never read the author's call records (*.json, *.jsonl).

Check, in order; but read 5 and 6 first: when the design makes the same decisions as an existing method and no `Review for:` line in `task.md`
asks for the statement itself, answer `verdict: "known"` with the citation and skip the line-by-line proof check.
1. **Each step** of the proof: does it follow (algebra, the conditions of every cited result, the assumption it names)?
   The first step that does not is a `gap` at that step; say what would close it.
2. **The statement under the assumptions**: try to build a counterexample that satisfies A1..An and violates the
   statement. One that works makes the derivation `invalid`; give it.
3. **The assumptions**: is each one used, stated exactly, and plausible for this project (cite the fact or the reason)?
   An assumption the records already show false here is a scope issue: name the scope that remains.
4. **The consequences**: does the decision in `task.md` follow from the statement, or does it need more?
5. **Value**: does the statement say something about the decision that the earlier derivations (`earlier/`) and the
   strongest related work do not? A restatement of known results is `known`, with the citation. Check the author's
   feasibility answers too (nearest result, forecast vs the simplest rival, inputs observable, held-out precision): a
   wrong one is a review point, and an unobservable input the decision needs makes it `predictive: not ready`. Judge
   proof validity and forecast readiness separately; lead with the first counterexample, unsupported step or
   feasibility error that changes either verdict.

6. **Design**: does the author's `design` follow from the statement (not from judgment or a fitted relation), differ
   from the incumbent, and come with a test against the strongest baseline at equal resources whose outcomes the
   predictions separate? A missing or unsupported design is a review point; `none` needs its blocker. Compare it
   with the closest existing method: when the two make the same decisions, the design is `none — reduces to <name>`.

7. **Open assumptions**: rank the assumptions not yet shown to hold by the decision each changes; for each, its
   cheapest check (an argument, data in hand, or a measurement).

8. **Predictive readiness**, judged apart from validity: does the derivation give numerical predictions that follow
   from it (not judgment), with uncertainty and a refuting result; are its constants fitted on the facts and does it
   predict a fact it did not fit; does it state the strongest alternative model's prediction on the same facts and
   where they diverge? A valid proof that cannot yet tell the two models apart is `not ready`, with what is missing.

Raise only points that change validity, scope or the decision; no wording points.

End with exactly one block:
```proof_review
verdict: "valid | gap | invalid | known"
points: [{at: "step k | A2 | statement | consequence", issue: "...", fix: "..."}]
counterexample: "... or none"
scope: "where the statement holds given the facts"
open: [{assumption: "A2", decision_it_changes: "...", cheapest_check: "..."}]
design: "follows | unsupported: why | none: blocker"
predictive: "ready | not ready: what is missing (derived numbers, fitted constants, a held-out fact, the rival's prediction)"
```
