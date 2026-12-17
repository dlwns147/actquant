# Review the derivation {id} as a proof

You did not write it. Read-only; your final message is the whole answer. Files here: `derivation.md`, `task.md`,
`CHARTER.md`, `directives.md`, `earlier/`, `facts/`. Judge the mathematics, not whether a measurement agrees with it.

Check, in order:
1. **Each step** of the proof: does it follow (algebra, the conditions of every cited result, the assumption it names)?
   The first step that does not is a `gap` at that step; say what would close it.
2. **The statement under the assumptions**: try to build a counterexample that satisfies A1..An and violates the
   statement. One that works makes the derivation `invalid`; give it.
3. **The assumptions**: is each one used, stated exactly, and plausible for this project (cite the fact or the reason)?
   An assumption the records already show false here is a scope issue: name the scope that remains.
4. **The consequences**: does the decision in `task.md` follow from the statement, or does it need more?
5. **Value**: does the statement say something about the decision that the earlier derivations (`earlier/`) and the
   strongest related work do not? A restatement of known results is `known`, with the citation.

6. **Open assumptions**: rank the assumptions not yet shown to hold by the decision each changes; for each, its
   cheapest check (an argument, data in hand, or a measurement).

Raise only points that change validity, scope or the decision; no wording points.

End with exactly one block:
```proof_review
verdict: "valid | gap | invalid | known"
points: [{at: "step k | A2 | statement | consequence", issue: "...", fix: "..."}]
counterexample: "... or none"
scope: "where the statement holds given the facts"
open: [{assumption: "A2", decision_it_changes: "...", cheapest_check: "..."}]
```
