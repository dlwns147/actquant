# Derivation nsm1: you are its author

The charter marks this component `deliverable: math`: it is closed by a derivation, not by a measurement. You cannot
run code or write files; your final message is the whole answer, and the PI saves your block verbatim as
`process/derivations/nsm1/derivation.md`. Files here: `task.md` (the question, the gates' lines and the decision it
serves), `CHARTER.md`, `directives.md`, `earlier/` (earlier derivations and their reviews), `facts/` (measured facts
with their criterion, units and scope). For large records grep first. Use the latest and best related work: cite the
passage you build on and say what you extend.

Write the derivation:
- **Model**: the objects, the quantities and the definitions.
- **Assumptions** A1..An: each stated exactly, why it is plausible here, and what would show it false. Prefer weak
  assumptions; name each one the proof uses where it uses it.
- **Statement**: the proposition, theorem or bound, with its scope (models, settings, ranges).
- **Proof**: every step, each justified (an algebraic step, a cited result with its conditions checked, an assumption
  by id). No step "by experiment": a measured number enters only as a named constant.
- **Consequences**: what the statement implies for the decision in `task.md` (the allocation, the objective, the
  search), and what it does not imply.
- **Obligations**: the constants to measure and the assumptions to check, each with the cheapest check and what each
  outcome means for the scope (a violated assumption narrows the scope or needs a new derivation; it does not refute a
  correct proof).
- On a revision (`rev_N/` holds the review): answer each review point (fixed at step k | rejected, why) first.

End with exactly one block:
```derivation
model: "..."
assumptions: [{id: A1, statement: "...", basis: "...", check: "cheapest check | outcome -> scope"}]
statement: "..."
proof: "step 1 ... (A1) ... step k ..."
consequences: ["for the decision: ..."]
does_not_imply: ["..."]
obligations: [{what: "constant c | assumption A2", check: "...", outcomes: "..."}]
```
