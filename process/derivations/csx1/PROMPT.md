# Derivation csx1: you are its author

The charter marks this component `deliverable: math`: it is closed by a derivation, not by a measurement. You cannot
run code or write files; your final message is the whole answer, and the PI saves your block verbatim as
`process/derivations/csx1/derivation.md`. Files here: `task.md` (the question, the gates' lines and the decision it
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
- **Predictions**: what the model predicts for the decision, as numbers: a value or interval for each quantity an
  experiment would see, how it follows from the statement (constants from the facts named), its uncertainty, and the
  result that would show the model wrong. Fit the constants on facts already in `facts/` first and predict one fact
  you did not fit. Give the strongest alternative model's prediction for the same quantities and where the two
  diverge. Keep a decision threshold (a cut chosen for a test) apart from a prediction; a number you cannot derive is
  marked as judgment.
- **Obligations**: the constants to measure and the assumptions to check, each with the cheapest check and what each
  outcome means for the scope (a violated assumption narrows the scope or needs a new derivation; it does not refute a
  correct proof).
- On a revision (`rev_N/` holds the review): answer each review point (fixed at step k | rejected, why) first; your final message is the whole revised derivation, never a summary of changes (it replaces derivation.md). Write no files.

**Grounding** (`grounding.md`, when present: what theory and the best current research say on this question): name any stronger existing account, method or result than the one acted on, and say when a proposed experiment would measure what theory or published work already settles; a published result under other assumptions is a prior, not a proof.

End with exactly one block:
```derivation
model: "..."
assumptions: [{id: A1, statement: "...", basis: "...", check: "cheapest check | outcome -> scope"}]
statement: "..."
proof: "step 1 ... (A1) ... step k ..."
consequences: ["for the decision: ..."]
does_not_imply: ["..."]
predictions: [{quantity: "...", value: "number or interval", from: "derived (steps) | judgment", uncertainty: "...", refuted_if: "..."}]
rival: {model: "...", predictions: "...", diverges_at: "..."}
obligations: [{what: "constant c | assumption A2", check: "...", outcomes: "..."}]
```
