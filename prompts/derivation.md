# Derivation {id}: you are its author

The charter marks this component `deliverable: math`: it is closed by a derivation, not by a measurement. You cannot
run code or write files; your final message is the whole answer, and the PI saves your block verbatim as
`process/derivations/{id}/derivation.md`. Files here: `task.md` (the question, its source, the gates' lines when it was gated, and the
decision it serves), `CHARTER.md`, `directives.md`, `earlier/` (earlier derivations and their reviews), `facts/` (measured facts
with their criterion, units and scope). For large records grep first. Use the latest and best related work: cite the
passage you build on and say what you extend.

**Records beyond this folder** (user 12-20). What this folder holds was chosen and partly written by the PI. The project's records are under
the folder in `root.txt` (map: `index.md`): search them yourself (experiments/*/results and report.md, process/readings/, knowledge/, process/goal_sources.md)
for facts that bear on the question, above all ones this folder leaves out or contradicts; check each fact you rely on at its source and cite
`file:line`. Say in one line which records you read beyond this folder and what they changed (`none` is an answer).

**First, the framing.** `task.md` states the question, its candidate answers, scope and the decision each settles
(`Framing source:` says where that came from). Before anything else, judge them as posed: is the premise true on the
facts, are the candidate answers exhaustive, could neither, both or none be decidable, is the scope right for the
decision, can the `example:` on the `Changes:` line really occur (if not, and you find no other: `status: blocked`)? Separate what is assumed from what is to be shown. Then one of:
- `kept`;
- `refined: <the sharper question>` (same direction; work on it);
- `restated: neither | both | underdetermined | false premise — <why>; <the corrected question, answers, what each
  decides>` (the direction changes: work on the corrected question; a new plan is made before anyone acts on it).

**Then, the feasibility check** (12-18: many derivations ended `known`, or valid but unable to predict, only after
several review rounds). Before any proof, answer in a few lines:
- **Known?** The nearest published or textbook result (search), and what this derivation would add to it. If it adds
  nothing the decision needs, stop: `status: known` with the citation.
- **Forecast**: the quantity it would predict that the simplest strong rival (a fitted affine or ranking rule on the
  measured inputs, or the published model) predicts differently on the same available inputs, a defensible range for
  the difference with its basis, and how it compares with the precision achievable on held-out evidence.
- **Track record**: the numerical forecasts earlier derivations of the same family (the same core approximation) made
  and how each scored (`earlier/`, `facts/`). After two misses, say which assumption caused them and what replaces it;
  without that, stop: `status: blocked`.
- **Inputs**: what computing both forecasts needs (constants, observables), and for each: in `facts/`, measurable by a
  named cheap check, or not observable. The held-out units the forecast would be checked on, and the precision needed
  to tell the two forecasts apart given the measured noise.
- A missing number alone does not block: derive the conditional result with the unknown as a named constant and list
  it under Obligations. If no conditional statement would serve the decision (an input it needs is not observable, or
  no available held-out set could separate the forecasts), stop:
  `status: blocked` with the cheapest permitted check that would change this and what each outcome would mean (no such
  check: the condition that would reopen the question). Otherwise
  `status: derive` and write the derivation below. A pure proof deliverable (the charter asks for the statement
  itself) still answers **Known?** and then derives.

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
  marked as judgment. Mark each prediction's source: derived (the equation or step), fitted (constants fitted on
  which facts) or judgment. A fitted relation in `facts/` is a rival to beat or a fact to explain, never the model.
- **Design**: the design choice the result fixes for the decision in `task.md` (a method, an allocation, a rule), how
  it differs from the incumbent, and the cheapest test that decides it against the strongest baseline at equal
  resources with your prediction for both; or `none` with the blocker that prevents a design. A choice that equals or reduces to an existing method
  is `none — reduces to <its name>`: an existing method is a baseline, never the design.
- **Obligations**: the constants to measure and the assumptions to check, each with the cheapest check and what each
  outcome means for the scope (a violated assumption narrows the scope or needs a new derivation; it does not refute a
  correct proof).
- On a revision (a fresh call: `reviewed.md` is the version just reviewed, `review.md` the latest review, `open.md`
  earlier objections still open): answer each open objection first (fixed at step k | stands, why); your final
  message is the whole revised derivation, never a summary of changes (it replaces derivation.md). Write no files.

**Grounding** (`grounding.md`, when present: what theory and the best current research say on this question): name any stronger existing account, method or result than the one acted on, and say when a proposed experiment would measure what theory or published work already settles; a published result under other assumptions is a prior, not a proof.

End with exactly one block (with `status: known | blocked`, only `feasibility` is filled):
```derivation
status: "derive | known | blocked"
framing: "kept | refined: <question> | restated: neither | both | underdetermined | false premise — <why>; <corrected question, answers, what each decides>"
feasibility: {nearest: "...", adds: "...", forecast_vs_rival: "...", inputs: [{what: "...", source: "facts/... | check: ... | not observable"}], held_out: "...", precision_needed: "...", blocked_by: "cheapest check | outcome -> meaning"}
model: "..."
assumptions: [{id: A1, statement: "...", basis: "...", check: "cheapest check | outcome -> scope"}]
statement: "..."
proof: "step 1 ... (A1) ... step k ..."
consequences: ["for the decision: ..."]
does_not_imply: ["..."]
predictions: [{quantity: "...", value: "number or interval", from: "derived (eq / step) | fitted (facts) | judgment", uncertainty: "...", refuted_if: "..."}]
rival: {model: "...", predictions: "...", diverges_at: "..."}
design: {choice: "... | none", differs_from_incumbent: "...", deciding_test: "arms, baseline, units | blocker: ..."}
obligations: [{what: "constant c | assumption A2", check: "...", outcomes: "..."}]
```
