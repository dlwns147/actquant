# Knowledge schema

`knowledge/` is the system's memory that accumulates across iterations. The input to the next iteration is this
directory, not a chat history. Agents never write it directly: the engine validates the machine-readable blocks of
each synthesis and applies them.

## claims.jsonl — ledger of atomic claims
One line = one claim.
```json
{"id":"C-0007","kind":"hypothesis","title":"Task heads interfere via shared gradients","statement":"Loss spike at step ~3k is caused by gradient interference between task A and B heads.",
 "status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0002"}],
 "parents":["C-0003"],"predictions":["grad cosine(A,B) < -0.2 right before spike"],
 "falsified_by":"cosine stays > 0 through the spike","source":"both","created_iter":5,"updated_iter":7,"notes":""}
```
- `title`: at most ~8 words, used as the label in graphs, boards and tables (the statement is the full claim).
- `kind`: observation | problem | hypothesis | solution | fact | question
- `status`: open | observed | hypothesized | supported | refuted | parked | killed
- `evidence[].type`: experiment (ref = E-id) | citation (ref = id in refs.jsonl) | log (ref = path) | reasoning
- **Rule (enforced by the engine):** to become `supported`/`refuted`, at least one evidence item must be
  - `experiment` with `pass: true` in `experiments/<E>/audit.json`, or
  - `citation` with `verified: true` in `literature/refs.jsonl`.
  **Agreement between the two models is not evidence.**

## graveyard.jsonl — killed / parked ideas
```json
{"id":"G-0003","claim_ids":["C-0011"],"summary":"contrastive aux loss for minority slice","reason":"equivalent to reweighting (Smith 2023, arXiv:2301.00001); trivial baseline matches",
 "revive_if":"reweighting fails on slice X while aux loss does not","iter":9}
```
New proposals must be checked against the graveyard; re-proposing an item requires stating which `revive_if` condition is now met.

## literature/refs.jsonl — verified literature
```json
{"id":"arXiv:2409.04109","title":"Can LLMs Generate Novel Research Ideas?","verified":true,"found_title":"...","checked_at":"2026-12-02T10:00:00","added_iter":3}
```
- `id` must be `arXiv:<id>` or `doi:<doi>`. `python -m rloop verify` (and every synthesis) checks existence and title match via doi.org / arXiv.

## literature/matrix.csv — research matrix
Not per-paper summaries: a comparison table of assumptions / mechanism / evidence / failure conditions.
