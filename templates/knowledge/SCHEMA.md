# Knowledge schema

`knowledge/` is the project's memory: what the PI writes at every closed decision (PROCESS.md step 8). The next
session works from these files, not from a chat history.

## claims.jsonl — ledger of atomic claims
One line = one claim.
```json
{"id":"C-0007","kind":"hypothesis","title":"Task heads interfere via shared gradients","statement":"Loss spike at step ~3k is caused by gradient interference between task A and B heads.",
 "status":"hypothesized","evidence":[{"type":"experiment","ref":"E-0002"}],
 "parents":["C-0003"],"predictions":["grad cosine(A,B) < -0.2 right before spike"],
 "falsified_by":"cosine stays > 0 through the spike","source":"scouts/261205-1803 (codex, rank 2)","estimand":"grad cosine at the spike","created":"2026-12-05","updated":"2026-12-07","planned":["E-0012"],
 "thesis":"T-1","root_question":"does gradient interference cause multi-task loss spikes?","value_class":"strong","gate":"scouts/261205-1803 K3 PASS","notes":""}
```
- `thesis`, `root_question`, `value_class`, `gate`: set at adoption from the value gate (PROCESS.md step 1). A
  variant of an existing question is an arm of that claim, not a new claim.
- `planned`: experiments designed to test it (not evidence). New ids: the next free number (`C-`, `G-`).
- `title`: at most ~8 words, used as the label in graphs, boards and tables (the statement is the full claim).
- `kind`: observation | problem | hypothesis | solution | fact | question
- `status`: open | observed | hypothesized | supported | refuted | parked | killed
- `evidence[].type`: experiment (ref = E-id) | citation (ref = id in refs.jsonl) | derivation (ref = id in derivations.jsonl) | log (ref = path) | reasoning
- **Rule (the PI's close checklist):** to become `supported`/`refuted`, at least one evidence item must be
  - `experiment` whose last `experiments/<E>/audit_N.md` says `pass: true` (legacy experiments: `audit.json`), and the
    evidence supports this claim in this direction, or
  - `citation` with `verified: true` in `literature/refs.jsonl`.
  - `derivation` whose last proof review in `process/derivations/<id>/` says `verdict: valid`; the claim is then
    supported under that derivation's assumptions, in the scope where none is marked violated.
  **Agreement between the two models is not evidence.**

## graveyard.jsonl — killed / parked ideas
```json
{"id":"G-0003","claim_ids":["C-0011"],"summary":"contrastive aux loss for minority slice","reason":"equivalent to reweighting (Smith 2023, arXiv:2301.00001); trivial baseline matches",
 "revive_if":"reweighting fails on slice X while aux loss does not","date":"2026-12-07","exp":"E-0012"}
```
New proposals must be checked against the graveyard; re-proposing an item requires stating which `revive_if` condition is now met.

## literature/refs.jsonl — verified literature
```json
{"id":"arXiv:2409.04109","title":"Can LLMs Generate Novel Research Ideas?","verified":true,"found_title":"...","url":"https://arxiv.org/abs/2409.04109","checked_at":"2026-12-02","batch":"scouts/261205-1803","scout":"claude"}
```
- `id` must be `arXiv:<id>` or `doi:<doi>`; `verified: true` only when a scout or the auditor saw that exact title at the id (with `checked_at`).

## literature/searches.jsonl — every literature search
```json
{"query":"adaptive thinking budget math reasoning","where":"arXiv","purpose":"novelty of C-0012","found":[{"id":"arXiv:2501.00001","title":"...","relevance":"partial","note":"budgets per problem, not per step"}],"conclusion":"no prior work allocates per step","date":"2026-12-05","batch":"scouts/261205-1803","by":"codex"}
```
Appended by `scripts/literature.py add` from the scouts' and readers' `searches` blocks, including searches that found nothing and papers
that were read and dismissed. It is the record behind every novelty argument, and stages read it so they do not repeat
a search.

## literature/map.jsonl — the map of recent papers (scouts read slices of it)
```json
{"id":"arXiv:2601.00001","title":"...","date":"2026-01","result":"main result with numbers","assumption":"...","endpoint":"what it measures, on which units","open":"what it leaves open","contradicts":"arXiv:2512.00002","added":"2026-12-06","batch":"scouts/261206-1000-abcd","by":"codex"}
```
Upserted by id by `scripts/literature.py add` from the `papers` rows of scout and literature-reader answers;
`literature.py slice --areas ...` writes the rows of a batch's areas into a scout packet. No `relation_to_us`
field: our interpretation stays out of what scouts read.
