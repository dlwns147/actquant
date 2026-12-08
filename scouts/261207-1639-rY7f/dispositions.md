# Dispositions — batch 261207-1639-rY7f (PI, 12-07)

| K | source | Codex gate | Claude gate | decision |
|---|---|---|---|---|
| K1 | codex (Q/K precision x document-specific ThinK mask) | PARK moderate | REJECT incremental (split) | not adopted |
| K2 | claude (gold-referenced position-argmax margin metric) | REJECT strong | REJECT incremental | not adopted |

0 adopted (dry batch 1 of 3).
- K1: Claude's reason wins — E-0037 bounds same- vs foreign-document mask error within ~2%, so the interaction cannot
  clear the PoC's 4.9 pp half-width, and mask-scoring precision is not an option the search can allocate.
- K2 split on class (strong vs incremental), both REJECT: Claude's reason wins — wrong-record selection is a minority
  of json_kv failures (9.0% splices, 5.8% wrong record vs 70.3% near-miss copies), and json_kv carries little of the
  target-budget gap. Codex's own reason (sign can oppose the copy effect; head margin not isolated from output
  accuracy) points the same way. Kept for the next batch: the question class "answer-referenced decision metric" is
  valued strong by Codex; a candidate targeting the failure types that DO carry the gap (near-miss copies, class
  decisions, abstentions) would be different.
