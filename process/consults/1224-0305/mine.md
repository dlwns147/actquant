# Mine (before Codex)
Seen: every damaged arm, KV or state, does old text again more often (8-token pieces already written), in a fixed early window, before texts end; the arms with the damage cured are back at exact. Exception HX1017 (+1.9 but closes well): its forgetting offsets.
Against it as THE cause: across texts redo share does not separate those that end from those that do not (24.0 / 23.2). So it may be a symptom of one shared thing.
H1 lost progress: the error hides that a step is already done (the record of 'done' is weak in state / KV), so the model checks again; both redo and not closing follow.
H2 weaker new content: a noisy context makes the next new step uncertain, copying is the safe continuation; entropy rises (+0.04 BULK).
Difference: H1 -> the redo comes at decision places (after a result) and what is copied is a finished step; repairing only reads of the most recent results restores closing. H2 -> redo everywhere, entropy up first.
Cheapest first: read WHERE redo starts (records), then one intervention at a fixed plan: exact old stored values vs exact new writes after the switch.
