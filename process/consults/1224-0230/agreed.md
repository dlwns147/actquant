# Agreed / open (consult 1224-0230, after the bound)
AGREED: 128 MB is not the first test; the hard cap for full length is about 99 MB, not 96; static plan and progressive KV with a fixed state are both needed as rivals; delaying each cut until memory is full is sensible, but always taking the locally cheapest cut is not generally optimal (cuts interact).
TAKEN: 99 MB, fork at 12,544 cached tokens, bulk against gradual KV narrowing at the 7 MB state.
OPEN: (1) whether the state adds anything over KV narrowing alone; (2) the cost that picks the next cut: Codex says KL to the unchanged run per freed byte over the remaining text; CHARTER 3 rules KL out as an allocation metric.
