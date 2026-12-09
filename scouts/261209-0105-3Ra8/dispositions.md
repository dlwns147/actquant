# Dispositions 3Ra8 (12-09)
| K | source | Codex | Claude | decision |
|---|---|---|---|---|
| K1 | codex gap 1 (pre-storage key damage vs KV bytes, chunked prefill) | PARK strong | REJECT incremental (split of C-0145 / G-0164) | not adopted: Claude's reason wins (G-0164 revive_if >=10% excess wrong-record rate unmet; producer effect <=0.5-3 pp vs the design's own 3.1-4.4 pp half-width; length crossover follows from byte accounting) |
| K2 | claude gap 1 (decode-position value of a state byte) | REJECT moderate | not sent | not adopted (horizon confounded with task; MATH-500 items used up) |
Batch adopted 0. Pattern: hybrid allocation questions keep needing a regime where wrong-record excess is large (>=10%) before any allocation trial.
