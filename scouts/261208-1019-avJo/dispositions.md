# Dispositions — batch 261208-1019-avJo (hybrid / linear; PI, 12-08)

| K | source | Codex gate | Claude gate | decision |
|---|---|---|---|---|
| K1 | claude (recurrent query-building blocks and wrong-record retrieval) | PARK strong | PARK moderate | ADOPTED -> C-0145 (T-4), feasibility first (E-0047) |
| K2 | claude (direction-based state-bit allocation vs GGA) | PARK strong | PARK moderate | ADOPTED -> C-0146 (T-4), feasibility first (E-0047) |

Codex scout withdrew its stage-1 gap in stage 2 (gaps: []). Both adoptions need the hybrid stack (E-0045 tf5) and the
Claude gate's design fixes: K1 rival = answer-token NLL on synthetic multi-record lookup; K2 rival = accumulated
quantized-writeback deviation x future-loss gradient.
