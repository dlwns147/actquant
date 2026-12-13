# E-0118 p4: caps for fact (2), fixed from fact (1) (feas118p4.md) BEFORE any p4 production row was scored (2026-12-13T22:55:02Z)
Rule (prompt): PK feasible without prompt eviction at the larger cap, needs it at the smaller.
- 16K: 160 MB (PK evicts prompt tokens in 194/200 rows; S-9 / S20 / S30 / ALL16 evict none) and 256 MB (PK evicts none; PK width 4 at the prompt end).
  The adjacent pair around PK's boundary (128 MB also needs eviction, but there every arm evicts).
- 32K: 256 MB (PK 199/200 rows evict, mean 3,373 prompt tokens; S-9 / S20 none; S30 137, ALL16 121 rows) and 384 MB (no arm evicts; PK width 4).
- 8K: no cap of the grid makes PK evict (PK fits at 2-4 bits at 128 MB). Chosen 128 MB (the tightest grid cap: PK at 2/4 bits, S-arms at 4/8)
  and 384 MB (every arm keeps the whole prompt in bf16 KV: the arm differences there are the state codec alone). Recorded deviation from the rule.
Smoke rows (p4smoke/, 5 items per task, known-answer checks) are not used in fact (2).
