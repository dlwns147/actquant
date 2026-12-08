# Dispositions — batch 261207-1654-vyme (PI, 12-07)

| K | source | Codex gate | Claude gate | decision |
|---|---|---|---|---|
| K1 | codex (compression redirects a copy after correct localization) | PARK strong | REJECT incremental | not adopted |
| K2 | claude (which key subspace carries the copy pointer) | PARK strong | PARK moderate | ADOPTED -> C-0144 (T-1), feasibility first: E-0044 |

- K1 split: Claude's reason wins — splices are 9% of random-draw json_kv failures and 0 of the knapsack's, so the
  mechanism cannot explain a baseline's win, and the proposed selector does not depend on it.
- K2: both PARK. Missing facts to measure before a prereg (E-0044): eligible first-divergence events per allocation
  on fresh synthetic copy prompts; share recovered by a full FP16 key restore vs a full q/k-weight restore (ceiling);
  paired precision of the restore contrast; and the byte-matched (b') arm inside the same heads.
