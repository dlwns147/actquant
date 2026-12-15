# Dispositions — batch 261215-0852-jointwin
| K | source | Codex gate | Claude gate | rule | result |
|---|---|---|---|---|---|
| K1 | codex #1 (trade KV refinement bytes for recurrent writes) | PARK strong | REJECT incremental (E-0111 per-item oracle ~0; exchangeable bytes <= ~2.8 MB = ~420 K3 tokens) | value split -> both re-gate with the other's deciding citation | regate_1 running |
| K2 | claude #1 (length-integrated eviction pricing of DP plans) | REJECT strong (WIN admits an ineligible slower method; pooled caps) | REJECT moderate (knob: a lookup on the existing archive; near-free settling fact) | valuable, objections about the test -> First test | E-0132 p1 (CPU lookup first) |
- K1 re-gate 1: Codex PARK strong, Claude PARK moderate, same missing fact (reusable KV units released by write-merge at 96 MB shortfalls) -> ADOPTED as C-0166 (hypothesized) + PARK check E-0133 p1 (2 GPU-h).
- K2 First test E-0132 p1: CPU lookup picks differ from scored cells by >= 6% bytes at 96/128 MB (nominal go), but the pick depends on an unmeasured loss per evicted token c (swept 1e-9..1e-5); step 2 waits for the p2u per-cap validated score; c must be measured.
- K1/C-0166 PARK check E-0133 p1 (ledger, 0 GPU-h; engine has no shared page pool): merge frees <= 1.62 MB (1.9 granules) once per request, median 0 units per shortfall event -> stop exchange (gates' decision verbatim); only K3-LS20 vs K3-S20 remains, no accuracy claim. C-0166 killed.
