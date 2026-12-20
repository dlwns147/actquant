# E-0183 (lab investigation)
- Question: Where does B2 lose prompt-format retention, is its MATH gain from layer sensitivity, and does a DP plan from the template+W4 label-gradient cost (C5) beat DB7 and HX1017 under quad?
- Goal line: G-80: our per-head state width cost model beats published state methods at equal measured memory
- Budget: 12 GPU-h
- Opened: 2026-12-21 06:05

## Notebook
- 2026-12-21 06:05 review v1 started on plan.md (Codex astra low)
- 2026-12-21 06:06 review v1 answered: 1 taken: each block-restore hybrid uses a frozen compensation set; add one compensation-only control (B2 with the same compensating exchanges but no restore); a rescue names a candidate block only, not heads. 2 taken: engine ledger for B2, B2c, DB7, HX1017, C5-DP and every hybrid; all compared plans at one identical deployed total; if B2 must be re-optimized it is rerun as its own parent. 3 taken: C5-DP paired vs BOTH DB7 and HX1017; no Zebra loss = paired Zebra CI lower bound > -3 pp and retention (all items) not below HX1017 by CI; else unresolved. 4 taken: retention reported among all items and among finished; safeguard: cap rate not above parent's by CI. 5 taken: 200 MATH + 546/150 Zebra are development data; a locked published-method comparison later uses independent fresh items.
