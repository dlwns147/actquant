# E-0183 (lab investigation)
- Question: Where does B2 lose prompt-format retention, is its MATH gain from layer sensitivity, and does a DP plan from the template+W4 label-gradient cost (C5) beat DB7 and HX1017 under quad?
- Goal line: G-80: our per-head state width cost model beats published state methods at equal measured memory
- Budget: 12 GPU-h
- Opened: 2026-12-21 06:05

## Notebook
- 2026-12-21 06:05 review v1 started on plan.md (Codex astra low)
- 2026-12-21 06:06 review v1 answered: 1 taken: each block-restore hybrid uses a frozen compensation set; add one compensation-only control (B2 with the same compensating exchanges but no restore); a rescue names a candidate block only, not heads. 2 taken: engine ledger for B2, B2c, DB7, HX1017, C5-DP and every hybrid; all compared plans at one identical deployed total; if B2 must be re-optimized it is rerun as its own parent. 3 taken: C5-DP paired vs BOTH DB7 and HX1017; no Zebra loss = paired Zebra CI lower bound > -3 pp and retention (all items) not below HX1017 by CI; else unresolved. 4 taken: retention reported among all items and among finished; safeguard: cap rate not above parent's by CI. 5 taken: 200 MATH + 546/150 Zebra are development data; a locked published-method comparison later uses independent fresh items.
- 2026-12-21 06:15 FROZEN before any generation: experiments/E-0183/results/frozen183.md sha256 f7d9eb6f5ef91de8c408dccaa8c5f017203f13616a1e3afc4bec955ad20b001f (plans183.json sha 2752c98c...; queue.txt sha e727ed60...). Step A: B2 vs HX1017 358 heads differ, B2 vs d7q(DB7) 316, HX vs d7q 229; B1 != B2c (25 heads), B1c == B2c exactly -> B2cT scored. Ledger (engine bytes_per_seq + 96): HX1017 6,997,856; old B1/B2/B2c/DB7 6,998,368 (512 B above) -> B2T, B2cT, DB7T, C5q, C5n re-optimized by exact-budget DP at T=6,997,856; 4 hybrids + CTRL also 6,997,856 (all engine-verified). Predictions in frozen183.md (P1: block 0-5).
- 2026-12-21 06:35 generation started 2 GPUs (0,2) queue 23 lines; HX1017 MATH200 on my plan file = E-0180 quad rerun token-identical 200/200 (acc 80.5, cap 15.5). waiting; analysis script code/analysis183.py ready
- 2026-12-21 07:05 coordinator: added gs15 GPUs 4,7 as workers on the same claims queue (all gs15 RTX PRO 6000, same engine copy; no Slurm needed: 23 lines, 4 GPUs). Token identity is only checked per-machine; nothing moved to Slurm.
- 2026-12-21 07:08 ideas i1 started, blind, input only: decision=Codex astra, design=Claude Opus, outside=Claude Fable -> experiments/E-0183/ideas/i1/<angle>/answer.md; note what you take, set aside and why
- 2026-12-21 07:11 Course change (user 07:1x root cause only; consult 1221-0720-rootcause): unstarted lines (hybrids, C5-DP, DB7, B2c) not launched; running lines finish; block localisation moves to E-0184 same-history swaps.
