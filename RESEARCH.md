# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-15 01:4x KST (previous: archive/RESEARCH.pre1215_0140.md)

## Now
- Method in use: none adopted for D1. Strongest measured cells (dev probes, unreviewed): head-mixed state S20/S30 (+9..+15 pt vs PK at 96-160 MB); uniform KIVI K3 g128 + fp32 state (+18.3 @96, +9.2 @128, +1.7 @160 vs PK).
- Search line (D-103/104/106): ONE search, no lambda, no per-cap search; PoC = 2-D MCKP DP over (KV B/tok, state B) -> one front, caps/lengths = lookups. NSGA deferred (helper stopped).
- Running:
  - E-0128 p3b DP PoC: v1 unit costs (513 plans, fast128 token-level, GPU 1) -> front -> additivity -> picks 96-192 MB @16K -> accuracy vs E-0121 best cells (~09:30).
  - E-0128 p2s strided JSD (stride 8/32/128, Slurm RTXPro6000): fidelity vs existing accuracy/JSD (D-108: no decode).
  - E-0128 p3d propagation DP (D-107): waits v1 costs; next adds the accumulated-error DP state.
  - E-0130 p1 First test (batch 0400 K1): compress the RUNNING state under shared-pool pressure? 6 arms {K3,PK}x{fp32,fp16,S20} @96 MB + engine roofline + goodput model (gs15 GPU 0/5, <=6 GPU-h, ~07:30).
  - E-0126 p4 speed lane (GPU 7): missing p3 stages, then push toward 6,000 tok/s.
  - E-0122 cells (GPU 2,4, drive122j; ~07:00): long-JSD table for the remaining PK/state cells.
  - batch 0145 follow-up: Sonnet confirm of Claude's accept_if for K1 (propagation-cost DP) / K3 (SR16) vs Codex objections (confirm.sh).
- Just finished: E-0124 p2 — lambda=4 knapsack picks lose to the best static cell at every cap (96 -2.8, 128 -2.5, 160 -7.5) -> closed as data. E-0131 (K2) retired: state writes are deterministic in every schedule. E-0129 p1 motivation (KV overtakes state with length; state sensitivity heavy-tailed; best cell moves with cap/length; separable scores nearly lossless). Findings digest: process/findings.md.
- gs15 GPU 7 = speed lane (D-102). Idle Slurm A100/H200 and H200-ZT/B200: no eligible work (numbers must be RTX PRO 6000; dev jobs queue 15 h+).
- Armed wait: `python3 scripts/watch.py --until 05:00`.
- Open decisions: none. Codex window 92% (full ~12-15 12:21, reset 12-19 13:02) -> Codex for every role anyway (D-098/D-115), report only when full.

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH, cap 16K), no long-input loss. D2 paused (D-089); D3 packed engine (bar 6K tok/s).
- Facts: long-horizon trace-replay JSD ranks cells like accuracy (last512 rho -0.947; short windows fail); no long-input loss 8K-128K for state plans; batch shared budget +0..3 pt (batch = M / B).

## Queue
- D-104/D-106 (user 12-15, top): one search -> DP PoC. Done when: DP picks' accuracy vs K3-fp32 / S20/S30 / PK at 96-192 MB. Next: E-0128 p3b.
- D-105 (user 12-15): math model of joint KV x state quantization via the kit process. Done when: gated candidates -> First test. Next: batch 261215-0145-jointmodel.
- D-099 / D-094..D-097: joint KV x state per cap; contest vs static best, K3-fp32, S20/S30, PK, SPK, PM-KVQ, KIVI on fresh items. Next: after p3b picks -> method contest prereg -> review.
- D-100/101 packed joint engine at the limit: E-0126 p3 queue.
- Process debt: process/directives.md ~85 active (cap 3 KB) — consolidate.

## Recent
- 12-15 D-104..D-106 (one search, math model, DP first). Kit -> 04fb390.
- 12-14 batch 261214-1800-method: K1 not adopted, K2 PARK -> E-0123 (not adopted).
- 12-14 E-0118 p1-p7: state plans beat PK at every cap 80-192 MB; JSD score validated; long input no loss.
- E-0096 CLOSED (HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0, KV3 78.5.
- E-0094 CLOSED (HOLD): dense 8B MATH-500 16K: knap_long - knapsack +5.0 T1, +4.0 T24c.
