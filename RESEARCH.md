# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-15 01:4x KST (previous: archive/RESEARCH.pre1215_0140.md)

## Now
- Method in use: none adopted for D1. Strongest measured cells (dev probes, unreviewed): head-mixed state S20/S30 (+9..+15 pt vs PK at 96-160 MB); uniform KIVI K3 g128 + fp32 state (+18.3 @96, +9.2 @128, +1.7 @160 vs PK).
- Search line (D-103/104/106): ONE search, no lambda, no per-cap search; PoC = 2-D MCKP DP over (KV B/tok, state B) -> one front, caps/lengths = lookups. NSGA deferred (helper stopped).
- Running:
  - E-0128 p2 seconds-scale JSD evaluator (fast128 teacher-forced prefill; fidelity vs full protocol on gs15 GPU 0/5; ~02:30).
  - E-0128 p3b DP PoC: v1 unit costs (513 plans) -> front -> additivity -> picks at 96-192 MB, 16K -> accuracy vs K3-fp32/S20/S30/PK (exec_p3b).
  - E-0128 p3d propagation DP (D-107): CPU parts built, waits fast128; next call adds the accumulated-error DP state (now only depth weights + cross terms).
  - E-0124 p1 JSD 30/31 -> picks + accuracy (~06:00; data + comparison rows).
  - E-0126 p3 engine tok/s queue (GPU 7 / Slurm; ~05:30). Best so far K2S5 4,863-5,151, joint JK128L16 3,863-4,479 (< 6,000).
  - Batch scouts/261215-0145-jointmodel (D-105 math model of joint KV x state error): literature reader -> two scouts (leads L1 additivity, L2 GDN error propagation, L3 rate-distortion) -> next: pre-gate attack, both gates.
  - E-0122 waits for GPU 2,4 (after E-0128).
- Just finished: E-0121 p1d (03:0x): KV x head-mixed state best per cap = K3-S20 78.1 @96 (+6.7 vs K3-fp32), 128/160 ties (80.3 / 81.4 vs K3-fp32 78.6 / 80.8). E-0125 p1 fast state path 2x (S20 1,970-2,025, S30 2,192-2,356 tok/s; JSD equal; acc -1.9 +- 1.5..2.3, cause open). E-0127 p1 online ladder tooling (p2 dropped). E-0123 rebuild not adopted. E-0128 p1 tooling (strat40 traces rho 0.9993 vs full).
- gs15 GPU 7 = speed lane (D-102). Idle Slurm A100/H200 and H200-ZT/B200: no eligible work (numbers must be RTX PRO 6000; dev jobs queue 15 h+).
- Armed wait: `python3 scripts/watch.py --until 02:10`.
- Open decisions: none. Codex window 89% (full ~12-15 14:00, reset 12-19) -> keep Codex to gates/readers.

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
