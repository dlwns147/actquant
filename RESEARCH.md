# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-14 21:3x KST (PI on gsai-login-2; previous page with the 12-13/14 hourly lines: archive/RESEARCH.pre1214_2130.md)

## Now
- Method in use: none adopted for D1. Strongest measured cells (E-0118/E-0121 dev probes, unreviewed): cap-sized head-mixed state S20/S30 (+9..+15 pt vs PK at 96-160 MB) and uniform KIVI K3 g128 + fp32 state (+18.3 @96, +9.2 @128, +1.7 @160 vs PK; 3x the state plans' tok/s).
- Running: E-0121 p1c (18 KV x S20/S30 cells, s32 row fix; gs15 GPU 0,1,2,4,5,7; eta 23:30) -> read p1c_vs_p5.md: does any KV x state pair beat K3-fp32 and S20/S30. E-0122 p1b (JSD score on non-benchmark traces; waits for p1c, then <1 GB GPUs; eta 12-15 04:30) -> transfer yes/no decides the selection source. E-0123 p2 (sonnet: build state-rebuild replay harness + known-answer tests, then K2 PARK measurement; <= 8 GPU-h; eta 22:22).
- Just finished: batch 261214-1800-method closed (K1 PI table REJECT incremental: per-cap table vs static S20 ceiling +2.2 @160, 0 elsewhere; K2 PARK strong -> E-0123). Shared-budget (batch) headroom offline +0..3 pt -> batch handled as M = pool / B. Kit -> ba5a2df.
- Armed wait: `python3 scripts/watch.py --until 21:50` (re-arm each check).
- Next: E-0121 p1c tables -> with E-0122 decide the D1 contest arms (Families line first, kit df9524e), then the method contest prereg (new E, E-0118 rev 3 lineage) -> review.
- Open decisions: none.

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH, cap 16K), no long-input loss. D2 paused (D-089), D3 packed engine (state arms 3.5-3.8K tok/s, bar 6K).
- Facts (dev probes, observations.md): long-horizon trace-replay JSD ranks cells like accuracy (last512 rho -0.947; short windows fail); no long-input loss 8K-128K for state plans; batch shared budget +0..3 pt only.

## Queue
- D-094 / D-095 / D-096 (user 12-13/14): KV x state jointly per cap as output grows + a search method + a JSD score. Done when: a locked method contest on fresh strata items passes audit. Last 19:4x: per-cap search has ~no headroom over one static plan; score validated on dev traces (p6). Next: E-0121 p1c + E-0122 -> contest arms (static best pair, K3-fp32, S20/S30, PK, SPK, PM-KVQ, KIVI) -> prereg.
- D-097 (12-14): KV {4,3,2} g128 + mixed. Done when: E-0121 grid complete and read. Last 18:5x: K3-fp32 strong, Kmix no gain; KV x state cells rerunning (p1c). Next: read p1c.
- D-096 64K/128K: done (p7). D-096 score: done on dev traces (p6); non-benchmark transfer = E-0122.
- Batch question (user 12-14): answered 19:xx — shared budget offline +0..3 pt; batch stays M = pool / B.
- Slurm vLLM lane (user 12-14): B200 works; H200 stalled; RTXPro6000 smoke queued.
- Process debt: process/directives.md 77 active / 17 KB (cap 3 KB) — consolidate.

## Recent
- 12-14 batch 261214-1800-method: K1 not adopted (incremental), K2 PARK -> E-0123.
- 12-14 E-0118 p1-p7 (probes, no verdict): state plans beat PK at every cap 80-192 MB; ALL32 path control = PK; JSD score validated; long input no loss.
- 12-14 batches 261214-0300-search, 261214-0750-statemix: closed dry.
- E-0096 CLOSED (audit pass, HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0, KV3 78.5, KV2+PACE48 52.5.
- E-0094 CLOSED (audit pass, HOLD): dense 8B MATH-500 16K: knap_long - knapsack +5.0 T1, +4.0 T24c.
