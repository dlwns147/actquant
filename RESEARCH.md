# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-14 21:3x KST (PI on gsai-login-2; previous page with the 12-13/14 hourly lines: archive/RESEARCH.pre1214_2130.md)

## Now
- Method in use: none adopted for D1. Strongest measured cells (E-0118/E-0121 dev probes, unreviewed): cap-sized head-mixed state S20/S30 (+9..+15 pt vs PK at 96-160 MB) and uniform KIVI K3 g128 + fp32 state (+18.3 @96, +9.2 @128, +1.7 @160 vs PK; 3x the state plans' tok/s).
- Running (00:3x): E-0124 p1 JSD 22/31 (gs15 0,5; Slurm KA 1782363 ran 00:19, comparison not yet recorded -> lane unused, gs15 finishes the 9 left); p1b adds Slurm RTXPro6000 lanes, bit-equal check first) -> picks per cap + one-lambda pick (D-103), accuracy; eta 06:00 or earlier. E-0121 p1d 20 S20/S30 cells (GPU 1,2,4; eta ~03:00). E-0125 fast in-place state fake quant: S20@128 1,106 -> ~2,000 tok/s, S30@160 1,045 -> ~2,240 (equivalence JSD + accuracy checks running, GPU 7). E-0126 p2 engine speed + KV unit widths (GPU 7 / Slurm). E-0122 waits for GPU 2,4.
- Just finished: batch 261214-1800-method closed (K1 PI table REJECT incremental: per-cap table vs static S20 ceiling +2.2 @160, 0 elsewhere; K2 PARK strong -> E-0123). Shared-budget (batch) headroom offline +0..3 pt -> batch handled as M = pool / B. Kit -> f7cb27e. p1c valid part: K3-fp32 / SPK / JNT rows unchanged; JNT@96 9.4 with 0 preemption.
- Armed wait: `python3 scripts/watch.py --until 01:15` (re-arm each check).
- Next: E-0121 p1c tables -> with E-0122 decide the D1 contest arms (Families line first, kit df9524e), then the method contest prereg (new E, E-0118 rev 3 lineage) -> review.
- D-105 (01:4x, user): math model of joint KV x state quantization -> batch scouts/261215-0145-jointmodel (Codex literature reader -> two scouts with leads L1-L3 -> next: pre-gate attack, gates). chain pid 1329731.
- E-0128 p3 DP (01:3x): 2-D MCKP front in 0.08 s CPU (71,874 points); v0 costs (short calibration) reproduce E-0124 / JNT splits -> no new info; v1 = 513 single-unit long-JSD plans waits for p2 fast128 -> on p2 pass: `ex E-0128 p3b` with report p3 commands.
- D-104 (00:4x, user): no lambda sweep -> E-0128 p1: ONE NSGA2+surrogate search over the joint KV x state encoding, objectives (long JSD, KV B/tok, state B) -> one Pareto archive; any cap / length / batch = lookup. E-0124 kept as data + seed points; E-0127 p2 dropped.
- D-099 (21:5x, user): mix KV and state in ONE plan -> E-0124 p1 (joint plan family per cap by exchange-rate sweep, long-JSD pick, accuracy of picks vs corners; GPUs 0,5 + freed ones). E-0122 limited to GPU 7 (lower priority).
- gs15 GPU 7 = speed lane (D-102: E-0125 / E-0126 only).
- Idle excused (23:5x): Slurm RTXPro6000 3 of 4 idle while E-0124 p1b known-answer job 1782363 waits in that queue (lane used only after it passes bit-equal). Slurm A100-80GB,H200 and H200-ZT/B200-ZT partly idle — no further eligible work (accuracy/JSD rows must be RTX PRO 6000; E-0126 / E-0127 tooling submit there as they need).
- Open decisions: none.

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH, cap 16K), no long-input loss. D2 paused (D-089), D3 packed engine (state arms 3.5-3.8K tok/s, bar 6K).
- Facts (dev probes, observations.md): long-horizon trace-replay JSD ranks cells like accuracy (last512 rho -0.947; short windows fail); no long-input loss 8K-128K for state plans; batch shared budget +0..3 pt only.

## Queue
- D-099 (user 12-14 21:5x, top): joint KV x state plans, not KV grid x state grid. Done when: E-0124 p1 tables (JSD pick per cap + accuracy vs K3-fp32 / S20/S30 / PK). Next: E-0124 p1 running.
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
