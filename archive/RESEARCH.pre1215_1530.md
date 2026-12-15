# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-15 01:4x KST (previous: archive/RESEARCH.pre1215_0140.md)

## Now
- Method in use: none adopted for D1. Strongest measured cells (dev probes, unreviewed): head-mixed state S20/S30 (+9..+15 pt vs PK at 96-160 MB); uniform KIVI K3 g128 + fp32 state (+18.3 @96, +9.2 @128, +1.7 @160 vs PK).
- Search line (D-103/104/106): ONE search, no lambda, no per-cap search; PoC = 2-D MCKP DP over (KV B/tok, state B) -> one front, caps/lengths = lookups. NSGA deferred (helper stopped).
- Running:
  - E-0128 p9: bug-impact audit (_kvq_mix), chunk-measured length-resolved unit costs vs original teacher, joint front + joint length schedule vs PM-KVQ / GGA+PW / KIVI.
  - E-0136 p1: our DP state allocation vs GGA+PW allocation (same codec/bytes).
  - E-0132 p6: ceiling rows on fresh 120 (bf16 KV+fp32 state, K3/bf16 x fp32/S30 uncapped; gs15 0/1) -> max attainable gain over GGA+PW.
  - E-0132 p5: ZebraLogic rows at 96/128 MB for K3-S20/S30 vs KIVI, GGA+PW (gs15 2/4/5).
- Just finished: E-0128 p8: best KV:state ratio moves with length (0.9->3.9) and budget, but the static joint front loses to PM-KVQ progressive at 19/27 memory points (no length schedule, old costs); _kvq_mix bug found. E-0126 p10: K3-LS20 packed (exact) but 5.0K tok/s (fp32 slab halves batch); S20 6,008 / K2S5 6,858 / JK128L16 6,471 tok/s over 2 repeats. E-0132 p6 ceiling: uncapped 80.8%; quantization loss <= ~2 pt, cap/eviction loss +5.8 @96 = the headroom. E-0134 p1 RETIRE — compact (rank-44) GDN state collapses on long generation (36.7% vs S30 80.0% @96 MB). Batch headroom 0 adopted. E-0135 p1 STOP — removing eviction entirely at K3-S30 96 MB gains only +2.1±1.8 pt, so no eviction rule can give 3 pt there. E-0132 p4 baselines on fresh 120: ours beat PM-KVQ (+7..+22) and KIVI@96 (+5..+7), tie KIVI@128, not separable from GGA+PW (+0.8..+3.3, <1.3 SE) -> GGA+PW is the binding rival. E-0132 p3 NO GO — K3-LS20 does not replicate on fresh items (pooled +0.8±1.6 @96, +0.2±1.0 @128 vs best static); every joint/dynamic plan so far ties best static. E-0128 p4 front length ladder loses to K3-LS20 (−8.9 @96, −3.6 @128; stage 0 not fp32) -> dropped. E-0132 p2 K3-LS20 (late switch) best measured cell: 96 MB 78.9% (+3.1 vs K3-S20, +3.3 vs DP pick), 128 MB 82.2% (+3.9 vs K3-S20, +0.8 vs K3-fp32), all < 2 SE. E-0126 p8 D3 bar reached in single runs (K2S5 6,858, JK128L16 6,466, S20 6,010 tok/s); p9 teacher top-1 99.1-99.6%. E-0128 p3h DP PoC parity; p2u strided per-cap argmin 4/7. C-0166 killed. Findings: process/findings.md.
- gs15 GPU 7 = speed lane (D-102). Idle Slurm A100/H200 and H200-ZT/B200: no eligible work (numbers must be RTX PRO 6000; dev jobs queue 15 h+).
- Armed wait: `python3 scripts/watch.py --until 15:17`.
- Open decisions: none for the user. PI diagnosis (13:3x, PROCESS rule 'two consecutive batches, no adoption' — jointwin, headroom): allocation (λ, DP, ladder, late switch), eviction (ceiling −2.1±1.8 @96) and compact state (collapse) all fail to give +3 over the binding rival GGA+PW; our K3 + head-mixed state cells lead it by +0.8..+3.3 (< 1.3 SE). Missing input: the ceiling (E-0132 p6: model ceiling and KV/state/cap losses on fresh items) — next batch only on the lever whose measured loss vs GGA+PW is >= 3 pt; if none, D1 is recorded as not winnable by runtime allocation on this model at these caps (decision row for the user). Codex never rationed (kit 29cd03e).

## Standing
- Goal: CHARTER 1.1 D1 (G-31 b) — joint KV + recurrent-state allocation on Qwen3.5-4B W4 (awqclipstd), beat KIVI g128 / GGA+PW / PM-KVQ at equal measured memory on long output (MATH, cap 16K), no long-input loss. D2 paused (D-089); D3 packed engine (bar 6K tok/s).
- Facts: long-horizon trace-replay JSD ranks cells like accuracy (last512 rho -0.947; short windows fail); no long-input loss 8K-128K for state plans; batch shared budget +0..3 pt (batch = M / B).

## Queue
- D-104/D-106 (user 12-15, top): one search -> DP PoC. DONE 08:5x (E-0128 p3h): DP pick ties best static at 96-192 MB (-2.5..+3.3, all within ~1 SE). Next: batch 261215-0852-jointwin (where joint beats static).
- D-105 (user 12-15): math model of joint KV x state quantization via the kit process. Done when: gated candidates -> First test. Batch 0145 closed (0 adopted); model term = E-0128 p3c/p3f.
- D-099 / D-094..D-097: joint KV x state per cap; contest vs static best, K3-fp32, S20/S30, PK, SPK, PM-KVQ, KIVI on fresh items. Next: after p3b picks -> method contest prereg -> review.
- D-100/101 packed joint engine at the limit: E-0126 p6.
- Process debt: process/directives.md 5.6 KB (cap 3 KB) — dtidy running.

## Recent
- 12-15 D-104..D-106 (one search, math model, DP first). Kit -> 04fb390.
- 12-14 batch 261214-1800-method: K1 not adopted, K2 PARK -> E-0123 (not adopted).
- 12-14 E-0118 p1-p7: state plans beat PK at every cap 80-192 MB; JSD score validated; long input no loss.
- E-0096 CLOSED (HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0, KV3 78.5.
- E-0094 CLOSED (HOLD): dense 8B MATH-500 16K: knap_long - knapsack +5.0 T1, +4.0 T24c.
