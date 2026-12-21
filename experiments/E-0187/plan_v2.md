# E-0187 plan v2 (after review v1 and ideas i1; amends plan.md)

Question: does deferred commit (re-quantise each GDN head's matrix only every p writes, intermediate writes kept exact and replayed at read)
reduce forced-window damage at equal measured bytes vs the deployed HX1017+quad (6,997,856 B), on ALL GDN heads, no layer list?

## Bytes (frozen, CPU, results/bytes187.json)
- D layout (PW queue kept, exact replay of the deployed recurrence minus intermediate matrix quantisations): 398 B per value head per pending
  write (k bf16 stored once per key head, g fp32, beta bf16, the rolled-out queue entry in slot format 264 B). D4 buffer 916,992 B/row.
- Q layout (ideas i1 outside, coordinator amendment 1: the PW-S8 queue re-purposed as the pending buffer): slot = k bf16 shared (128) + v fp8
  (128) + fp16 v-scale + g fp32 + beta bf16 = 264 B = one PW slot; 8 slots -> commit period 9, total exactly 6,997,856 B.
- Funded D4F: HX1017's own allocator (p73 greedy on p69 head costs) from HX1017, all 768 heads free, budget minus buffer: 305 heads moved, all
  layers, slack 0. WB (same allocator, no buffer) == HX1017 exactly -> WB collapses into HX.

## Stage 1 (forced, existing E-0185 T 40 + S 15 histories, t_b 1024, 256 writes, KL(EX || arm) per step, paired by history)
Arms: HX (R0, deployed), Z1 (codec-path control: torch re-encode every write), D4 unfunded (HX widths + D buffer; over budget, diagnostic),
Q9 (equal bytes, primary contest arm), Q1 (no queue, quantise every write: control separating "no propagated branches" from "fewer
encodes"), D4F funded (separate engine jobs, plan D4F, own EX and R0F).
Gates before output: G1 D p=1 rows bitwise = deployed (in-batch); G2 per-step parity vs an independent torch replay that skips only the
intermediate matrix quantisations (queue bytes, state, read) across queue rollover and commits; D p=1e9 = unquantised replay; latency of a
kernel-level replay variant (Triton microbenchmark) reported, +10 % limit for a deployment claim.
Per-head instrumentation (ideas i1 decision, amendment 2): per (layer, head) commit-residual energy and read error vs the in-batch EX state,
for later fitting of D_h(p) ~ e_h L_h / p on calibration histories and test on held-out ones (no extra arm now).
Pass (contest): arm - HX >= 0.004 nats/step with paired history-bootstrap 95 % CI > 0 in both strata, for funded D4F and for Q9; D4F - WB
collapses to D4F - HX. Readings: D4 unfunded fails -> injection-count account fails for this implementation; only D4F fails -> the follow-up
is a calibrated per-head replay-vs-width price; Q9 passes -> equal-byte deferred commit inside the queue bytes works (PACE / LeapQuant-like
period, but in the PW bytes and with quad dither).
Caveat: arms act from t_b only (as E-0185); D4F's coarser pre-window widths are not charged in the window KL (favours D4F).
Stage 2 (free generation vs HX1017+quad, GGA+PW, STEP, PACE on fresh items) only on the coordinator's order.
Not taken now: rolling checkpoint (ideas design; later variant); per-head period rule and phase control (ideas decision; after stage 1).
Budget: 24 GPU-h; stage 1 ~ 11 jobs x ~0.3 h + smokes on gs14 L40S.
