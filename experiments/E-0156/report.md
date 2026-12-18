# E-0156 report

## p1 — published state allocation methods on Qwen3.5-4B (STEPQuant+PW, PACE-4/8, GGA+PW vs the Eq. 8 DP)
**Status: running** (stage 3 queue, run ids `E-0156-main-g{0,1,2,3,4,7}`, `E-0156-acc156_*`; queue submitted at epoch 1797630557, eta about 60-90 min after that). Full text: `results/probes/p1.md`.
- Stage 1 done: STEPQuant+PW at 32 pivots = 9,108,064 B = 5.7908 b/value (paper 5.790); GGA+PW 9,106,272 B; Eq. 8 DP 9,108,064 B. Eq. 8 cost: STEP 1.992, GGA 0.161, DP 0.111.
- PACE-4/8: unsupported on our engine (no codec / buffer path; only an HF packed path at 57-86 tok/s); stop (a) applied, not decoded; no arm at the 6.44 point.
- Stage 2 done: 1,224 unused MATH items remain (120 drawn); zero unused ZebraLogic 4..6 grids, so Zebra uses 120 of 146 unused 3x5 / 5x3 / 3x6 / 6x3 grids (different, easier mix). Lock sha256 5f58db99...a7f.
- Not done: accuracy numbers, seeds 4-7 rule, RULER-hard, measured packed peak, parity tests. See `## Continue` in p1.md.

## E-0156 p2 (2026-12-19) — queued, no accuracy yet
- All 8 gs15 GPUs were busy, so p2 only prepared and queued step 1: four 7 MB plan files (P52DB7 6,998,368 B; Eq. 8 DP menu {2,4,6,8}; DP over STEP price; DP over PACE price, all ≤ the cap), `results/lock_p2.json` (sha256 9a6a7f88...f13e) written before launch, 16 jobs chained behind p1's queues on GPUs 0 1 2 3 4 7 (`code_p2/w2.sh`, `OUT=acc156p2`).
- Not done: PACE-4/8 scored path, ana156 and seeds 4-7, checks, RULER-hard, reading outputs. See `results/probes/p2.md` `## Continue`.

## E-0156 p3 (2026-12-19) — PACE-4/8 in the scored path; queued, no accuracy yet
- PACE-4/8 (StateQuant @71d6db6 `pace48` + INT8 k/v buffer, d_P 8, 6.4375 b/value = 10,125,312 B by Eq. 6) runs in the scored vLLM path: `code_p3/fqpace.py`, `run131p.py`, `p156p3.sh`. Check against the repository codec on real engine states: 6,144 decode roundings and 3,168 prompt-end roundings, max relative error **0.0** (bit-equal); synthetic states of 3 layers also 0.0; with rounding off the generated ids equal the fp32 arm. Deviations: prompt rounded once at its end (not every 256 tokens), prompt k / v not INT8-rounded, fp32 scales, bytes by formula.
- STEP plan codec in the engine vs the repository `fit` on real states: within 2.4e-3 of the head maximum, 96.3-99.95 % of head-states bit-equal (p1 had not verified this).
- Third lock `results/lock_p3.json` (sha256 e92d96e5…238f) written first; 12 jobs (PACE-4/8, Eq. 8 DP, GGA+PW at the 6.44 cap, math + Zebra, seeds 0-3) on a shared list, running from GPUs 5 and 6, then the other six GPUs after the p2 queues. `code_p3/ana156p3.py` handles all three byte points.
- Incident: two of my check processes shared a GPU with scored jobs; one p2 job (`zebra_ASTEP7_k01`) failed at start-up and was resubmitted. Details, numbers, `## Continue`: `results/probes/p3.md`. Nothing committed.
