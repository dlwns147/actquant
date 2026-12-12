# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-12 06:1x KST (PI on gsai-login-2; previous page: archive/RESEARCH.pre1212.md)

## Now
- PRIORITY (D-076 / D-075, user 12-12): PoC on topic 3 = E-0100 (hybrid Qwen3.5-4B: accuracy cost per MB of
  compressing the running state vs the KV cache, by generation-length bin; novelty check: open, related.md).
  Running: R / S / Sb on Slurm RTXPro6000 (1756407-12); K, K2 on gs15 GPUs 0,1 / 2,4; S5 on gs15 5,6. ALL ARMS MOVED to engine98g 09:3x (acceptance passed): S / S5 / Sb on gs15 GPUs 0,1,2,4,5,6 (raw gs15:/SSD/actquant_rloop/E-0100/raw98g),
  R / K / K2 on Slurm RTXPro6000 (raw cluster assets E-0100/raw98g). 10:30 rows/200: R ~88, K ~88, K2 ~68, Sb ~57, S5 ~50, S ~28. Old raw kept, not analysed. Raw on gs15
  /SSD/actquant_rloop/E-0100/raw -> copy to cluster raw before finalize (code/finalize.sh, then score.py).
- Topic 4 (termination): survey running (scouts/261212-0441-survey-termination, Codex + Claude); E-0102 / E-0103 paused.
  PI-20 REJECT / PI-21 MERGE into C-0156 (RTAQ 2611.37751, 2612.11997, 2612.12635 cover much of it).
- E-0098 (baseline): C = A3 PM-KVQ frozen 03:50; x9 generation chains stopped (D-075); rows re-run later on the fast
  engine (exec_10: A3 / U2 accepted, 1.5x; S2 / S3 acceptance running). E-0099 (benchmark screen): pre-lock fixes done,
  not launched (only if E-0100 needs it).
- E-0097 CLOSED kill (audited): Tc 400 MATH: fp 85.2, KV2 66.0, knap 71.8, grid 72.2, knap_long 71.8, progressive 70.2;
  losses are termination (capped <-> correct swaps).
- Rules in force: D-074 launch at smoke, reviews in parallel; D-077 speed (packed + kernels + max batch, accuracy-gated);
  Korean replies; gs15 first then Slurm (D-064). Method: kit 39a5eb1 (effort medium; executor sonnet default).
- Open decisions: Q-001-3, Q-005, Q-007 (none blocks).

## Queue
- Kit dd7f045 trial (6 batches from 12-12): areas.md carries a measured baseline record per area; measure per cohort.
  Baselines on our units: E-0097 (above), E-0098 calibration (PM-KVQ best), E-0100 (running).
- Kit 947e38b: repair with the method-contest recast for this week's strawman-rival REJECTs (R: G-29 K1, PI-20,
  R: D-078 K1) after E-0100 results; repair round (kit 0bacc06) for older non-adopted candidates.
- R: G-29 and R: D-078 closed 12-12 (no candidate adopted; Codex scouts found no open gap). Next gap search starts
  from E-0100's measured per-MB costs.

## Recent
- E-0101 feasibility (K1 source-split): 89 eligible long-input reasoning items (hybrid), 0 dense -> returned.
- E-0096 CLOSED (audit pass, HOLD): hybrid 4B W4 32K MATH: FP 87.5, KV4 77.0, KV3 78.5, KV2+PACE48 52.5.
- E-0094 CLOSED (audit pass, HOLD): dense 8B MATH-500 16K: knap_long - knapsack +5.0 T1, +4.0 T24c.
- E-0087: hybrid MATH 32K FP 87.5 vs KV2 55 (median 11K vs 22K tokens); dense MATH too easy at 32K.
