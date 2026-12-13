# RESEARCH.md — actquant rloop (PI state page; rewritten, not appended; <= 5 KB)

Updated: 2026-12-12 06:1x KST (PI on gsai-login-2; previous page: archive/RESEARCH.pre1212.md)

## Now
- 12-14 06:5x: E-0118 p3 facts: 505/token-1 = shadow row 0 treated as NULL block by vLLM kernel (fix found, ALL32f rerun finishing ~07:05); path control ALL32 - PK = -0.6 / -0.3 (SE 1.0 / 0.7) at 128 / 160 MB -> S20/S30 gain is not a path artifact; plain all-fp16 state ALL16 = +3.6 / -0.6 vs PK and -5.3..-7.8 vs S20/S30 -> the gain comes from the calibrated per-head mix (fp32 + fp16 + low-bit), not from freeing bytes. D-095 batch: K1 REJECT again -> repair_2 with p2/p3 evidence; K2 PARK (path-coincidence rate) -> Claude gate running. Next: revision 3 of E-0118 with the cap-sized head-mixed state as the arm (material change -> value gate per Round cap rule).
- 12-14 05:5x: E-0118 p2 done (~11.7 GPU-h): state is NOT binary - best state size moves with cap: 80 MB S-9 62.5 > S20 59.7 > S30 52.2 >> PK 33.3; 96 MB S-9 ~ S20 (67) > PK 52.5; 128 MB S20 79.4 / S30 78.9 > S-9 71.4 ~ PK 70.0; 160 MB S30 83.1 > S20 80.8 > PK 75.8 ~ S-9 75.3 (SE 2.2-2.4). Caveat: S20/S30 use the fp32-head shadow path (item 505 token-1 divergence). Probe p3 started (pid 434126, opus, <=8 GPU-h): ALL32 path control + plain all-fp16 state (ALL16) at 128/160 MB, 505 dump. D-095 batch: K1/K2 repaired, Codex re-gate running. Kit -> 0a4e0e9 (cost.py). Slurm vLLM lane: B200 smoke passed (driver 610, vLLM generates); H200 / RTXPro6000 smokes queued.
- 12-14 05:xx (user: build an image for Slurm): no rebuild needed - the tf5 image already has /usr/bin/python3.12, the venv's base; copied gs15 vLLM venv (8.9 GB) + W4 model + e108_code to /data-store1 assets, tools/slurm/vllm_job.sbatch; smoke jobs pending (RTXPro6000 pool busy: 56+ jobs queued by others, est. start 12-15 17:21; H200 / B200-ZT smokes queued).
- 12-14 04:5x: D-095 batch Codex gate: K1 REJECT strong (repair: same-schedule fp16 RTN arm, no static-KV3 early stop, multi-cap), K2 REJECT strong (repair: rank continuations on real paths first) -> author repairs running (claude sonnet / codex sol), then re-gate. E-0118 p2 running (60 min in). Lanes: gs15 busy with p2; Slurm idle (no vLLM venv).
- 12-14 04:xx: E-0118 p1 done (6.78 GPU-h): strata 404/973/488/313 (2-4/4-8/8-12/12-16K, MATH train); S-20/S-30 knapsack plans with fp32 heads (19/158 fp32 heads), oracle pass, fp32-head end check 19/20; PK@64 MB infeasible by ledger (PK floor 65.5-72.5 MB) -> 64 MB contrast +51.1 pt not equal-memory; 160 MB SPK-PK -0.6 pt (SE 2.65); cross-cap corr .13; projected SE(I) 1.44 @1200. Probe p2 started (pid 4188742, opus, <=14 GPU-h): caps 80/96/128 x {PK, SPK, SPK-S20, SPK-S30} + S20/S30@160, 120 items x 3 seeds -> revision 3 then review 3. Batch 261214-0300-search (D-095): 2 candidates (K1 16-bit SR state vs PK @144.83 MB; K2 history-dependent search state); both scouts dropped L1/L2/L3 (no headroom over existing menu; a search needs new menu points first); Codex gate running. Lanes: gs15 6 GPUs -> p2; Slurm idle (no vLLM venv in image).
- 12-13 20:xx (D-093, proceed without asking): offline headroom check on E-0111 (1086 items x 3 seeds): cross-fit per-item policy oracle over {PK, LS, LSP_pm, K3S5, K2} -0.002 [-0.012,+0.010] vs PK; A0-length-quartile oracle -0.005 [-0.015,+0.017]; budget gap A0 .963 vs PK .736 (12-16K: .946 vs .471). => schedule has no headroom; gap = per-byte representation quality. Scout batch scouts/261213-2030-budget launched (areas kv cache / recurrent state / eviction / mixed precision / hybrid).
- 12-13 19:xx (D-092): problem fixed = given memory budget, re-optimize KV + state as output grows. Considerations listed with Codex (scouts/261213-19xx-budget-considerations/codex.md, 18-item checklist): open = budget scope / endpoint / action timing / error decomposition (encode vs writeback vs KV) / cap-hit mechanism / legal-oracle schedule headroom / packed transition feasibility / pool serving; uncompared rivals = R-KV, Random Attention, ARKV, LazyEviction (eviction), 2611.38968 error feedback, PACE, STEPQuant/LeapQuant, StateTier, Allotrope. No launch yet.
- 12-13 01:2x (D-089): scope = KV x state joint optimization only, then review with the user. Runner = vLLM 0.35 + fake quant (exec_17; ~3.4-3.7K tok/s per arm, 400 MATH items in ~20 min per arm on one gs15 GPU). Packed engine work (exec_15 / exec_16 engine98t K2 5.5-6.3K tok/s) paused after exec_15's current call.
- 12-12 23:5x cleanup (user): kept = E-0098 exec_15 (engine98k kernels / packing), E-0100 g128 MATH cap 16K, E-0106 RULER-hard <= 32K (g128). Closed / parked: E-0099, E-0102, E-0103, E-0105 (parked), E-0107; HELMET / LBv2 / LCB / ZebraLogic / LongProc dropped; stray jobs cancelled (x13-acc-B200, items-helmet).
- 12-12 23:5x (user): ONE long-output bench (MATH: E-0100 g128 re-measure, cap 16K, R / K / K2 / S5 / K2S5 on short200 + e90 + new200) and ONE long-input bench (RULER-hard 8K / 16K / 32K, A0 / K4 / K2 / S5 / K2S5; E-0106 cut to RULER). HELMET, LongBench v2, long-output LCB / ZebraLogic / LongProc and E-0107 (TF screen) dropped. engine98k (fused state codec, tail, batch) = E-0098 exec_15.
- 12-12 22:4x: gates on batch pi-lenswitch: Codex L1 REJECT (strong; per-sequence peak set at 32K, early state compression buys nothing; repair = full-horizon budget where compressed state buys KV), L2 REJECT (moderate); Claude L1/L2 REJECT (incremental). E-0105 (state handoff mechanism, 63 eligible items) running: H1024/H4096/H8192/C on gs15, X arms on Slurm; E-0098 exec_14 building engine98j (KV g128, D-084); E-0106 exec_1 building the long-input / long-output suite harness.
- 12-12 21:5x (user: gap/hypothesis from the E-0100 length crossover): batch scouts/261212-2153-pi-lenswitch, L1 = length-scheduled state->KV memory handoff (method), L2 = does an unbiased state codec (SR / dither / error feedback, 2611.12127, 2611.38968) remove the crossover; value gates (Codex + Claude) running; E-0105 = L1 Stage A (state promoted to fp32 after t tokens: recoverable?) exec_1 building on engine98i (D-074).
- E-0100 CLOSED 12-12 17:45 (audit pass, HOLD/INCONCLUSIVE): state compression costs 24-43 points vs KV3 1.8; KV cheaper per MB above 4K, <4K unresolved (KV cheaper with reserved slot bytes) -> hybrid work = KV-only with fp32 state (Q-046 line). Next: gap / PoC from E-0100 + E-0104 (long generation, unfinished thinking).
- Topic 4 (termination): survey running (scouts/261212-0441-survey-termination, Codex + Claude); E-0102 / E-0103 paused.
  PI-20 REJECT / PI-21 MERGE into C-0156 (RTAQ 2611.37751, 2612.11997, 2612.12635 cover much of it).
- E-0098 (baseline): C = A3 PM-KVQ frozen 03:50; x9 generation chains stopped (D-075); rows re-run later on the fast
  engine (exec_10: A3 / U2 accepted, 1.5x; S2 / S3 acceptance running). E-0099 (benchmark screen): pre-lock fixes done,
  not launched (only if E-0100 needs it).
- E-0097 CLOSED kill (audited): Tc 400 MATH: fp 85.2, KV2 66.0, knap 71.8, grid 72.2, knap_long 71.8, progressive 70.2;
  losses are termination (capped <-> correct swaps).
- Rules in force: D-074 launch at smoke, reviews in parallel; D-077 speed (packed + kernels + max batch, accuracy-gated);
  Korean replies; gs15 first then Slurm (D-064). Method: kit fc5435a (effort medium; executor sonnet default).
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
