status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0067 — feasibility check for C-0153 (GGA@44 ± PW-S8, RTN vs Weyl rounding; GSM8K TRAIN dev only)

**State (exec_2).** All 5 chains ended rc 0; `finalize.sh` ran ok (results/{per_unit.jsonl, metrics.json, table.md, analysis.log, finalize.done}; verdict.json = "none" because the prereg has no predictions block, lock_ok true). Facts only; no interpretation.

## Results (GSM8K TRAIN dev, n = 100 items, Qwen3.5-4B, one sample per item; 4K = the 8K run truncated at 4,096 and rescored)
| cap | arm | acc | cap rate | mean tokens | failure types |
|---|---|---|---|---|---|
| 8K | fp | 0.77 | 0.23 | 4278 | cap_open_think 22, cap_after_think 1 |
| 8K | gga-rtn | 0.65 | 0.35 | 5401 | cap_open_think 35 |
| 8K | gga-weyl | 0.60 | 0.40 | 5135 | cap_open_think 39, cap_after_think 1 |
| 8K | gga+pw-rtn | 0.80 | 0.19 | 3969 | cap_open_think 19, wrong_number 1 |
| 8K | gga+pw-weyl | 0.70 | 0.29 | 4734 | cap_open_think 28, cap_after_think 1, wrong_number 1 |
| 8K | pace48 | 0.77 | 0.22 | 4581 | cap_open_think 21, wrong_number 1, cap_after_think 1 |
| 4K | fp | 0.54 | 0.46 | 2877 | cap_open_think 44, cap_after_think 2 |
| 4K | gga-rtn | 0.34 | 0.66 | 3340 | cap_open_think 65, cap_after_think 1 |
| 4K | gga-weyl | 0.41 | 0.59 | 3161 | cap_open_think 57, cap_after_think 2 |
| 4K | gga+pw-rtn | 0.58 | 0.42 | 2835 | cap_open_think 38, cap_after_think 4 |
| 4K | gga+pw-weyl | 0.46 | 0.54 | 3125 | cap_open_think 52, cap_after_think 2 |
| 4K | pace48 | 0.45 | 0.55 | 3065 | cap_open_think 51, cap_after_think 4 |

Almost every failure is a thinking trace still open at the cap; wrong final numbers are 0-1 per arm. So the accuracy differences below are mostly differences in how many items finish thinking inside the cap (mean tokens follow the same order). Median margin (mean over items) at 8K: fp 6.52, gga-rtn 5.44, gga-weyl 5.51, gga+pw-rtn 6.73, gga+pw-weyl 5.94, pace48 6.37 (results/metrics.json per_arm).

### Paired discordances (only-first-arm-correct / only-second-arm-correct; SE at n=100; z projected to 300 items)
| cap | pair | diff | only hi / only lo | SE(100) | z at 300 |
|---|---|---|---|---|---|
| 8K | gga+pw-rtn - gga-rtn | +0.15 | 19 / 4 | 0.046 | 5.67 |
| 8K | gga-weyl - gga-rtn | -0.05 | 10 / 15 | 0.050 | -1.73 |
| 8K | gga+pw-weyl - gga-weyl | +0.10 | 21 / 11 | 0.056 | 3.10 |
| 8K | fp - gga-weyl | +0.17 | 19 / 2 | 0.043 | 6.88 |
| 4K | gga+pw-rtn - gga-rtn | +0.24 | 29 / 5 | 0.053 | 7.78 |
| 4K | gga-weyl - gga-rtn | +0.07 | 17 / 10 | 0.052 | 2.34 |
| 4K | gga+pw-weyl - gga-weyl | +0.05 | 18 / 13 | 0.056 | 1.55 |
| 4K | fp - gga-weyl | +0.13 | 23 / 10 | 0.056 | 4.00 |
Extra pairs (metrics.json): 8K gga+pw-weyl - gga+pw-rtn -0.10 (4 / 14); 4K -0.12 (10 / 22). 8K pace48 - gga-weyl +0.17; 4K +0.04.
Where the breakdown does not support a claim: the Weyl-vs-RTN sign differs between caps without PW (4K +0.07, 8K -0.05, both within about 2 SE) and in the PW arms Weyl is below RTN at both caps. These are single-sample, 100-item numbers.

### Recency signature measurability (item 3; probe on the first 60 dev items, first 2,048 fp-forced positions)
- First argmax divergence from fp (median position, IQR): gga-rtn 39.5 (26-69), gga-weyl 35 (26-55), gga+pw-rtn 69 (34-127), gga+pw-weyl 56.5 (36-102), pace48 64.5 (32-128). No arm is "never".
- Mean KL(fp||arm) by position bin 0-128 / 128-512 / 512-1024 / 1024-2048: gga-rtn .0085/.0186/.0235/.0276; gga-weyl .0108/.0173/.0225/.0277; gga+pw-rtn .0023/.0058/.0078/.0102; gga+pw-weyl .0036/.0085/.0116/.0176; pace48 .0043/.0058/.0092/.0123. KL grows with position in every arm.
- PW gain (KL of no-PW minus KL of PW), absolute by bin, rtn: .0061/.0128/.0156/.0157; weyl: .0072/.0088/.0108/.0091. Relative gain by bin, rtn: .72/.69/.67/.63; weyl: .67/.51/.48/.37.
- Early-minus-late relative gain: PW over RTN +0.090 (SE at 300 = 0.0049); PW over Weyl +0.295 (SE at 300 = 0.0076). The early share of the absolute gain (bin 0-128 holds 6.25% of the positions): rtn 12.2%, weyl 20.1%. So an early concentration in relative terms is measurable at 300 items; in absolute terms the gain rises with position in the RTN pair.
- Per-head state error (mean relative Frobenius error at step 64 / 256 / 1024): gga-rtn .343/.392/.429; gga-weyl .438/.502/.518; gga+pw-rtn .174/.227/.248; gga+pw-weyl .220/.292/.323; pace48 .150/.173/.219. Step 2048 is NaN (too few items reach it).
- Head time constant: tau quantiles over the 768 heads (0, .25, .5, .75, 1) = 0.17 / 1.37 / 28.4 / 2070 / 40537 tokens. Spearman over heads of log(err_noPW / err_PW) vs log tau: PW over RTN -0.892 / -0.894 / -0.912; PW over Weyl -0.888 / -0.891 / -0.913 (steps 64 / 256 / 1024); bootstrap SE at 300 about 0.001. The PW error reduction is larger in short-tau heads, and this is distinguishable from uniform with the 60-item probe. Mean log error ratio, PW over RTN: 0.74 / 0.65 / 0.64; over Weyl 0.78 / 0.66 / 0.61.
- Caveat: the SEs resample items (60) and treat positions and heads as given; gga-weyl vs gga-rtn gain by bin is -0.0023/.0013/.0011/.0003 (not a PW effect).

### Throughput and projected GPU-h (one lockstep batch bs 100, 8,192 steps, RTX PRO 6000, sdpa)
| arm | wall s | s/step | tok/s | peak GiB | GPU-h per 300 items at 8K |
|---|---|---|---|---|---|
| fp | 875 | 0.107 | 489 | 39.9 | 0.73 |
| gga-rtn | 2941 | 0.359 | 184 | 40.4 | 2.45 |
| gga-weyl | 3077 | 0.376 | 167 | 40.2 | 2.56 |
| gga+pw-rtn | 5605 | 0.684 | 71 | 46.0 | 4.67 |
| gga+pw-weyl | 5745 | 0.701 | 82 | 45.9 | 4.79 |
| pace48 | 1073 | 0.131 | 427 | 39.9 | 0.89 |
- 300 x 6 arms at 8K = 16.1 GPU-h (dev walls x 3 batches). At 16K, if s/step stays constant and the step count doubles: about 32 GPU-h (extrapolated, not measured; attention cost per step grows with length, so this is a lower bound). 4K upper bound: 8.0 GPU-h. All at bs 100 on one GPU; the T-4 protocol (4B thinking 16K, Q-014) fits 64 GPU-h under that extrapolation.

### HE+ sanity (published endpoint; n = 163, cap 4,096, 1 sample, own EvalPlus-equivalent grader)
| arm | pass | cap rate | mean tokens | published (Table 1, 4B) |
|---|---|---|---|---|
| fp | 0.479 | 0.442 | 2504 | 86.89 (FP32) |
| gga-rtn | 0.466 | 0.485 | 2623 | 78.66 (GGA@44) |
| gga+pw-rtn | 0.540 | 0.399 | 2398 | 81.10 (GGA@44+PW-S8) |
Not reproduced in absolute level: all three are far below the published values, and 44-48% of the outputs hit the 4,096 cap (the paper's cap is 100K). Differences (n=163, unpaired SE about 0.04): PW - GGA +0.074 here vs +2.44 pts published; fp - GGA +0.013 here vs +8.2 pts published. Ordering fp > gga-rtn is as published only by 1 point; PW > GGA is as published in sign. Per-item pairing and the grader's failure types are in results/heplus/grade.log.

## Decision conditions (results/metrics.json "conditions")
- (a) gga+pw-rtn - gga-rtn >= 0.15 where fp caps on <= 25%: **8K: fp cap 0.23, diff +0.15 (19 / 4): met, exactly at the threshold**. 4K: fp cap 0.46, diff +0.24, not eligible. Met at 8K only.
- (b) fp - gga-weyl >= 3 paired SE projected to 300: **met at both caps** (8K +0.17, z 6.88; 4K +0.13, z 4.00).
- (c) 300 x 6 arms <= 64 GPU-h: **met** (16.1 GPU-h at 8K, 8.0 at 4K; about 32 extrapolated for 16K).
- All three at the same cap: **8K yes, 4K no** (because (a) is not eligible at 4K).

## GPU-h used
Five chains: 1.10 + 1.39 + 1.47 + 1.60 + 3.24 = **8.80 GPU-h** (jobs.jsonl start/end). With calibration and smoke (about 0.6 GPU-h, exec_1 estimate) about 9.4 GPU-h, under the 10 GPU-h cap. This call used 0 GPU-h. The PW arms' bs-100 peak was 46 GiB.

Code hash: **a8d841a3607b9d5af8f980f2dd43b11aa05dd82fdea0682b0a20ae945601355b**. prereg.lock matches (score.py lock_ok true).

## Milestones
- [x] **Code** (experiments/E-0067/code):
  - statecodecs.py: GGA@44 RTN / Weyl codec, PW wrapper, packing, bytes.
  - calib_gga.py, run_dev.py, tf_probe.py, heplus_grade.py, analysis.py.
  - test_codecs.py, known_answer.py, env.sh, job.sh, smoke.sh, launch.sh, finalize.sh.
- [x] **Sanity / unit tests: ALL_PASS** (results/smoke/smoke.md, results/smoke/tests_codecs.log):
  - The Weyl phase is identical to E-0064's StateArm._u in both hash and table mode.
  - RTN codes equal StateQuant's STEP `fit` bit for bit.
  - Weyl is unbiased: the mean code minus y is ≤ 0.013 over 200 stores.
  - Pack / unpack round-trips, and the measured bytes equal the formula.
  - **PW merge = exact sum when quantization is off**, on StateQuant's own PureWrite class: relative state error 1.5e-7 and readout error 1.8e-7 against the exact GDN recurrence over 40 steps.
- [x] **GGA@44 calibration** (32 × 2048 WikiText-2 train tokens, 290 s):
  - Head counts INT2/4/6/8/FP16 are 356/154/160/66/32. The paper's Table 2 has 369/139/151/77/32.
  - Bits per value: 4.747 (paper 4.753). With PW-S8: 5.778 (paper 5.784).
- [x] **Smoke** through the production runner: 2 items × 6 arms, all rc 0.
  - The probe smoke and the HE+ smoke also ran.
  - score.py: lock_ok true. The verdict is "none" because the prereg has no predictions block (a feasibility check, as registered).
  - The known-answer contrast is exact (+0.18 / +0.10 / +0.30).
- [x] **Full dev run launched** (jobs.jsonl): E-0067-chain-g2 (pid 269128), -g3 (269207), -g5 (269287), -g6 (269367), -g7 (269449). All started at 1796823851. GPU memory is 19-24 GB each.
- [x] done (exec_2): finalize.sh → results/{per_unit.jsonl, metrics.json, table.md, analysis.log}, verdict.json; then this report's numbers.

### What the chains run (code/launch.sh)
| chain | GPU | steps |
|---|---|---|
| g2 | 2 | dev gga+pw-rtn → HE+ gga+pw-rtn |
| g3 | 3 | dev gga+pw-weyl |
| g5 | 5 | dev gga-rtn → HE+ gga-rtn |
| g6 | 6 | dev gga-weyl → (waits for fp) probe B {gga+pw-rtn, gga+pw-weyl} |
| g7 | 7 | dev fp → dev pace48 → probe A {gga-rtn, gga-weyl, pace48} → HE+ fp |

- **dev**: the 100 GSM8K TRAIN ids in results/dev_ids.json (E-0063's 40 + 60 drawn with numpy seed 67000), cap 8,192, bs 100 (one lockstep batch). Sampler and scorer are E-0064's. The 4K result is the same ids truncated at 4,096 and rescored (analysis.py).
- **HE+**: 164 problems, cap 4,096, bs 164.
- **probe**: fp's dev outputs teacher-forced, first 60 items, the first 2,048 decode positions, bs 20.

### Projected time and GPU-h (from the bs-50 step times: fp 0.048, GGA 0.167, GGA+PW 0.332 s/step; bs 100 assumed ≈ 1.5-2× slower per step)
- dev:
  - fp about 0.2 h, pace48 about 0.3 h.
  - gga-rtn / gga-weyl about 0.6-0.8 h each.
  - gga+pw-rtn / gga+pw-weyl about 1.1-1.6 h each.
- probe A about 0.8 h, probe B about 1.4 h. HE+ about 0.1 / 0.4 / 0.8 h.
- Observed at the end of this call: after about 22 min of wall time, none of the 6 dev runs had finished its single bs-100 batch, fp included. fp's estimate was about 12 min, so bs 100 is slower per step than assumed. GPU memory: 24-27 GB on GPUs 2, 3, 5, 6 and 44 GB on GPU 7 (fp).
  - **If the measured walls exceed the estimate, the 10 GPU-h cap may be passed.** The next call should check the walls in results/raw/*.info.json. If needed, drop or shorten probe B or the HE+ steps; the cut must be written up in the report.
- **Total ≈ 7-9 GPU-h. With 0.6 GPU-h of smoke and calibration, that is within the 10 GPU-h cap.** Wall time is about 3-3.5 h; the critical path is g6 (gga-weyl, then probe B).

## Implementation choices (the papers underspecify these; each chosen as stated)
1. **GGA@44 = StateQuant `GGA(4)`** (E-0054 clone @71d6db6, methods_ext/gga.py, implemented from arXiv 2610.39931). I checked it line by line against the paper:
   - Eq. 6 adjoint (G^wb_T = 0, J = q gᵀ + G, G_{t-1} = A_tᵀ J).
   - Eq. 8 cost.
   - The STEP candidate quantizer: dual-axis fp16 factors, group-32 rows for 2-bit, menu {2,4,6,8}.
   - 32 pivots by risk after a preliminary DP, then a DP at B_int 2816.
   - Snapshots every 8 tokens, reservoir 64 per layer, seed 0.
   - Unspecified in the paper: **how the 32 calibration windows are chosen**. I took uniform random start offsets (torch seed 0) in the "\n\n"-joined non-empty train text. Result: 13 fewer INT2 heads than the paper (356 vs 369), and bits per value within 0.006.
2. **PW-S8 = StateQuant `PureWrite(base, m=8)`**, which follows Algorithm 1:
   - FP8 E4M3 vectors with an FP32 amax/448 scale.
   - The left factor is re-encoded after every propagation.
   - The oldest pair is evicted after the readout and merged before requantization.
   - Pivots keep an fp16 full update with no queue.
   - The queue is empty at the first decoded token, and prefill follows the base path.
   - Bytes: queues reserved for all 768 heads, as in the paper's Table 3.
3. **Weyl rounding inside GGA** (my choice; the paper has none):
   - The scale fit (absmax bound + LS refit with the RTN codes) is identical in both arms. Only the final stored code is dithered: z = floor(y + u), and for 2-bit heads (levels ±1, ±3), z = 2·floor((y+1)/2 + u) − 1.
   - u is E-0064's index-recomputed phase. The store index t is per layer; t = 0 at the prompt-end store, and it resets per batch.
   - Cost: one int32 counter per sequence (formula) or per layer (as measured); +0.00006 b.
   - Pivots get no dither in either arm.
4. **Rounding points: fp prompt, rounded at the prompt end, then every decoded token** (the paper's and StateQuant's GGA preset). E-0064 instead rounded at every store, including prefill.
5. **PACE-4/8 is E-0064's arm unchanged** (pace48 + int8 k/v buffer, E-0054 calibration on WikiText-2 test). Its bytes come from the formula: **6.4375 b**, against 4.747 (GGA) and 5.778 (GGA+PW). It is not at matched bytes.
6. **Published-number sanity check: HumanEval+** (Table 1, 4B: FP32 86.89, GGA@44 78.66, GGA@44+PW-S8 81.10).
   - It is the cheapest published endpoint: the paper's mean output is 1.3-1.4K tokens. AIME, HMMT, GPQA and MATH500 run 15-90K tokens.
   - Deviations: cap 4,096 instead of 100K, 1 sample instead of 2, and my own EvalPlus-equivalent grader (EvalPlus is not installed). The grader compares the outputs of the canonical solution on base+plus inputs with atol/rtol 1e-7. HumanEval/130 is excluded (its canonical solution times out).
   - The dataset was downloaded from the EvalPlus GitHub release v0.1.10 into results/heplus/ (0.9 MB).
7. **Recency probe (item 3):**
   - KL(fp‖arm) of the raw next-token distribution at every teacher-forced position.
   - "Greedy divergence" = the first position where the arm's argmax ≠ fp's argmax on fp's prefix.
   - Per-head relative Frobenius state error at decode steps 64 / 256 / 1024 / 2048. For PW this is the logical state O + Σ p vᵀ.
   - Per-head τ = 1 / mean(−g) over the forced positions, from the model's own gate.
   - Readouts: the PW gain per position bin (0-128, 128-512, 512-1024, 1024-2048); the early-minus-late relative gain with its SE projected to 300 items; and the Spearman correlation over 768 heads of log(err_noPW / err_PW) against log τ, with its bootstrap SE projected to 300.
   - The probe uses 60 of the 100 items to stay within the cap.

## Decision conditions (to be evaluated by finalize.sh → results/metrics.json "conditions")
- (a) gga+pw-rtn − gga-rtn ≥ 0.15 at a cap where fp caps on ≤ 25% of items (4K or 8K).
- (b) fp − gga-weyl ≥ 3 paired SE projected to 300 items.
- (c) 300 × 6 arms ≤ 64 GPU-h, from the measured dev walls × 3.

Evaluated in the Decision conditions section above.

## Calls
- 2026-12-09 exec_2: ran finalize.sh (HE+ grading, probe merge, analysis, score.py); read the metrics and wrote this report. Files changed: report.md, results/{per_unit.jsonl, metrics.json, table.md, analysis.log, score.out, finalize.done, heplus/*.graded.jsonl, heplus/grade.log, tf/all/*}, verdict.json. Deleted code/__pycache__.
- 2026-12-09 exec_1:
  - Read the prereg, both papers (arXiv HTML) and StateQuant's GGA / PW code.
  - Wrote the codec wrapper, tests, calibration, runner, probe, HE+ grader, analysis, launch and finalize.
  - Ran the tests, the calibration, the smoke (6 arms), a throughput test, the probe smoke and the HE+ smoke.
  - Launched the 5 dev chains.
  - Files changed (all inside experiments/E-0067/):
    - report.md, jobs.jsonl
    - code/{env.sh, job.sh, statecodecs.py, calib_gga.py, run_dev.py, tf_probe.py, heplus_grade.py, analysis.py, test_codecs.py, known_answer.py, smoke.sh, launch.sh, finalize.sh}
    - results/{gga_plan.pt, gga_plan.json, dev_ids.json, heplus/HumanEvalPlus.jsonl.gz, logs/*, smoke/*}
  - Nothing outside E-0067 was changed. prereg.md and prereg.lock were not touched.

## Breakdown and outputs
The tables above replace the smoke numbers. Smoke only (exec_1): every row of all 6 arms capped at 1,024 on 2 items. Probe smoke (T 300, 2 items):
- Mean KL to fp: gga-rtn 0.0149, gga-weyl 0.0106, gga+pw-rtn 0.0049, gga+pw-weyl 0.0051, pace48 0.0043.
- First argmax divergence (median position): 99.5, 20, 70.5, 125, 28.

## Deviations from the prereg
- Probe on 60 of the 100 dev items: GPU cap.
- HE+ as the published endpoint, with the deviations in choice 6. "One published number per new codec" is GGA@44 and GGA@44+PW-S8 on HE+.
- Final cap: E-0066's protocol was not fixed yet, so 8K is run and 4K is read by truncation, as the prereg allows.
- PACE48 is reused from E-0064 (6.44 b), so it is not at matched bytes.

## Problems / what a fix round needs
None known. Risk: the bs-100 peak memory at 8K for the PW arms is unmeasured; the smoke at bs 50 / 384 steps was 15 GiB. If a chain fails, its log is results/logs/E-0067-chain-gN.log.

## Cleanup
- exec_2: deleted code/__pycache__. The 5 chain jobs have ended (no process left). Left on purpose: results/raw/*.traces.npz, results/tf/{A,B,all} (inputs to analysis.py and the audit; tf/all duplicates A and B, which finalize.sh recreates), results/heplus/*.
- Deleted: the arXiv HTML text copies in the session scratchpad (only this call read them).
- Left on purpose:
  - results/smoke/* (cited by smoke.md and the audit).
  - results/gga_plan.pt (180 KB; the frozen plan, used by the running jobs).
  - results/heplus/HumanEvalPlus.jsonl.gz (used by the running HE+ steps and the grader).
  - results/smoke/known_answer/ (synthetic rows, about 100 KB, cited).
- Running: the 5 chain jobs (pids above). Nothing else was started; the smoke, throughput and probe-smoke jobs all ended with rc 0.
