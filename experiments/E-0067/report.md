status: running        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0067 — feasibility check for C-0153 (GGA@44 ± PW-S8, RTN vs Weyl rounding; GSM8K TRAIN dev only)

**State at the end of exec_1.** Codecs, unit tests, GGA calibration and the smoke are done. The full dev run (items 2-4 + the HE+ sanity check) is **running detached** in 5 chains on GPUs 2, 3, 5, 6, 7. It will not finish inside this call (estimate below). The next call runs `bash experiments/E-0067/code/finalize.sh` once all five chain end lines are in jobs.jsonl. That call then fills in the numbers and the three decision conditions, and sets `status: done`.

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
- [ ] done: finalize.sh → results/{per_unit.jsonl, metrics.json, table.md, analysis.log}, verdict.json; then this report's numbers.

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

Not yet evaluated: no dev data had finished at the end of this call.

## Calls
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
Pending (finalize). Smoke only: every row of all 6 arms capped at 1,024 on 2 items. Probe smoke (T 300, 2 items):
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
- Deleted: the arXiv HTML text copies in the session scratchpad (only this call read them).
- Left on purpose:
  - results/smoke/* (cited by smoke.md and the audit).
  - results/gga_plan.pt (180 KB; the frozen plan, used by the running jobs).
  - results/heplus/HumanEvalPlus.jsonl.gz (used by the running HE+ steps and the grader).
  - results/smoke/known_answer/ (synthetic rows, about 100 KB, cited).
- Running: the 5 chain jobs (pids above). Nothing else was started; the smoke, throughput and probe-smoke jobs all ended with rc 0.
