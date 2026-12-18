status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0073: feasibility check for C-0156 (stopping-decision sensitivity S_stop as a hybrid allocation score)

**State at the end of exec_2 (2026-12-09, fix round).**
- **E-0073-arms-g4 died with a CUDA OOM** (pid 367381; its log has no EXIT stamp, and reconcile wrote `unknown`).
  - It completed buckets 0-3 for all 5 options (fp, gga+pw-rtn, gga+pw-weyl, pace48, rtn8): 20 npz in results/tf_arms_g4, all kept.
  - It died in bucket 4 (T = 5,454 steps, bs 16), option fp, in the KV `torch.cat`.
- **Cause: a memory leak in tf73.py `Force`.** `lt = lp[:, TE]` is a view, so `self.lpte.append(lt)` kept every step's full fp32 log-softmax alive (16 × 248,320 × 4 B = 15.2 MiB per step).
  - Predicted peak: 9 GiB + 15.2 MiB × T.
  - Bucket 3 (T 3,432): predicted 60, measured 61.3 GiB.
  - Bucket 4 (T 5,454): predicted about 90 GiB, so it OOMs on a 95 GiB card.
  - Bucket 5 (T 8,076) would need about 129 GiB.
- **Fix: code/tf73b.py.** It is tf73.py with two changes: `self.lpte.append(lt.clone())`, and an optional allocator cap `E73_MEM_GIB` (set to 88).
  - tf73.py is unchanged, because the running GPU-5 job still loads it.
  - Measured with tf73b (E-0073-peak-g4, GPU 4, foreground, fp only, results/peak_check): the **peak on the longest bucket (5, T 8,076, bs 16) is 12.96 GiB**, and bucket 0 is 9.29 GiB. Batch size and chunking are unchanged.
  - **Numerics unchanged:** tf73b's fp bucket 0 is bit-identical to arms-g4's fp.b0.npz (nll, lpte, mte, a_kl, top3_ids, top3_lp, valid; max difference 0.0).
- **The same OOM will hit E-0073-comp-arms-g5.** Its second phase runs tf73.py over the tf_arms_g5 arms (gga-rtn, gga-weyl, ef8) for buckets 0-5, so it will die at bucket 4. Its comp phase (buckets 0-2, T ≤ 1,844) and arms buckets 0-3 fit.
- **Relaunched as E-0073-arms-g4b** (pid 385021, GPU 4, `"supersedes": "E-0073-arms-g4"`, code/launch_fix.sh):
  1. tf73b buckets 4,5 with arms-g4's options → results/tf_arms_g4. Estimate about 1.4 h (s/step .032+.129+.133+.041+.037 × 13,530 steps); timeout 2.0 h.
  2. Waits (at most 3 h) until the E-0073-comp-arms-g5 log has its EXIT stamp, then runs tf73b buckets 4,5 with fp, gga-rtn, gga-weyl, ef8 → results/tf_arms_g5. Files that already exist are skipped. Estimate about 1.2 h; timeout 1.6 h.
  - Started and checked: bucket 4 fp done in 170 s, peak 11.58 GiB (it previously OOMed here); no traceback. gga+pw-rtn bucket 4 is running.
  3. Then `code/finalize.sh` as registered. It writes finalize.done only when all files are present: arms_g4 30, arms_g5 24, comp 162.
  - GPU-h: 0.1 (peak check) + at most 3.6 (timeouts); the estimate is about 2.6.
  - finalize.done's text names "E-0073-arms-g4 E-0073-comp-arms-g5", because finalize.sh is unchanged: the GPU-5 job still runs it. **The files actually come from arms-g4 (buckets 0-3), comp-arms-g5 (comp + tf_arms_g5 buckets 0-3) and arms-g4b (buckets 4-5 of both arm folders).**
- **The three decision conditions are not yet evaluated.** Next call:
  - check jobs.jsonl for the end lines of E-0073-comp-arms-g5 (expected: failed at tf_arms_g5 bucket 4) and E-0073-arms-g4b;
  - check that results/finalize.done exists, and run `bash code/finalize.sh` if needed;
  - run `python scripts/score.py experiments/E-0073 --out experiments/E-0073/verdict.json`;
  - copy results/conditions.md into this report and set status done.

Code hash after exec_2 (inside experiments/E-0073): **267dd94de34fa6b7e5aa7fd2c0af754aadc0e4344481f3d2a9f65763ee3026bc**. The new files are code/tf73b.py and code/launch_fix.sh. tf73b is not re-smoked through the whole pipeline: its only change is the clone and the cap, and its fp output is bit-identical to tf73's on bucket 0.

### exec_1 state (superseded above)
**State at the end of exec_1 (2026-12-09).** The code is written, and the smoke and known-answer checks passed.
- Two detached jobs are running on gs15 GPUs 4 and 5, as the brief allows: **E-0073-arms-g4** (pid 367381) and **E-0073-comp-arms-g5** (pid 367399).
- Both started at 1796843749. They should end in about 2.2-2.5 h, and they cannot pass 7.3 GPU-h because every step runs under `timeout`.
- Each job runs `code/finalize.sh` when it ends. finalize.sh writes:
  - results/metrics.json, per_unit.jsonl and outputs.jsonl;
  - **results/conditions.md**, which holds the three decision conditions and the item 2-4 tables;
  - results/finalize.done, only once all 216 output files exist.
- **The three decision conditions are not yet evaluated on real data.** This report only has the smoke values (2 traces), which are not results.
- The next call should: check jobs.jsonl for the two `done` lines; run `bash code/finalize.sh` if needed; run `python scripts/score.py experiments/E-0073 --out experiments/E-0073/verdict.json`; copy conditions.md into this report; set status done.

Code hash (`find code -type f | sort | xargs sha256sum | sha256sum`, inside experiments/E-0073):
**797d72190ea9522aef72e45acf7338b6e505c175e5c7f37e4dcdea29ae8f3a0f**.
- The runner tf73.py is byte-identical to the one that ran the smoke.
- After the smoke, only the analysis and orchestration files changed: analysis73.py (outputs writer), conditions73.py (new), known_answer.py, finalize.sh, launch.sh and launch_one.sh.
- analysis73.py, conditions73.py and known_answer.py were re-run on the smoke outputs with the current code, rc 0.

## Milestones
- [x] **Code** (experiments/E-0073/code):
  - tf73.py: teacher-forced probe for items 2 and 3.
  - analysis73.py: S values, correlations, split-half, knapsack, outputs.jsonl.
  - conditions73.py: the decision conditions and the cost model.
  - known_answer.py, env.sh, job.sh, launch_one.sh, launch.sh, finalize.sh.
  - Reused read-only: E-0067 statecodecs (GGA@44 ± PW-S8), E-0064 arms (StateArm rtn8/ef8, pace48_int8buf, make_cache), and E-0068 e61.Sess61 (KIVI), linear_names, arms68.SessProc, memory68 and the AWQ+GPTQ W3/W4 4B weights.
- [x] **Sanity tests pass** (results/smoke/smoke.md):
  - fp2 (a repeat of fp) gives 0 exactly.
  - Every state codec gated to an empty layer group gives 0 exactly. This includes PACE's int8 k/v buffer, so the gating is exact.
  - BF16 single forward vs BF16 forced decode: mean NLL 0.245097 vs 0.245111.
  - The KL floor from fp16 storage is 1.3e-5.
- [x] **Smoke** (E-0073-smoke, GPU 4, rc 0, 7.9 min): 2 closing traces + 1 donor, with every option type through tf73 → analysis73 → score.py.
  - score.py: lock_ok true, verdict "none". Its only problem is "no predictions block", which is expected for a feasibility prereg (as in E-0067).
  - **Known-answer contrast PASS**: bias:1 lowers the </think> logit by 1.
    - Predicted dlogp per trace from fp's p: 0.9335 / 0.0039. Measured: 0.9336 / 0.0039.
    - The margin drop is exactly 1.0.
    - S_stop − S_ord: predicted 0.4687, measured 0.4688.
    - The toy knapsack finds the known optimum.
- [x] **Full run launched**: E-0073-arms-g4 and E-0073-comp-arms-g5 (jobs.jsonl).
- [x] **Fix round (exec_2)**: OOM cause found, fix bit-identical, E-0073-arms-g4b launched (see top).
- [ ] done: needs finalize.sh, the conditions copied into this report, and verdict.json.

## What runs (code/launch.sh)
**Traces.** The traces are the E-0067 fp dev outputs: Qwen3.5-4B BF16, thinking, GSM8K TRAIN, cap 8K, 100 ids. Of these, 78 close (</think> once). The other 22 are open at the cap.
- The closing traces are sorted by the closing position c and cut into 6 buckets of 13.
- Each bucket also holds 3 open traces, used as ordinary-position donors. The batch is 16 traces.
- Each batch is forced for T = max c + 1 steps through BF16 and through every option, on the option's own decode path (`generate` with a forcing logits processor, as E-0067 tf_probe).
- Recorded at every forced position: the NLL of the forced token, log p(</think>), and the margin of </think> over the best other token.
- At the anchors: KL(BF16 ‖ option) and the top-3 tokens at c.
- Ordinary positions for trace i: position c_i in up to 6 donors of the same batch. A donor is a trace that closes later than c_i + 16 or never closes, with no </think> or <|im_end|> within ±16 of c_i. Donors are drawn with rng 73000 + id. So the ordinary positions are at the same absolute decode depth.

| job | GPU | runs | est. wall |
|---|---|---|---|
| E-0073-arms-g4 | 4 | item 2, buckets 0-5: fp, gga+pw-rtn, gga+pw-weyl, pace48, rtn8 | ~2.2 h (timeout 3.6 h) |
| E-0073-comp-arms-g5 | 5 | item 3, buckets 0-2 (39 closing traces, c ≤ 1,843): fp; st:g:{rtn8, pace48, ggapw} × 4 GDN groups; kv:i:{2,4} × 8 attention layers; then fpsf + w:g:{attn,gdn,mlp}:{3,4} × 4 groups (single forward, 24 options). Then item 2 buckets 0-5: fp, gga-rtn, gga-weyl, ef8 | ~1.3 h + ~1.2 h (timeouts 2.0 + 1.7 h) |

Measured s/step at bs 16: fp .033, gga+pw-rtn .129, st:0:rtn8 .034, st:0:pace48 .037. At bs 3 (smoke): gga-rtn .064, pace48 .042, rtn8 .037, ef8 .038, kv .033.

## Implementation choices (the prereg leaves these open)
1. **Ordinary positions.** "Length-matched, same relative depth" is read as the same absolute position c_i in other traces of the same batch (the same number of decoded tokens, so the same state-error accumulation), ±16 tokens clear of any stop token.
2. **S_stop = mean over closing traces of log p_BF16(</think>|c) − log p_option(</think>|c).** This is the NLL change at c.
   - S_ord = the mean NLL change of the forced token at the ordinary positions. This is the registered cost pair for the knapsack.
   - The KL pair (KL at c vs KL at ordinary positions) and the margin drop are reported as well.
   - Whole-trace dNLL = the mean NLL change over positions 0..c of the closing trace.
3. **Item 3 component menu.**
   - **State**: 4 groups of 6 consecutive GDN layers, each with options RTN8 (E-0064 StateArm rtn8), PACE48 (E-0064 pace48_int8buf), GGA+PW (E-0067 gga+pw-rtn), or FP32. Each codec is gated to the group's layers.
   - **KV**: each of the 8 attention layers, with options KIVI2, KIVI4 (E-0068 Sess61 restricted to that layer) or BF16.
   - **Weights**: decoder linears per group of 8 layers, by class, with options W3, W4 (E-0068 AWQ+GPTQ) or BF16. The classes are attention projections, GDN projections and **MLP**.
   - MLP is not named in the prereg ("attention / GDN projections"). I added it because it holds 64% of the linear weight bytes (4,320 of 6,800 MiB in BF16), and a cap that only frees attention and GDN bytes would leave little to choose. MLP options enter both knapsacks equally. See Deviations.
   - Weight options use one forward per trace instead of forced decode. This is exact for static weights. Their reference is the BF16 single forward (fpsf).
4. **Memory model and cap.**
   - The memory model is E-0068's memory68 formulas (4B, 16K, batch 1):
     - KIVI: G = R = 32.
     - W: b/8 + 4/128 B per value.
     - State: FP32 is 4 B per value, RTN8 is 1 + 6/128 B, PACE is 6.4375/8 B (pace_report.json), and GGA+PW uses statecodecs.bytes_formula on the group's sub-plan with m = 8.
     - Everything else is a fixed BF16 cost plus the conv state.
   - **The registered single cap is E-0068 arm a2's total (W4 + KIVI4 + S8EF) = 3.174 GiB.** I chose an existing arm's memory rather than a tuned value. Picks at 10/25/50/75% of the [min, max] range (2.646-8.382 GiB) are also reported, for information only.
   - The knapsack is an exact multiple-choice DP with bytes rounded up to 64 KiB. Negative costs (an option that does better than BF16) are kept as measured.
5. **Cap rates for item 2.** These are development data only:
   - E-0067's dev runs (100 train ids): the 8K cap, and 4K = "not finished within 4,096 tokens".
   - E-0064's dev re-check: rtn8 and ef8 on the first 40 of those ids at the 4K cap.
   - The E-0064 300-item results are verdict data, so they are not used.
6. **Split-half reliability.** Random halves of the traces are drawn 500 times. In each draw, every option's S is computed on each half; then I take the Pearson r between the two halves across options, and apply Spearman-Brown.
   - Item 2 (7 quantized arms) is reported at 64 traces and at all available traces (78).
   - Item 3 (52 component-options, and per class) is reported at its 39 traces. The 64-trace count is not available there because item 3 uses buckets 0-2 only.
7. **Item 4 / condition (c) cost model.** E-0067's measured BF16 lockstep decode is 0.107 s/step at bs 100. I multiply that by 16,384 steps × 3 batches per pick, then by a per-pick slowdown:
   - GGA+PW and PACE48 groups: E-0067's bs-100 whole-model overhead divided by 4.
   - RTN8 groups and KIVI layers: this run's measured wall ratios.
   - The 3 picks are the S_stop pick, the S_ord pick and BF16. Constant s/step at 16K makes this a lower bound.

## Breakdown and outputs
Pending (next call): S per arm and per component-option, broken down by bucket (by.bucket in per_unit.jsonl) and class; examples from outputs.jsonl.
- One observation from the smoke already matters for reading S_stop: the traces are *sampled* (E-0064 sampler, T 1.0). At trace 41's closing position, BF16's own top-1 is "The" (log p −0.59), and </think> has log p −2.29 (p 0.10). At trace 4745, p(</think>) = 0.998.
- So c is sometimes a low-probability sampled stop. The per-trace distribution of log p_ref(</think>) at c is recorded (outputs.jsonl `lpte_ref_at_c`) and should be read next to S_stop.

## Deviations from the prereg
- MLP weight groups were added to the item-3 menu (choice 3). Both knapsacks see the same menu, so this does not change what (a) compares; it only widens the choice set.
- Item 3 uses the 39 shortest closing traces (c ≤ 1,843; buckets 0-2), not all 78, to fit the 8 GPU-h cap. Its split-half reliability is therefore measured at 39 traces. Item 2 uses all 78 closing traces.
- No E-0066 traces were added: 78 closing traces are enough for the 64-trace split-half.

## Problems / what a fix round needs
- exec_2: E-0073-arms-g4 OOM (leak in Force, see top), fixed in tf73b.py. E-0073-comp-arms-g5 will fail at tf_arms_g5 bucket 4 for the same reason; arms-g4b step 2 covers that.
- None so far. If a job times out, its completed buckets are still analysed (the loop runs bucket by bucket, options inside each bucket). analysis.log reports the file counts, and finalize.done is then absent.

## GPU-h
Smoke 0.13 GPU-h. Launched jobs are bounded by timeouts at 7.3 GPU-h; the estimate is about 4.7 GPU-h.

## Calls
- 2026-12-09 exec_2:
  - Fix round. Diagnosed the arms-g4 OOM, measured the peak with the fix (E-0073-peak-g4), checked that the numerics are bit-identical, and launched E-0073-arms-g4b.
  - Files changed (all inside E-0073):
    - code/tf73b.py, code/launch_fix.sh (new)
    - jobs.jsonl, report.md
    - results/peak_check/, results/logs/E-0073-peak-g4.log, results/logs/E-0073-arms-g4b.log
  - Nothing outside E-0073 was changed.
- 2026-12-09 exec_1:
  - Built the code, ran the smoke (E-0073-smoke), the sanity checks and the known-answer check, and launched E-0073-arms-g4 and E-0073-comp-arms-g5.
  - Files changed (all inside experiments/E-0073):
    - report.md, jobs.jsonl
    - code/{tf73.py, analysis73.py, conditions73.py, known_answer.py, env.sh, job.sh, launch_one.sh, launch.sh, finalize.sh}
    - results/smoke/*, results/logs/*
    - results/tf_arms_g4/, results/tf_arms_g5/, results/tf_comp/ (being written by the jobs)
  - Nothing outside E-0073 was changed.

## Cleanup
- exec_2:
  - Deleted: a scratch folder I created (empty).
  - Kept: results/peak_check (720 KB: the peak measurement and the bit-identity evidence) and results/logs/E-0073-peak-g4.log.
  - E-0073-arms-g4's partial outputs (20 npz) are kept and reused.
- exec_1:
- Deleted: nothing (this call created no temporary files outside E-0073; a foreground wait helper ended by itself).
- Kept on purpose:
  - results/smoke/ (460 KB: smoke.md, the known-answer log, metrics, per_unit, outputs, tf/*.npz cited by smoke.md).
  - results/logs/.
  - The running jobs' output folders.
- No caches, environments or model copies were created. The AWQ+GPTQ weights in /SSD/huggingface/actquant_E-0068 belong to E-0068 and were only read.
- PI 21:05: E-0073-comp-arms-g5 died with the predicted OOM (no EXIT stamp, so arms-g4b's wait would stall up to 3 h); its buckets 4,5 relaunched now on idle GPU 5 as E-0073-arms-g5b (tf73b, same options, existing files skipped); arms-g4b's step 2 will then skip them.

## Result (PI, 21:55; finalize ok; results/conditions.md)
- (a) picks differ at the cap: True (19 of 28 components). (b1) S_stop split-half 0.90-0.94: True. (c) 10.2 GPU-h: True.
- (b2) S_stop orders arm cap rates as well as whole-trace dNLL: **False** — rho with the dev cap rate 0.37 (8K, 6 arms) /
  -0.03 (4K) / 0.41 (8 arms) vs whole-trace dNLL 0.77 / 0.89 / 0.93; partial (whole | S_stop) 0.87-0.94.
- Teacher-forced at BF16's closing position, several lossy options raise log p(</think>) (S_stop dlogp < 0: GGA+PW -0.24,
  GGA-RTN -0.17, PACE48 -0.13) although their cap rates are equal or higher: the stop-position score has the wrong sign;
  its knapsack pick would buy W3 and KV2. Accumulated drift over the whole trace, not a late stop decision, tracks
  termination.
-> C-0156 parks (condition b2 fails): whole-trace NLL change, not stop-position sensitivity, predicts which state codecs
leave the trace unfinished.
