status: infeasible     # exec_2: the registered scorer exactness check cannot pass as written for a bf16 parallel scorer: the decode fp16 baseline is the path the calibration traces were greedily selected on (offset 0.0003-0.0015 nats/token vs any other arithmetic); W components with no cache rule fail by the same amount. Quantized paths agree (24/24 <= 0.001 at m 4096). Scorer not run; steps 3-5 not started. PI decision needed (see exec_2).

# Report E-0094

## exec_2 (2026-12-10 16:20-17:10 UTC): scorer moved to the engine93sp3 rule; registered exactness check infeasible as written
Steps run: (1) diagnosis of exec_1's failed check, (2) sim94 / check94 updated to the engine93sp3 fake rule, check re-run (smoke
M 300, then M 4096) on GPU 0, (3) diagnosis of the new failure. The production scorer was NOT run: lane E-0094-x2main stopped
before it (rc 2) and lane E-0094-x2score exited on the failed check (rc 3) without taking GPU 2. Steps 3-5 were not started.
GPU-h this call: 0.39 (GPU 0, 16:17-17:00 UTC). prereg.md / prereg.lock untouched.

### 1. Why exec_1's check failed (results/smoke/check/check.json, 7 / 24)
- The failure has the same size for the 2 **W components**, where the scorer and the decode share no cache rule at all
  (|diff| 0.0005-0.0044), as for the 4 K / V components (0.00004-0.0053). The fp16 parallel log-probs differ from the decode
  ones per token by up to 0.13-0.29 nats. So the failure was not a cache-rule mismatch. exec_2 located its cause (§3).
- exec_1's sim94 also followed the old rule (masks only for n > 128, 128-wide Hadamard on the masked vector, pre/post-mask regions),
  which is no longer the engine's rule (§2).

### 2. Rule update (deviations, decisions Q-031 / Q-032; E-0093 Steps 11-12)
New files `code/sim94b.py`, `code/check94b.py`, `code/score94b.py`, `code/lane94d.sh`, `code/diag94b.py`. sim94 / check94 / score94 are
kept unchanged (exec_1 results cite them).
- sim94b follows fake93k3 (rule (a) + DeferMask) exactly:
  - Masks: decided at the row's first K-group quantization, using the same HF forward and pruner code as DeferMask._fwd / _set_masks.
    - Prompt n >= 128: from the prompt.
    - Prompt n < 128: from the first 128 ids of prompt + trace.
    - Every trace is now pruned for prune > 0. exec_1's copying of rows for n <= 128 is removed: 37 of 48 traces were affected.
  - K: sink j < fk = ceil(8 / kg) * kg is m * K. The rest is block-Hadamard over the kept channels: quantize / dequantize at width
    Dk, scatter back, pruned channels 0.
  - V: j < 8 is m * V. The rest is per-token groups over the Dv kept rotated channels, with a partial last group.
  - Decode thresholds are unchanged: K quantized for j < (p // 128) * 128, V for j < p - 128.
- check94b reference: fake93k3.Engine with _fk / _fv restricted to the one (layer, part). Its fp baseline is the same engine with
  nothing selected, which equals the engine93x fp decode bitwise (max 0.0). W components keep the engine93x fp reference.
- Traces: 2 with n > 128 (idx 38: n 340; idx 30: n 277) and 2 with n < 128 (idx 23: n 48; idx 19: n 125, deferred masks).
  The 4 run together at B 4. Components: the exec_1 set, with K L22 now p16 so that a 3-bit block-Hadamard at Dk 112 is covered.
- **Deviation (exec_2):** the criterion is evaluated at m = 4,096 tokens per trace (exec_1: 400). Prefixes 400 / 1,024 / 2,048 are
  reported. The prereg says "4 fixed short traces"; 4,096 tokens is still a quarter of a 16K trace.
- Memory pricing by kvlayout (Q-032) enters step 4. Not reached.

### 3. Result of the registered check (results/smoke/check_b/; table and identity check in results/smoke/smoke.md "exec_2")
- **FAIL: 13 / 24 within 0.001 at m 4,096, max 0.00202.** fp16 sim vs itself is exactly 0 (bitwise, 4 / 4). At m 400 / 1,024 /
  2,048: 4 / 11 / 9 pass.
- **Cause.** Split the registered gap as gap = (lp_fp_sim - lp_fp_dec) - (lp_q_sim - lp_q_dec) (`code/diag94b.py`, `check_b/diag.md`):

| trace (n) | fp16 term: sim − decode, nats/token | quantized term: max \|sim − decode\| over the 6 components | registered gap, range over the 6 |
|---|---|---|---|
| 38 (340) | −0.00148 | 0.00034 | −0.00181 … −0.00123 |
| 30 (277) | −0.00135 | 0.00066 | −0.00202 … −0.00077 |
| 23 (48, deferred) | −0.00085 | 0.00097 | −0.00182 … −0.00029 |
| 19 (125, deferred) | −0.00027 | 0.00059 | −0.00086 … +0.00005 |

  - With quantization, parallel and decode agree within 0.001 in **24 / 24** rows. This holds for K and V, pruned rows and both
    deferred-mask traces included; max 0.00097, so the margin is thin.
  - The failure comes entirely from the **fp16 baseline**. The parallel fp16 log-probs are lower than the decode fp16 ones by
    0.0003-0.0015 nats/token, consistently per trace. The signed gap is negative in 23 / 24 rows, W included.
  - **Reading (mechanism, not tested further):** the calibration traces are the greedy argmax of the decode fp path (calib lp == decode
    fp lp, bitwise). At near-ties that path picked its own top-1. Any other arithmetic (the parallel forward, or a quantized model)
    loses that selection advantage. A decode quantized run pays it inside dNLL_decode; the parallel scorer pays it in both of its
    terms, so it cancels there.
  - Consequence: decode dNLL ≈ parallel dNLL + |fp16 term|. That is a per-trace constant, about the size of the single-component
    dNLLs themselves (decode 0.0002-0.0032, parallel −0.0008-0.0020 in this check).
  - Under the prereg's equal per-trace weights, the constant adds the same amount to every option. Option rankings and
    knapsack choices are then unchanged, as long as the term is the same for every option. The check supports that for these 6
    components only.
- No sign of a cache-rule mismatch:
  - Before the quantized cache is first read (n > 128 traces), the signed gap is 0.00000-0.00001.
  - The quantized term does not grow on the K / V rows compared with the W rows.
  - The deferred-mask traces (n 48, 125) behave like the n > 128 ones.

### 4. Why the prereg cannot run as written, and the smallest changes (PI decision)
The prereg's Sanity line needs both "abs(dNLL_parallel − decode dNLL) <= 0.001" and "the fp16 path gives exactly 0". Any scorer
that does not reproduce the decode arithmetic bit for bit fails the first, because of the fp16 selection term. This includes the W
components, which have no cache rule. A scorer whose fp16 baseline is the decode log-probs (the recorded calibration lp) passes
the first but fails the second. Two options:
- (A) **Recommended.** Keep the scorer as built (score94b, sim fp16 baseline; the fp16 path gives 0). Replace the criterion's
  decode baseline with the quantized-path test |mean_t(lp_q_sim − lp_q_dec)| <= 0.001 at m = 4,096. This already passes 24 / 24
  (max 0.00097). Optionally re-run it on 4 more traces, because the margin is thin.
- (B) Use the recorded decode fp16 lp (`traces.jsonl` 'lp') as the scorer's fp16 baseline: dNLL = mean(lp_calib − lp_q_sim). The
  registered abs-diff criterion then holds at m 4,096 (= the quantized term above, 24 / 24). The "fp16 path = 0" line fails: it
  gives the per-trace fp16 term instead, and that term enters every option's score as the same constant.
Either way, the production scorer is ready: `code/score94b.py`, smoke on 2 traces × layer 35, 202 rows in 4 s,
`results/smoke/score_b/`. With a PI decision the next call launches it with `bash code/lane94d.sh <run_id> score <gpu>` (claim
files over 36 layers) on GPUs 0 / 2. For that run, the main-lane check needs to be skipped or re-pointed; today lane94d keys on
`check_b/check.json` PASS.
- **Scorer cost estimate.** From the exec_1 timing on the same sim: ≈ 0.2 s per (option, trace) on average.
  - K / V: 36 × 2 × 40 options × 48 traces = 138,240.
  - W: 36 × 21 × 48 = 36,288.
  - Total ≈ 10 GPU-h, about 5 h wall on 2 GPUs. exec_1's estimate of 89K forwards assumed copied prune rows, which no longer apply.

### 5. Steps 3-5: not started (facts for the next call)
- **Step 3.** E-0093 lane s12lane3 was still running at 17:05 UTC:
  - knap5.155 acceptance: **PASS** (`E-0093/results/s12/check_knap5.155.md`; storage exact, B1 = B8 = B24 = B128 bitwise, 19,596 B/token = kvlayout).
  - grid5.155: still running. No FAIL so far.
  - The tier non-weight terms on engine93sp3 have not been measured.
- **Step 4, arms 2 / 3 (old objective).** The project knapsack is search_tf5 `search_mckp.py`: DP-MCKP over per-module marginal
  JSD on gov_report, with `--marginals_from` to reuse stored marginals.
  - The stored finals `save/awq_table/2611101700_..._finals/` hold only `archs.csv`; no marginals are on /SSD.
  - So arms 2 / 3 on this space need either the original marginals file, or a re-measurement of the marginals on engine93sp3's rule
    (W 252 modules × 2 options + K / V 72 modules × 39 options ≈ 3.3K JSD evaluations). The (8, 128) KV option was never in the
    old space either.
  - This is the blocker for the T1 picks of arms 2 / 3 (E-0091). `results/picks/` was not written.
- **Step 5 (budget gate):** not reached. The gate used 566 tok/s (engine93s). engine93sp2 measured 250-290 tok/s at B 24, 16K
  (E-0093 Step 11). engine93sp3's own bench is in s12lane3. The branch total must be recomputed from it.

### Jobs (this call)
- E-0094-x2main: GPU 0, pid 642630; check smoke, check, score smoke; rc 2 (check failed), 16:17-17:00 UTC.
- E-0094-x2score: waited for GPU 2; rc 3 (check failed). Never used the GPU.

## exec_1 (2026-12-10 14:20-15:00 UTC): steps 1-2 coded and launched, no GPU yet
The prompt's rules name E-0086. I followed its "This call" section (E-0094). prereg.md / prereg.lock are untouched.

### State at the end of this call
- **No GPU was empty** during this call (all 8 had a compute process, 10-90 GB used). Every GPU step is in a detached lane
  that waits for an empty GPU: no compute process and < 1 GiB used at two checks 300 s apart, plus a per-GPU mkdir lock in
  `results/logs/gpu<g>.lock`. GPU-h used so far: 0.
- **E-0093 step 10** (engine93sp acceptance, lane E-0093-s10lane, GPU 6) was still running at 14:21 UTC. Its log had reached
  the first reference prompt of knap5.155. experiments/E-0093/report.md has no "Step 10" section yet, so step 3 (tiers)
  has not started.

### Milestones
- [x] Step 2 scorer written (`code/sim94.py`) and CPU-tested against a stepwise application of the cache rule: PASS, max
  per-token gap 9.5e-7 (fp32) in 17 / 18 cases and 7.2e-5 in one. Details in `results/smoke/smoke.md` §0.
- [~] Step 1 calibration (`code/calib94.py`): lane E-0094-s12main runs a 2-item smoke, then the 48 items on engine93x mode
  'fp', greedy, cap 16,384, B = free memory / per-row cache (about 28 on an empty 96 GB GPU) → `results/calib/traces.jsonl`
  (prompt ids, tokens, per-token fp32 log-prob of the chosen token, margins, entropies, cap / closed-think) and `summary.json`.
- [~] Step 2 sanity (`code/check94.py`): the registered exactness check (4 traces x 6 components, decode reference, fp16 =
  exactly 0), then timing → `results/smoke/check/check.json`. Then a scorer smoke on 2 traces, layer 35 →
  `results/smoke/score/`.
- [~] Step 2 production scorer (`code/score94.py`). It starts automatically only if the check passes: lane s12main continues
  with it, and lane E-0094-s2score1 waits for the PASS and then takes a second empty GPU. The two lanes share the 36 layers
  through claim files (`results/scores/L<l>.claim`, `.done`) and write `results/scores/L<l>.jsonl`, one row per option and
  trace: dNLL_long, dNLL_short (first 1,024 targets), dNLL per position bin 0-1K / 1K-4K / 4K-8K / 8K+, pruned channels, seconds.
- [ ] Step 3 tiers (waits for E-0093 step 10 PASS). [ ] Step 4 picks. [ ] Step 5 budget gate and MATH-500.
- [ ] T1 picks of arms 2 / 3 → `results/picks/T1_{knap,grid}.json` (needs steps 3-4).

### Scorer design (what sim94 computes; full text in its docstring)
- One parallel forward per (option, trace). The quantized layer's attention uses keys and values from two sources
  (quantized, raw) with a per-query selection mask, reproducing the decode cache:
  - prompt queries see raw K / V;
  - a decode query at position p sees K quantized for positions j < (p // 128) * 128 and V quantized for j < p - 128;
  - sink, ThinK keep masks (from the prompt only, only when the prompt has n > 128 tokens), the post-mask on the
    prefill-quantized K region and the rotated fake_quant follow engine93sp's fake-rule docstring.
  - Targets are g_0..g_{m-1}; g_0 comes from the raw prefill logit, as in the engines.
- Layer-major evaluation: layers < l are unchanged for an option of layer l, so each trace's fp16 input to layer l is
  kept. Each option runs layers l..35 (results identical to a full forward).
- Option space: W 36 x 7 linears x {2, 3, 4} = 756. K and V: 36 x 8 (bits, group) [(2,32), (2,64), (2,128), (3,32), (3,64),
  (3,128), (4,128), (8,128)] x 5 prune {0, 16, 32, 48, 64} = 1,440 each. Total 3,636 options x 48 traces.
- **Fact that limits the pruning options:** under the fake ThinK rule a mask exists only if the prompt has more than 128
  tokens. Only 11 of the 48 calibration prompts do (prompt lengths 47-340, median 74), and MATH-500's mean prompt is 94
  tokens. On the other 37 traces a prune option is bit-identical to prune 0. Its row is copied (`copied: true`), not
  recomputed, so the pruning scores rest on 11 traces.
- Cost estimate before timing: ≈ 89K (option, trace) forwards, each about half a forward on average. The timing in
  check.json replaces this estimate at the budget gate.

### Problems / open points for the PI
1. Step 4 "old knapsack / grid code from experiments/E-0089/code": E-0089's code does not run a knapsack or a grid. picks89.py
   loads the stored knapsack finals (`save/awq_table/2611101700_..._finals/archs.csv`, idx 7) and the stored grid row 344
   (E-0023). The prereg's arms 2 / 3 need the old objective re-run on this space at the new tiers. That means the
   E-0022 / E-0062 knapsack code and its per-component cost inputs, and the E-0023 grid (search_tf5 tests/, e.g.
   dp_stage1.py, dbs_search.py). I have not read them yet. This is the next call's first task after the tiers.
2. The revision's K / V widths {2, 3, 4, 8} add (8, 128) to the E-0089 frame (`tests/rloop/e0013_frame.KV_BITS_GS` has no
   8). The scorer scores it. Whether the old knapsack / grid can choose it depends on their code (point 1).
3. The production decode engine for the check is engine93x (fp / fake), not engine93sp. engine93sp's packed widths (2 / 3 /
   4 / 8) cannot hold FP16 layers, so a one-component config cannot run on it. engine93sp reproduces the same fake rule
   (E-0093 step 10 acceptance).

## Calls
- 2026-12-10 · exec_p1 (E-0094): see the p1 sections below.
- 2026-12-10 · exec_1 (E-0094): wrote `code/{sim94,calib94,check94,score94,cputest94}.py` and `code/lane94c.sh`; ran
  cputest94 on CPU (PASS); launched lanes E-0094-s12main (main) and E-0094-s2score1 (score); files:
  `results/smoke/{smoke.md,cputest94.log}`, `results/logs/E-0094-s12main.log`, `results/logs/E-0094-s2score1.log`,
  `jobs.jsonl`, `report.md`. Nothing outside experiments/E-0094 changed. GPU-h: 0.
  Code hash d904629a68a9f1a1a63a90171d3415b0bc75f60279ec5496c3b637152cb6565e.
- 2026-12-10 · exec_2 (E-0094): diagnosed the failed check; wrote `code/{sim94b,check94b,score94b,diag94b}.py`, `code/lane94d.sh`;
  ran lanes E-0094-x2main (GPU 0) / E-0094-x2score (GPU 2, unused); files: `results/smoke/{check_b_smoke,check_b,score_b}/`,
  `results/smoke/smoke.md` (exec_2 section), `results/logs/E-0094-x2{main,score}.log`, `jobs.jsonl`, `report.md`. Nothing outside
  experiments/E-0094 changed. GPU-h 0.39. Code hash 0641bda6cfd8ef89f0bcf8764f391caaf3d6824ecb20cf144697d74ed5e9f2e2.

## Breakdown and outputs
None yet. The calibration traces and check rows land in results/calib and results/smoke/check.

## Deviations from the prereg
- Exactness-check reference = engine93x decode (fp / fake restricted to one component), not engine93sp (problem 3).
- ThinK options on traces with prompt ≤ 128 tokens are copied from prune 0 (bit-identical by the rule), not recomputed.
  (exec_2: void. Under Q-032's deferred masks every trace is pruned; score94b recomputes every option.)
- exec_2: scorer and check follow the engine93sp3 fake rule (fake93k3: rule (a), deferred masks), per decisions Q-031 / Q-032.
- exec_2: exactness check evaluated at m = 4,096 tokens per trace (exec_1: 400). 2 of its 4 traces have prompts < 128 tokens,
  and K L22 is p16 instead of p0.
- exec_2: registered check infeasible as written (exec_2 §4); options A / B await the PI.

## Cleanup
exec_2: nothing deleted. All exec_2 outputs are cited: check_b_smoke, check_b (incl. check_tokens.npz, 0.4 MB), score_b, logs.
Both lanes ended and their GPU locks were released. No background process is left. The scratch draft of this section is in the
session scratchpad, outside the project.
exec_1: Nothing deleted. No temporary files were created outside results/. Left on purpose: the two waiting lanes (pids in
jobs.jsonl) and their logs; results/smoke/cputest94.log (cited in smoke.md).

---
# p1 (pre-lock probe, exec_p1) — kept as written
## Milestones
- [x] CPU items 1-3 (`code/cpu94.py`, `results/probes/p1_cpu.{json,md}`, `results/calib_candidates.json`)
- [x] GPU items 4-6: job `E-0094-p1gpu` (stage C's W-switch timing failed: ev.awq_tm.master had been freed; the rest ran) →
  `results/probes/p1_gpu.md`; numbers copied into the prereg's "p1 numbers".

## CPU findings (formula)
- P = 832 (max MATH-500 prompt 814, mean 94.2); reservation 17,216 tokens. 48 calibration candidates (MATH train, levels 3-5, pool 5,586, seed 94094): 0 text overlap with MATH-500; levels 14 / 11 / 23.
- Bytes per layer at 17,216 tokens: W2 / W3 / W4 = 54.3 / 78.4 / 102.5 MB; K or V per sequence at 2 / 3 / 4 / 8 bits = 5.20 / 7.38 / 9.57 / 18.32 MB. Constant 2.33 GiB.
- The weights resident in the engine are a dense bf16 fake-quant copy; peak - weights - formula KV is therefore reported as overhead(B) and the deployed peak = formula + overhead(B) (final94.py).
