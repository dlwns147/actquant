status: running        # exec_1: steps 1-2 run as detached lanes waiting for an empty GPU (E-0094-s12main, E-0094-s2score1); steps 3-5 not started (step 3 waits for E-0093 step 10, still running)

# Report E-0094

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

## Breakdown and outputs
None yet. The calibration traces and check rows land in results/calib and results/smoke/check.

## Deviations from the prereg
- Exactness-check reference = engine93x decode (fp / fake restricted to one component), not engine93sp (problem 3).
- ThinK options on traces with prompt ≤ 128 tokens are copied from prune 0 (bit-identical by the rule), not recomputed.

## Cleanup
Nothing deleted. No temporary files were created outside results/. Left on purpose: the two waiting lanes (pids in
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
