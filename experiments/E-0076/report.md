status: done        # running | smoke_pending | ready | done | failed | infeasible | blocked

# Report E-0076

**Non-thinking (endpoint 1) is done for all five arms and both W2 g32 fallbacks. The four launch_1 issues are fixed. Thinking is not launched; it needs the PI's check of the new code.**
- Gate (nothink greedy >= 0.70): **w3-ar 0.840, w3-awqclip 0.823 and w3-awqgptq 0.750 pass.** Every W2 arm fails: w2-awqclip 0.000, w2-ar 0.133, w2-awqclip-g32 0.183, w2-ar-g32 0.167.
- Use-rule on nothink greedy (within 0.05 of W4 = 0.867): w3-ar -0.027 and w3-awqclip -0.043 are within; w3-awqgptq -0.117 is not. Both 95% intervals extend past -0.05 (to -0.067 and -0.090).
- **Sampled non-thinking differs:** against W4's 0.867, w3-ar is 0.800 (-0.067) and w3-awqclip 0.767 (-0.100), both intervals below 0. The registered rule does not use this endpoint.
- Nothing is running.

To continue: check the code, then `bash code/launch.sh`. It starts w3-awqgptq on GPU 0, w3-awqclip on GPU 4 and w3-ar on GPU 5.

Cost: 3.15 GPU-h so far, 0.24 of it this call's smoke and sanity jobs (cap 1). Thinking estimate 7-9 GPU-h for 3 arms (E-0068: a4 2.4 h, W3 a6 3.0 h; peak memory about 40 GiB). Cap 24.
Code hash (same as the smoke): ca5592f573d9fe0d353e96258d810d4c56aa05642bb3b7351e80a7683f576cbe

## Fix round (launch_1.md)
| issue | fix | evidence |
|---|---|---|
| 1. gate / launch skip missing arms | gate76.py requires both non-thinking files of all five arms and of every triggered g32 fallback, else exits nonzero. launch.sh then starts nothing; it also refuses an arm already launched or a GPU with over 1 GB in use | run before w2-ar-g32 finished: both refused and named its two missing files. Now the gate passes |
| 2. missing references, unmatched caps | finalize76.py requires every reference file and the registered items, split, mode, decoder and cap; otherwise it writes nothing | 14 of 14 tests pass (results/smoke/selftest.txt). Smoke redone at one thinking cap, 2048 |
| 3. arms not identified | the finalizer compares each run's logged KV / state config and weight fingerprint with the registered ones | next section; all five arms now have smoke rows |
| 4. per-type errors can vanish | sanity76.py rerun on all six sets; the finalizer requires its file, with 10 linear types and 200 linears per set | results/sanity.json; fingerprints match the non-thinking runs |

launch.sh still starts only thinking. The first stage has already run, so it checks that stage instead of rerunning it.

### Proof of the registered configurations
**AutoRound: 200 iterations, 128 x 2048 samples**
- Iterations, from the logs: auto-round prints the best iteration of each block. In all three runs the 32 blocks range from 161 to 199, so tuning reached the last of 200 iterations (0-199). The 2-iteration dry run logged only 0.
  - `results/logs/E-0076-quant-w3-ar.log:30`: "quantized 6/8 layers in the block, loss iter 0: 8.829e-04 -> iter 199: 4.643e-04"
  - `results/logs/E-0076-quant-w2-ar.log:30`: "quantized 6/8 layers in the block, loss iter 0: 3.818e-03 -> iter 199: 1.603e-03"
- **Samples: the logs do not print this number.** They show only "Split into 497 blocks" (line 6 of the w3-ar log). The proof is code/ar76.py: it asserts the calibration tensor is 128 x 2048 before tuning, and its defaults are 200 / 128 / 2048. The launch commands in jobs.jsonl override none of them, ar76.py was last changed before the launches (22:09 against 22:11), and results/qweights/{w3-ar,w2-ar,w2-ar-g32}.json record iters 200, nsamples 128, seqlen 2048.
- Loaded weights: the fingerprint in each run's info.json equals the saved file's (w3-ar 284cbfe5c478ae11, w2-ar 9dc60a3416487577, w2-ar-g32 c4af7592af0fc9f3).

**w3-awqgptq: E-0068 a6 weights under a4's KV4 + PACE48**
- `results/logs/E-0076-nothink-w3-awqgptq.log`, the config line after the greedy batches: "arm_spec": {"w": 3, "kv": "kivi", "kvb": 4, "state": "pace48"}, "weights": {"key": "awqgptq3", "n_linears": 200, "sha16_first16MiB": "26c6bd2e820802c7", "relerr_frob": 0.26460276173832264}, "pace_report": {"method": "HeadMix(PACE-4/8)", ...}
- a6's own run logged the same weights: fingerprint 26c6bd2e820802c7 and relerr_frob 0.26460276173832264.
- a4's run logged the same KV / state config (kivi, 4, pace48) and an identical pace_report.

## Milestones
- [x] code written: code/ (awqclip76.py, ar76.py, arms76.py, gsm76.py, sanity76.py, gate76.py, finalize76.py, cells76.py, selftest76.py and the .sh lanes); other modules imported from E-0068/code
- [x] weights: w3/w2-awqclip, w3/w2-ar, w2-awqclip-g32, w2-ar-g32
- [x] sanity (results/sanity.json) and smoke (results/smoke/smoke.md): pass. score.py: lock_ok true; its one problem is "no predictions block" (measurement prereg)
- [x] non-thinking, 300 items per arm, including w2-ar-g32
- [x] launch_1 fix round: code, smoke, sanity on all sets
- [ ] thinking launched (after the PI's check)
- [ ] done: code/finalize.sh, then score.py

## Against published work
<!-- PI, at close -->

## Calls
- 2026-12-09 · exec_1: built the quantizers and weights, ran sanity, smoke and non-thinking, handed over thinking. Changed: experiments/E-0076/{code, results, jobs.jsonl, report.md}. Outside it: /SSD/huggingface/actquant_E-0076 (weights), /SSD/actquant_rloop/venvs/e76ar (auto-round 0.17.0 and py-cpuinfo, on the system torch 2.11 / transformers 5.26), process/helpers.txt and process/helpers/E-0076-ar-g{5,7}.log (kit.sh bg).
- 2026-12-09 · exec_2: fixed the launch_1 issues, reran the smoke on all five arms and sanity on all six sets. Changed, all in experiments/E-0076: code/{cells76.py, selftest76.py, smoke.sh} (new), code/{gate76.py, launch.sh, finalize76.py, finalize.sh, sanity76.py}, results/smoke/, results/sanity.json, jobs.jsonl, report.md. The quantizers and gsm76.py are unchanged.

## Breakdown and outputs
bf16 = E-0068 a0 and w4 = E-0068 a4, reused rows. All other arms use KV4 + PACE48 like a4. Full tables: results/interim/tables.md (without w2-ar-g32, which finished later); quoted outputs: results/interim/examples.md.

### Non-thinking 1K, 300 items
| arm | greedy acc (cap; loop) | sample acc (cap; loop) | greedy failures: wrong / cap / no number | margin median, greedy / sample |
|---|---|---|---|---|
| bf16 | 0.897 (0.033; 0) | 0.887 (0.043; 0) | 21 / 10 / 0 | 11.75 / 11.50 |
| w4 | 0.867 (0.070; 0) | 0.867 (0.073; 0) | 19 / 21 / 0 | 10.88 / 10.50 |
| w3-ar | 0.840 (0.080; 0.010) | 0.800 (0.107; 0.010) | 24 / 24 / 0 | 9.12 / 8.62 |
| w3-awqclip | 0.823 (0.047; 0) | 0.767 (0.123; 0) | 39 / 14 / 0 | 7.44 / 6.75 |
| w3-awqgptq | 0.750 (0.167; 0.013) | 0.557 (0.370; 0.010) | 25 / 50 / 0 | 6.50 / 5.31 |
| w2-awqclip-g32 | 0.183 (0.453; 0.440) | 0.063 (0.493; 0.437) | 109 / 136 / 0 | 4.56 / 4.00 |
| w2-ar-g32 | 0.167 (0.750; 0.710) | 0.297 (0.403; 0.183) | 25 / 225 / 0 | 7.62 / 5.25 |
| w2-ar | 0.133 (0.537; 0.623) | 0.073 (0.237; 0.213) | 86 / 161 / 13 | 5.00 / 3.50 |
| w2-awqclip | 0.000 (0.997; 0.980) | 0.000 (0.950; 0.847) | 1 / 299 / 0 | 5.47 / 4.75 |

### Paired accuracy gaps (95% bootstrap CI; arm-only / ref-only correct)
| arm | ref | greedy | sample |
|---|---|---|---|
| w3-ar | w4 | -0.027 [-0.067, +0.010] 13/21 | -0.067 [-0.110, -0.027] 11/31 |
| w3-awqclip | w4 | -0.043 [-0.090, 0.000] 16/29 | -0.100 [-0.150, -0.050] 15/45 |
| w3-awqgptq | w4 | -0.117 [-0.167, -0.070] 11/46 | -0.310 [-0.370, -0.257] 5/98 |
| w3-ar | w3-awqgptq | +0.090 [+0.043, +0.137] 42/15 | +0.243 [+0.190, +0.300] 81/8 |
| w3-awqclip | w3-awqgptq | +0.073 [+0.023, +0.123] 41/19 | +0.210 [+0.150, +0.273] 86/23 |
| w2-ar | w4 | -0.733 [-0.787, -0.683] 2/222 | -0.793 [-0.840, -0.747] 2/240 |
| w2-awqclip | w4 | -0.867 [-0.903, -0.827] 0/260 | -0.867 [-0.903, -0.830] 0/260 |
| w2-awqclip-g32 | w4 | -0.683 [-0.737, -0.633] 2/207 | -0.803 [-0.847, -0.760] 0/241 |
| w2-ar-g32 | w4 | -0.700 [-0.753, -0.647] 1/211 | -0.570 [-0.630, -0.513] 2/173 |

### Weights (endpoint 3)
Bytes are packed-equivalent: codes plus fp16 scale and fp16 zero per group; everything else BF16. Output error is measured on BF16-model inputs shared by all sets (32 x 2048 calibration tokens), averaged over the 200 linears.

| set | GiB | quantization s | rel output error | rel Frobenius | NLL, wikitext 8 x 2048 |
|---|---|---|---|---|---|
| bf16 | 7.834 | - | - | - | 2.103 |
| w4 | 2.957 | 334 | 0.0038 | 0.124 | 2.107 |
| w3-awqgptq | 2.542 | 340 | 0.0177 | 0.265 | 2.264 |
| w3-awqclip | 2.542 | 404 | 0.0223 | 0.199 | 2.285 |
| w3-ar | 2.542 | 1337 | 0.0277 | 0.210 | 2.236 |
| w2-awqclip-g32 | 2.438 | 446 | 0.0709 | 0.349 | 2.928 |
| w2-ar-g32 | 2.438 | 1349 | 0.0969 | 0.392 | 2.574 |
| w2-awqclip | 2.127 | 404 | 0.0922 | 0.391 | 3.368 |
| w2-ar | 2.127 | 1332 | 0.1378 | 0.461 | 2.834 |

Per-linear output error does not order the W3 arms by accuracy: w3-awqgptq has the lowest error and the lowest accuracy. NLL does not either (w3-awqclip has the highest W3 NLL).

Relative output error by linear type (w4 / w3-awqgptq / w3-awqclip / w3-ar / w2-awqclip / w2-ar; g32 sets in results/sanity.json):
- GDN: in_proj_qkv .002/.010/.014/.021/.059/.118; in_proj_z .001/.006/.009/.011/.042/.053; out_proj .007/.032/.034/.044/.134/.228
- MLP: gate .002/.010/.013/.013/.057/.066; up .005/.024/.027/.032/.111/.146; down .006/.027/.032/.038/.126/.165
- attention: q .001/.004/.007/.011/.036/.095; k .003/.014/.024/.034/.099/.176; v .004/.017/.023/.028/.092/.130; o .005/.023/.046/.060/.197/.337

Clipping, fraction of groups that end at the strongest clip the grid allows (0.55 of the range): w2-awqclip 0.28, w2-awqclip-g32 0.06, w3-awqclip 0.01. At W2 g128 the standard grid is therefore often the limit.

### Examples (greedy; a win and a loss against w4)
- w3-ar win, idx 365, gold 18: "...There are 18 kids in the park. \boxed{18}", 193 tokens, margin 9.62. w4 hit the cap re-reading the question (margin 5.12).
- w3-ar loss, idx 8, gold 45: hit the cap at "Let's re-analyze the timeline based on the specific wording" (margin 5.25). w4: 45 in 796 tokens.
- w3-awqclip win, idx 37, gold 2: "...The math checks out. \boxed{2}", 398 tokens. w4 hit the cap.
- w3-awqclip loss, idx 102, gold 26: "20 + 4 = 24", a wrong weekend count (margin 5.62). w4: 26.
- w3-awqgptq win, idx 89, gold 24: 535 tokens. w4: 18. Loss, idx 116, gold 42: loops on "Wait, the prompt says..." to the cap.
- w2-awqclip loss, idx 8: repeats "Distance = Speed x Time" to the cap. It has no win.
- w2-ar win, idx 89, gold 24: "The total cost is $24. <think>", 181 tokens. Loss, idx 8: blank lines to the cap.
- w2-awqclip-g32 win, idx 365, gold 18: 182 tokens. Loss, idx 8: repeats "Total distance = 180 + 120 = 200" to the cap.
- w2-ar-g32 win, idx 365, gold 18: "The total number of kids in the park is **18**. \boxed{18}", 156 tokens, margin 5.38. Loss, idx 8, gold 45: "30 minutes x 30 mph = 10 minutes x ..." to the cap (margin 7.12).

## Deviations from the prereg
None in arms, items, seeds or thresholds. Choices the prereg leaves open:
1. Clipping is applied to all 200 linears. Released AWQ skips q and k projections; the prereg names no exemption.
2. AutoRound settings beyond the registered ones are package defaults (batch 8, min-max tuning on). AutoRound's own loader mistook the checkpoint for a vision model, so ar76.py forces its text path.
3. AutoRound passes blocks a 2-D mask that the attention layers reject; ar76.py drops it. It was zero on at most the last token of a sequence, and the blocks are causal.
4. The GDN kernel is kept out of autocast (fp32) during AutoRound tuning.
5. The w3-awqgptq cell here is KV4 + PACE48. E-0068's a6 (S8EF) scored 0.733 greedy and 0.590 sample.

## Problems / what a fix round needs
- finalize76.py's thinking tables and examples have only run on the 2-item smoke. On the full data it refuses for now, because the thinking files do not exist.

## Cleanup
- Deleted: scratchpad dry-run weights (about 8 GB: 0.9 GB of 4-layer AWQ, 7.1 GB of 2-iteration AutoRound) and the auto-round wheel.
- Kept: /SSD/huggingface/actquant_E-0076/qweights, 7.1 GB for each of 6 sets. Thinking needs the two w3-* sets here; the four w2-* sets failed the gate and can go at close (28 GB).
- Kept: /SSD/actquant_rloop/venvs/e76ar (no job uses it now; it is what reruns ar76.py, removable at close); results/interim/ (cited above); results/smoke/.
- exec_2 deleted: exec_1's smoke rows and sanity_awq.json (replaced; copies remain in calls/launch_1/) and its scratch test folder. No process of this experiment is running.
- PI 23:58: W2 weight sets (w2-ar, w2-ar-g32, w2-awqclip, w2-awqclip-g32) deleted after their non-thinking results and sanity76 entries were recorded (disk 98%; regenerable by code/quant76).

## Result (PI, 2026-12-10 02:02 UTC; results/tables.md; audit_1 pending)
Use rule (within .05 of W4 on non-thinking greedy AND thinking 16K): NO W3 or W2 arm stays on the menu -> W4 only.
- Thinking 16K (W4 .807): W3 AWQ-clip .740 (-.067 [-.107, -.027]), W3 AutoRound .463 (-.343 [-.400, -.290]), W3 AWQ+GPTQ
  .237 (-.570 [-.627, -.517]). Failures are open thinking at the cap.
- The quantizer ranking reverses with generation length: non-thinking greedy AutoRound .840 > clip .823 > GPTQ .750;
  thinking clip .740 > AutoRound .463 > GPTQ .237.
- Post hoc, across experiments (not registered): the same W3 AWQ+GPTQ weights score .403 with S8EF (E-0068 a6) and .237
  with PACE48 here, paired -.167 [-.233, -.103] (27 / 77), while at W4 the two state codecs tie (.803 / .807). PACE's
  masks were calibrated on the W4 model.
- Correction (PI, 2026-12-10 02:04 UTC): PACE was calibrated on each loaded W3 build (code/gsm76.py:48), not on W4; the stale-calibration explanation of the post hoc gap does not apply.
