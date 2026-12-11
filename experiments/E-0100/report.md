status: running        # exec_1 probe: pilot jobs E-0100-pilot-R/K/S (Slurm 1754201-3) still running when written

# Report E-0100

## exec_1
Pre-lock probe, no full run. RTXPro6000, sdpa, W4 packed (wcheck 0 differences), code hash bf62718b72e693e2.

### 1. Eligible units (fp length >= t + 512, of 48)
| t | 2K | 8K | 16K |
|---|---|---|---|
| traces | 45 | 33 | 23 |

The registered "48 traces per t" is not available at any t (8K and 16K especially).

### 2. Bytes freed per sequence (layout = allocator)
- (a) KV4 -> KV2 on the oldest n tokens: **4,096 B x n** (n = 1,024: 4,194,304; 2,048: 8,388,608; 8,192: 33,554,432; 16,384: 67,108,864). Only codes shrink. The two bf16 scales per 32 values (44.0 MB at Tcap 21,504) and the bf16 ring (2.1 MB) do not change.
- (b) state fp32 -> GGA@44: fp32 2,097,152 B per layer; packed 210176-480256 B per layer (layer-dependent); saving 1616896-1886976 B per layer; **all 24 layers 42865664 B** (42.9 MB; matches the prereg's 42.8).
- (c) fp32 -> bf16: 1,048,576 B per layer, 25,165,824 B for 24.
- Allocator caveat: these are freed because the probe builds the slice in the post-switch layout. E-0098's arena engine preallocates each slot at its largest stage, so there a mid-trace demotion frees 0 allocator bytes. A deployed policy needs a pool that can return the bytes. Decode also needs a transient fp32 copy of one state layer (not in the held bytes).

### 3. Realizable byte match
| t | PI rule: B_t, S layers / bytes, K bytes | gap | probe's arms: S layers (indices) / bytes, K n2 / bytes | gap |
|---|---|---|---|---|
| 2K | 8,388,608; 5 / 8,882,944; 8,388,608 | **5.9% (fails 5%)** | 4 (3,9,15,21) / 7,143,680; 1,760 / 7,208,960 | 0.9% |
| 8K | 33,554,432; 19 / 33,950,464; 33,554,432 | 1.2% | 18 / 32,121,856; 7,840 / 32,112,640 | 0.03% |
| 16K | 42,865,664; 24 / 42,865,664; 10,496 tok / 42,991,616 | 0.3% | 24 / 42,865,664; 10,464 / 42,860,544 | 0.01% |

Layer rule: indices floor((j + 0.5) x 24 / k). Probe's rule: take the PI's k unless its bytes exceed what KV older than t can free (then k - 1), and match K's n2 to S's bytes. It is buildable and was run. The PI rule as written is buildable at 8K and 16K but misses 5% at 2K (one layer is about 21% of B_2K). Allocator-measured at 2K: see results/smoke/smoke.md.
Note: S_t changes composition with t (4 layers at 2K, 24 at 16K), and K_t demotes 86% / 96% / 64% of the prefix at 2K / 8K / 16K. d(t) across t therefore compares different byte amounts and different layer sets, not only different lengths.

### 4. Sanity: PASS (results/smoke/smoke.md)
Same-format switch is bitwise equal to R on 4 traces x 8 samples (384 steps); stored KV2 and GGA values equal the codec reference; K and S differ from R.

### 5-6. Pilot (12 traces x 8 samples, t = 2K and 16K, R / K / S, 4,096 tokens)
Filled by code/analyze100.py at the end of each pilot job (also results/pilot_summary.md). The block is complete only when it says 576 continuations with all 3 arms. If it is empty or partial after all three jobs have an end line in jobs.jsonl, run analyze100.py in the tf5 container.
Agreement = both think-closed with equivalent boxed answers (or both none), or both not closed within the cap. Half-widths use the trace SD of the 8-sample mean d = disagree_S - disagree_K. 8K was not piloted.

<!-- pilot:begin -->
Continuations with all 3 arms: 192 (planned 576); incomplete: 0.

**t = 2048** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.115, S 0.094; d = S - K mean -0.021, trace SD 0.049
- implied 95% half-width at eligible n = 45: 0.014 unadjusted, 0.017 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.022
- per trace (level, ref tokens left, K, S): 133 (L5, 2184, 0.38, 0.25); 2925 (L5, 3330, 0.75, 0.75); 4385 (L5, 7400, 0.00, 0.00); 6559 (L4, 1147, 0.25, 0.12); 1833 (L3, 11654, 0.00, 0.00); 3447 (L5, 15035, 0.00, 0.00); 2558 (L5, 16512, 0.00, 0.00); 3871 (L3, 19005, 0.00, 0.00); 5345 (L5, 20411, 0.00, 0.00); 4075 (L4, 29353, 0.00, 0.00); 3070 (L5, 30974, 0.00, 0.00); 5568 (L4, 28002, 0.00, 0.00)
- R: think closed within cap 0.156, correct 0.115, mean tokens 3876, types {'cap_open_think': 81, 'cap_after_think': 4, 'correct': 11}
- K: think closed within cap 0.135, correct 0.115, mean tokens 3849, types {'correct': 11, 'cap_open_think': 83, 'cap_after_think': 2}; diverged 96/96, first-divergence step median 26 (q25 14, q75 50), top-2 margin there median arm 0.72 / R 0.75, entropy 1.51
- S: think closed within cap 0.115, correct 0.104, mean tokens 3887, types {'cap_after_think': 1, 'cap_open_think': 85, 'correct': 10}; diverged 96/96, first-divergence step median 42 (q25 24, q75 92), top-2 margin there median arm 0.81 / R 0.88, entropy 1.60
- by level: Level 3: n 16, K 0.000, S 0.000; Level 4: n 24, K 0.083, S 0.042; Level 5: n 56, K 0.161, S 0.143
- by ref tokens left: <=4096: n 24, K 0.458, S 0.375; >4096: n 72, K 0.000, S 0.000
- by R closed: False: n 81, K 0.037, S 0.025; True: n 15, K 0.533, S 0.467
- example K agrees: mathtrain|2925 sample 4: R answer `26` (correct, 2763 tok), K `26` (correct, 2395 tok), first divergence 36, margin 0.38
- example K disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), K `None` (cap_open_think, 4096 tok), first divergence 50, margin 1.50
- example S agrees: mathtrain|2925 sample 2: R answer `26` (correct, 2386 tok), S `26` (correct, 2508 tok), first divergence 63, margin 3.12
- example S disagrees: mathtrain|133 sample 5: R answer `None` (cap_after_think, 4096 tok), S `None` (cap_open_think, 4096 tok), first divergence 50, margin 2.00

**t = 16384** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.135, S 0.115; d = S - K mean -0.021, trace SD 0.129
- implied 95% half-width at eligible n = 23: 0.053 unadjusted, 0.064 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.080
- per trace (level, ref tokens left, K, S): 3447 (L5, 699, 0.00, 0.00); 4002 (L4, 1403, 0.38, 0.38); 5075 (L5, 2219, 0.50, 0.12); 2631 (L5, 4363, 0.00, 0.12); 4738 (L4, 5692, 0.00, 0.00); 6791 (L5, 1870, 0.25, 0.38); 5277 (L5, 11646, 0.00, 0.00); 7068 (L3, 5538, 0.50, 0.38); 3016 (L5, 16586, 0.00, 0.00); 3370 (L3, 16551, 0.00, 0.00); 5508 (L5, 13620, 0.00, 0.00); 5902 (L5, 16594, 0.00, 0.00)
- R: think closed within cap 0.240, correct 0.115, mean tokens 3614, types {'wrong_answer': 8, 'correct': 11, 'cap_after_think': 4, 'cap_open_think': 73}
- K: think closed within cap 0.250, correct 0.115, mean tokens 3613, types {'wrong_answer': 8, 'cap_after_think': 5, 'correct': 11, 'cap_open_think': 72}; diverged 96/96, first-divergence step median 36 (q25 18, q75 67), top-2 margin there median arm 0.62 / R 0.62, entropy 1.42
- S: think closed within cap 0.198, correct 0.104, mean tokens 3681, types {'wrong_answer': 7, 'cap_after_think': 2, 'correct': 10, 'cap_open_think': 77}; diverged 96/96, first-divergence step median 26 (q25 16, q75 42), top-2 margin there median arm 0.88 / R 0.75, entropy 1.28
- by level: Level 3: n 16, K 0.250, S 0.188; Level 4: n 16, K 0.188, S 0.188; Level 5: n 64, K 0.094, S 0.078
- by ref tokens left: <=4096: n 32, K 0.281, S 0.219; >4096: n 64, K 0.062, S 0.062
- by R closed: False: n 73, K 0.082, S 0.041; True: n 23, K 0.304, S 0.348
- example K agrees: mathtrain|3447 sample 0: R answer `x \ge 8` (wrong_answer, 711 tok), K `x \ge 8` (wrong_answer, 675 tok), first divergence 30, margin 0.75
- example K disagrees: mathtrain|4002 sample 0: R answer `\frac{80}{9}` (correct, 1579 tok), K `None` (cap_after_think, 4096 tok), first divergence 41, margin 0.00
- example S agrees: mathtrain|3447 sample 0: R answer `x \ge 8` (wrong_answer, 711 tok), S `x \ge 8` (wrong_answer, 899 tok), first divergence 25, margin 1.25
- example S disagrees: mathtrain|4002 sample 2: R answer `\frac{80}{9}` (correct, 1667 tok), S `None` (cap_open_think, 4096 tok), first divergence 14, margin 0.25

**Cost** (RTXPro6000, one 32-row slice at a time)
- K t=2048: 6.2 GPU-s per continuation (48 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- K t=16384: 6.2 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 220.7 MiB
- R t=2048: 6.1 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- R t=16384: 6.3 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 261.6 MiB
- R2 t=2048: 6.1 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 122.6 MiB
- R2 t=16384: 6.2 GPU-s per continuation (47 ms/step, mean steps 4096), held cache bytes per seq 261.6 MiB
- S t=2048: 8.2 GPU-s per continuation (64 ms/step, mean steps 4096), held cache bytes per seq 115.8 MiB
- S t=16384: 19.0 GPU-s per continuation (147 ms/step, mean steps 4096), held cache bytes per seq 220.7 MiB
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 7.2 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 13.3 GPU-h
<!-- pilot:end -->

Preliminary cost from the sanity run (384 steps, t = 2K): 41 ms per 32-row step for R and K, 62 ms for S with 4 layers, i.e. about 5-8 GPU-s per 4,096-token continuation. S with 24 layers will be slower; the pilot block gives measured values and the full-design cost.

## Calls
- 2026-12-11/12 exec_1: wrote code/{probe100.py, analyze100.py, slurm100.sbatch, sjob.sh}, results/, jobs.jsonl, report.md. Ran sanity (1754185, done), an analysis check on the first slice (CPU 1754224, done) and launched 3 pilot jobs (still running; expected to end within about 40 minutes of this call's end, not verified). No file outside experiments/E-0100 changed; E-0098 files were imported or copied, not edited.

## Deviations from the prereg
- Prefix is a batch-1 prefill of the fp trace's first t tokens (exact KV, chunk state kernel), then packed to KV4. It is not decoded token by token in R's format. Shared by all arms.
- Softmax / split length is Tcap(t) = t + 4,096 + 64 rounded up to 1,024, not E-0098's fixed 34,816. Same across arms.
- B = 32 (one slice): the hybrid driver steps 32-slot slices one after another, so more slices add memory, not throughput.
- K demotes the oldest n2 tokens only (new tokens stay KV4), as in this call's brief; S rounds the selected layers at the switch and after every token.
- Pilot traces: 12 evenly spaced among the eligible ones at each t (the 2K and 16K sets differ).
- Slurm RTXPro6000 per this call (prereg Where says gs15 first). Arms ran in separate jobs on the same GPU type.

## Problems / what a lock round needs
- Eligible n is 45 / 33 / 23, not 48.
- The 2K byte rule needs the change in section 3.
- Scorer blind spot: "both unfinished = agree". In the first 2K slice (4 traces, partial), R closed thinking within the cap in only 15 of 32 continuations. The one trace with > 4,096 reference tokens left scored 0 disagreement for both K and S, although all its continuations diverged in tokens. A lock round should decide how unfinished pairs count, or restrict units by distance to the reference's end. The pilot block breaks this down ("by R closed", "by ref tokens left").
- The first-slice SD (0.07 from 4 traces) is not a usable precision estimate; use the 12-trace values once the block is complete.
- Brief file: its generic rules name experiments/E-0086 (I wrote to E-0100, as the call section says). Its directives block also contains a stray "E-0100 exec_4 (SealKV fix)" paragraph, which I did not act on.
- No launch.sh / finalize.sh and no score.py smoke (probe only).

## Cleanup
Nothing temporary created. Kept: code/, results/ (smoke, logs, pilot), jobs.jsonl; the three running jobs use code/.
- PI 12-12 00:1x: added arm R2 (= R format, seed offset 7919) to probe100.py and launched E-0100-pilot-R2: the noise floor (R vs R at another seed) the agreement metric needs; analyze100.py does not read R2 yet.
- PI 12-12 00:3x (sampled pilot read, string-equal answers for R2): disagreement with R at t 2K / 16K: K .115 / .135,
  S .094 / .115, R2 (seed noise) .146 / .177; K - R2 -.031 +- .044, S - R2 -.052 +- .064 (2K). Both demotions are below
  the seed-noise floor of this outcome: exec_2 moves to greedy, run-to-completion correctness.
