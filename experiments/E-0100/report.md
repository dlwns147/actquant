status: running        # exec_3: revision-3 arms R / K / S / Sb launched (8 Slurm jobs, 12-12); see "## exec_3"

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

(The sampled-pilot block moved to the marked block under "## exec_2".)

Preliminary cost from the sanity run (384 steps, t = 2K): 41 ms per 32-row step for R and K, 62 ms for S with 4 layers, i.e. about 5-8 GPU-s per 4,096-token continuation. S with 24 layers will be slower; the pilot block gives measured values and the full-design cost.

## exec_2
Pre-lock probe round 2: greedy, run to completion. No full run. **No greedy result exists yet**: this call ends with the three
jobs running (code hash at launch bfa70783eb4e5813, sdpa, W4 packed, Slurm RTXPro6000).

**Jobs** (each runs t = 2K, then 16K, then 8K): E-0100-greedy-R (1754570, n99), -K (1754571, n99), -S (1754572, n98).
About 7 minutes after submission all three were in the first 2K slice, with no errors. Projected worst case (every slice runs to the cap):
R and K about 1.5 h each, S about 2.7 h; about 5.7 GPU-h plus 0.07 for the sanity job (limit 6).

**Setup**
- argmax decoding, 1 continuation per trace (greedy samples would be copies), stop at <|im_end|> or 32,768 total tokens
  (prompt + prefix + continuation); Tmax 33,792 for every arm and t; byte doses as exec_1 (results/smoke/bytes.json).
- Units: 2K all 45, 16K all 23, **8K 32 of 33** (one slice; the longest-reference trace is left out to stay within 6 GPU-h).
- Rows are ordered by reference length, identically in every arm; B = 32 (one slice; unused rows are padding).
- Sanity PASS (results/smoke/smoke_greedy.md): greedy R repeats bitwise, same-format switch equals R, slot position changes
  nothing, GGA decode equals the reference. Checked on one node (n99); S runs on n98 (same GPU type and driver string
  expected), and R-vs-R equality across nodes was not tested.

**Reading the results**: each job runs analyze100.py when it ends, which refreshes the block below and
results/pilot_summary.md (greedy first, then the sampled pilot with R2). It is complete when "Rows per arm / t" shows 45 / 23 / 32
for all of R, K, S (its "/33" at 8K is the eligible count). Raw: results/greedy/. If all three jobs have end lines but the
block is stale: `bash code/sjob.sh E-0100-ana-greedy cpu "python /SSD/actquant_rloop/work/rloop/experiments/E-0100/code/analyze100.py"`.
Per-arm GPU-h in the block covers finished slices only (decode + prefill); job wall time is in jobs.jsonl.

**For the lock round**: greedy removes seed noise, but the design has no floor for how often an arbitrarily small
perturbation also changes the answer under greedy decoding. Disagreement with R alone therefore does not measure harm;
read it with the paired correctness difference and the two flip directions (R right -> arm wrong vs the reverse).

<!-- pilot:begin -->

## Greedy, run to completion (argmax; cap 32,768 total tokens; 1 continuation per trace; finished = <|im_end|> within the cap)
Rows per arm / t: K t2048: 45/45, K t8192: 32/33, K t16384: 23/23, R t2048: 45/45, R t8192: 32/33, R t16384: 23/23, S t2048: 45/45, S t8192: 32/33, S t16384: 23/23

**t = 2048** (45 of 45 eligible traces with R, K and S)
| arm | correct | finished | think closed | mean new tokens | agrees with R | failure types |
|---|---|---|---|---|---|---|
| R | 0.244 | 0.267 | 0.267 | 24708 | - | {'cap_open_think+loop': 27, 'correct': 11, 'cap_open_think': 6, 'wrong_answer': 1} |
| K | 0.178 | 0.178 | 0.178 | 26630 | 0.689 | {'correct': 8, 'cap_open_think+loop': 32, 'cap_open_think': 5} |
| S | 0.244 | 0.267 | 0.267 | 24356 | 0.778 | {'cap_open_think+loop': 28, 'correct': 11, 'cap_open_think': 5, 'wrong_answer': 1} |
- paired correct: K - R -0.067 [-0.222, +0.089], S - R +0.000 [-0.133, +0.133], S - K +0.067 [-0.067, +0.222]
- paired finished: K - R -0.089 [-0.244, +0.067], S - R +0.000 [-0.133, +0.133], S - K +0.089 [-0.067, +0.244]
- paired disagrees with R: S - K -0.089 [-0.244, +0.067]
- K first divergence from R: 45/45 diverge; step min 1, q25 9, median 43, q75 96, max 193; bins <32: 20, 32-255: 25, 256-1023: 0, >=1024: 0; at that step median top-2 margin R 0.125 / K 0.125, entropy R 1.41
- K correctness flips vs R: R right -> K wrong 8, R wrong -> K right 5, both right 3, both wrong 29
- S first divergence from R: 45/45 diverge; step min 3, q25 26, median 67, q75 104, max 400; bins <32: 16, 32-255: 26, 256-1023: 3, >=1024: 0; at that step median top-2 margin R 0.125 / S 0.125, entropy R 1.66
- S correctness flips vs R: R right -> S wrong 5, R wrong -> S right 5, both right 6, both wrong 29
- by level (correct R/K/S; agrees K/S; finished R/K/S): Level 3: n 8, 0.50/0.00/0.62; 0.50/0.62; 0.50/0.00/0.62; Level 4: n 10, 0.30/0.20/0.10; 0.90/0.80; 0.30/0.20/0.10; Level 5: n 27, 0.15/0.22/0.19; 0.67/0.81; 0.19/0.22/0.22
- by ref tokens left (correct R/K/S; agrees K/S; finished R/K/S): 4097-16384: n 18, 0.39/0.22/0.28; 0.44/0.67; 0.44/0.22/0.33; <=4096: n 8, 0.38/0.38/0.50; 0.75/0.88; 0.38/0.38/0.50; >16384: n 19, 0.05/0.05/0.11; 0.89/0.84; 0.05/0.05/0.11
- by R finished (correct R/K/S; agrees K/S; finished R/K/S): False: n 33, 0.00/0.15/0.15; 0.85/0.85; 0.00/0.15/0.15; True: n 12, 0.92/0.25/0.50; 0.25/0.58; 1.00/0.25/0.58
- by R correct (correct R/K/S; agrees K/S; finished R/K/S): False: n 34, 0.00/0.15/0.15; 0.82/0.85; 0.03/0.15/0.18; True: n 11, 1.00/0.27/0.55; 0.27/0.55; 1.00/0.27/0.55
- example K loss: mathtrain|1833: R `20` (correct, 12125 tok), K `None` (cap_open_think+loop, 30720 tok), first divergence 107, margin R 0.125 / K 0.375; K tail: "  The function is strictly monotonic.\n    So there are exactly two solutions.\n\n    So the sum is 20.\n\n    Wait, I should"
- example K win: mathtrain|1158: R `None` (cap_open_think+loop, 30720 tok), K `7 - 2\pi` (correct, 3381 tok), first divergence 100, margin R 0.125 / K 0.125; K tail: "2\\pi - 7) = -2\\pi + 7 = 7 - 2\\pi$.\n\n5.  **Final Result:**\n    The exact value is $7 - 2\\pi$.\n\n\\boxed{7 - 2\\pi}<|im_end|>"
- example K same outcome: mathtrain|133: R `15` (correct, 7092 tok), K `15` (correct, 3359 tok), first divergence 17, margin R 0.375 / K 0.000; K tail: "4(4) - 1 = 16 - 1 = 15$$\n$$x = 2(4) + 7 = 8 + 7 = 15$$\n\nThus, the value is 15.\n\n\\boxed{15}<|im_end|>"
- example S loss: mathtrain|1675: R `1` (correct, 2736 tok), S `None` (cap_open_think+loop, 30720 tok), first divergence 104, margin R 0.125 / S 0.000; S tail: "$?\n    Wait, what if the function was $g(x) = \\frac{2}{2+4x^2}$?\n    Wait, what if the function was $g(x) = \\frac{2}{2+4"
- example S win: mathtrain|1167: R `None` (cap_open_think+loop, 30720 tok), S `(-\infty, \infty)` (correct, 3507 tok), first divergence 92, margin R 0.125 / S 0.125; S tail: "The set of all real numbers is written in interval notation as $(-\\infty, \\infty)$.\n\n\\boxed{(-\\infty, \\infty)}<|im_end|>"
- example S same outcome: mathtrain|133: R `15` (correct, 7092 tok), S `15` (correct, 7747 tok), first divergence 35, margin R 0.000 / S 0.250; S tail: "_{old} = 4$$\n    Substituting back to find $x$:\n    $$x = 2(4) + 7 = 15$$\n\nThe value of $x$ is 15.\n\n\\boxed{15}<|im_end|>"

**t = 8192** (32 of 33 eligible traces with R, K and S)
| arm | correct | finished | think closed | mean new tokens | agrees with R | failure types |
|---|---|---|---|---|---|---|
| R | 0.188 | 0.188 | 0.188 | 20685 | - | {'cap_open_think': 3, 'cap_open_think+loop': 23, 'correct': 6} |
| K | 0.125 | 0.156 | 0.156 | 21660 | 0.781 | {'cap_open_think': 5, 'cap_open_think+loop': 22, 'wrong_answer': 1, 'correct': 4} |
| S | 0.094 | 0.094 | 0.094 | 22480 | 0.844 | {'cap_open_think+loop': 28, 'cap_open_think': 1, 'correct': 3} |
- paired correct: K - R -0.062 [-0.219, +0.094], S - R -0.094 [-0.219, +0.031], S - K -0.031 [-0.094, +0.000]
- paired finished: K - R -0.031 [-0.188, +0.125], S - R -0.094 [-0.219, +0.031], S - K -0.062 [-0.156, +0.000]
- paired disagrees with R: S - K -0.062 [-0.156, +0.000]
- K first divergence from R: 31/32 diverge; step min 2, q25 24, median 45, q75 104, max 245; bins <32: 11, 32-255: 20, 256-1023: 0, >=1024: 0; at that step median top-2 margin R 0.125 / K 0.125, entropy R 1.42
- K correctness flips vs R: R right -> K wrong 4, R wrong -> K right 2, both right 2, both wrong 24
- S first divergence from R: 31/32 diverge; step min 7, q25 22, median 46, q75 86, max 182; bins <32: 10, 32-255: 21, 256-1023: 0, >=1024: 0; at that step median top-2 margin R 0.125 / S 0.125, entropy R 1.21
- S correctness flips vs R: R right -> S wrong 4, R wrong -> S right 1, both right 2, both wrong 25
- by level (correct R/K/S; agrees K/S; finished R/K/S): Level 3: n 5, 0.20/0.20/0.00; 0.60/0.80; 0.20/0.20/0.00; Level 4: n 7, 0.14/0.00/0.00; 0.86/0.86; 0.14/0.00/0.00; Level 5: n 20, 0.20/0.15/0.15; 0.80/0.85; 0.20/0.20/0.15
- by ref tokens left (correct R/K/S; agrees K/S; finished R/K/S): 4097-16384: n 15, 0.07/0.07/0.00; 0.87/0.93; 0.07/0.07/0.00; <=4096: n 8, 0.62/0.38/0.38; 0.38/0.50; 0.62/0.50/0.38; >16384: n 9, 0.00/0.00/0.00; 1.00/1.00; 0.00/0.00/0.00
- by R finished (correct R/K/S; agrees K/S; finished R/K/S): False: n 26, 0.00/0.08/0.04; 0.88/0.96; 0.00/0.12/0.04; True: n 6, 1.00/0.33/0.33; 0.33/0.33; 1.00/0.33/0.33
- by R correct (correct R/K/S; agrees K/S; finished R/K/S): False: n 26, 0.00/0.08/0.04; 0.88/0.96; 0.00/0.12/0.04; True: n 6, 1.00/0.33/0.33; 0.33/0.33; 1.00/0.33/0.33
- example K loss: mathtrain|2507: R `\frac{7}{15}` (correct, 5359 tok), K `None` (cap_open_think, 24576 tok), first divergence 45, margin R 0.000 / K 0.375; K tail: "le get homesick\" implies distinctness.\n        *   If we assume the \"independent\" condition implies that the *selection*"
- example K win: mathtrain|4385: R `None` (cap_open_think+loop, 24576 tok), K `\sqrt{185} - 4` (correct, 7025 tok), first divergence 101, margin R 0.125 / K 0.000; K tail: "\n5.  **Conclusion:**\n    The smallest possible value of $|z - w|$ is $\\sqrt{185} - 4$.\n\n\\boxed{\\sqrt{185} - 4}<|im_end|>"
- example K same outcome: mathtrain|5149: R `5` (correct, 552 tok), K `5` (correct, 725 tok), first divergence 7, margin R 0.500 / K 0.125; K tail: " counting numbers are: 6, 7, 14, 21, and 42.\n\n**7. Count the solutions:**\nThere are 5 such numbers.\n\n\\boxed{5}<|im_end|>"
- example S loss: mathtrain|2507: R `\frac{7}{15}` (correct, 5359 tok), S `None` (cap_open_think, 24576 tok), first divergence 14, margin R 0.125 / S 0.250; S tail: "e.g. \"If A quits, B cannot\"), then $P(A \\cap B) = 0$.\n    *   Then the probability of \"Two people get homesick\" would be"
- example S win: mathtrain|4385: R `None` (cap_open_think+loop, 24576 tok), S `\sqrt{185} - 4` (correct, 5014 tok), first divergence 47, margin R 1.500 / S 0.000; S tail: "tions are equalities, so they are on the boundary.\n    The result is $\\sqrt{185} - 4$.\n\n\\boxed{\\sqrt{185} - 4}<|im_end|>"
- example S same outcome: mathtrain|5149: R `5` (correct, 552 tok), S `5` (correct, 838 tok), first divergence 23, margin R 0.375 / S 0.125; S tail: "47 \\div 14 = 3$ remainder $5$\n*   $47 \\div 21 = 2$ remainder $5$\n*   $47 \\div 42 = 1$ remainder $5$\n\n\\boxed{5}<|im_end|>"

**t = 16384** (23 of 23 eligible traces with R, K and S)
| arm | correct | finished | think closed | mean new tokens | agrees with R | failure types |
|---|---|---|---|---|---|---|
| R | 0.217 | 0.261 | 0.261 | 13167 | - | {'cap_open_think+loop': 14, 'cap_open_think': 3, 'wrong_answer': 1, 'correct': 5} |
| K | 0.217 | 0.261 | 0.261 | 12897 | 0.913 | {'cap_open_think+loop': 17, 'wrong_answer': 1, 'correct': 5} |
| S | 0.000 | 0.043 | 0.043 | 15708 | 0.783 | {'cap_open_think+loop': 19, 'wrong_answer': 1, 'cap_open_think': 3} |
- paired correct: K - R +0.000 [-0.130, +0.130], S - R -0.217 [-0.391, -0.043], S - K -0.217 [-0.391, -0.087]
- paired finished: K - R +0.000 [-0.130, +0.130], S - R -0.217 [-0.391, -0.043], S - K -0.217 [-0.391, -0.087]
- paired disagrees with R: S - K +0.130 [-0.043, +0.304]
- K first divergence from R: 23/23 diverge; step min 2, q25 33, median 61, q75 99, max 464; bins <32: 6, 32-255: 15, 256-1023: 2, >=1024: 0; at that step median top-2 margin R 0.125 / K 0.125, entropy R 1.52
- K correctness flips vs R: R right -> K wrong 1, R wrong -> K right 1, both right 4, both wrong 17
- S first divergence from R: 23/23 diverge; step min 2, q25 14, median 31, q75 50, max 196; bins <32: 12, 32-255: 11, 256-1023: 0, >=1024: 0; at that step median top-2 margin R 0.125 / S 0.375, entropy R 1.06
- S correctness flips vs R: R right -> S wrong 5, R wrong -> S right 0, both right 0, both wrong 18
- by level (correct R/K/S; agrees K/S; finished R/K/S): Level 3: n 3, 0.33/0.33/0.00; 1.00/0.67; 0.33/0.33/0.00; Level 4: n 5, 0.20/0.20/0.00; 1.00/0.80; 0.20/0.20/0.00; Level 5: n 15, 0.20/0.20/0.00; 0.87/0.80; 0.27/0.27/0.07
- by ref tokens left (correct R/K/S; agrees K/S; finished R/K/S): 4097-16384: n 10, 0.20/0.20/0.00; 1.00/0.80; 0.20/0.20/0.00; <=4096: n 8, 0.38/0.38/0.00; 0.75/0.62; 0.50/0.50/0.12; >16384: n 5, 0.00/0.00/0.00; 1.00/1.00; 0.00/0.00/0.00
- by R finished (correct R/K/S; agrees K/S; finished R/K/S): False: n 17, 0.00/0.06/0.00; 0.94/1.00; 0.00/0.06/0.00; True: n 6, 0.83/0.67/0.00; 0.83/0.17; 1.00/0.83/0.17
- by R correct (correct R/K/S; agrees K/S; finished R/K/S): False: n 18, 0.00/0.06/0.00; 0.94/1.00; 0.06/0.11/0.06; True: n 5, 1.00/0.80/0.00; 0.80/0.00; 1.00/0.80/0.00
- example K loss: mathtrain|4410: R `16398` (correct, 3462 tok), K `None` (cap_open_think+loop, 16384 tok), first divergence 2, margin R 0.000 / K 0.125; K tail: " 2^k$.\n    *   Then $2^i + 2^l > 2^k + 2^j$?\n    *   $2^i - 2^k = 2^j - 2^l$.\n    *   L"
- example K win: mathtrain|5075: R `None` (cap_open_think, 16384 tok), K `33` (correct, 1383 tok), first divergence 233, margin R 0.000 / K 0.125; K tail: "values for $d$ are 10, 11, and 12.\nThe sum of all possible values of $d$ is:\n$$10 + 11 + 12 = 33$$\n\n\\boxed{33}<|im_end|>"
- example K same outcome: mathtrain|4002: R `\frac{80}{9}` (correct, 1003 tok), K `\frac{80}{9}` (correct, 1994 tok), first divergence 13, margin R 0.000 / K 0.125; K tail: "ated, so no larger solutions exist.\nThus, the largest real number $x$ is $\\frac{80}{9}$.\n\n\\boxed{\\frac{80}{9}}<|im_end|>"
- example S loss: mathtrain|4002: R `\frac{80}{9}` (correct, 1003 tok), S `None` (cap_open_think+loop, 16384 tok), first divergence 13, margin R 0.000 / S 0.125; S tail: "ait, $f(x)$ is continuous on $(n, n+1)$.\nSo it takes all values in $(n/(n+1), 1]$.\nWait, $f(x)$ is continuous on $(n, n+"
- example S win: none
- example S same outcome: none

**Greedy cost** (decode + prefill of finished slices)
- K t=2048: 0.92 GPU-h, 2 slices, steps [30720, 30720], 54 ms per 32-row step
- K t=8192: 0.35 GPU-h, 1 slices, steps [24576], 51 ms per 32-row step
- K t=16384: 0.24 GPU-h, 1 slices, steps [16384], 51 ms per 32-row step
- R t=2048: 0.89 GPU-h, 2 slices, steps [30720, 30720], 52 ms per 32-row step
- R t=8192: 0.36 GPU-h, 1 slices, steps [24576], 51 ms per 32-row step
- R t=16384: 0.24 GPU-h, 1 slices, steps [16384], 51 ms per 32-row step
- S t=2048: 1.17 GPU-h, 2 slices, steps [30720, 30720], 69 ms per 32-row step
- S t=8192: 0.85 GPU-h, 1 slices, steps [24576], 124 ms per 32-row step
- S t=16384: 0.69 GPU-h, 1 slices, steps [16384], 149 ms per 32-row step
- total 5.72 GPU-h

## Sampled pilot (exec_1 + R2; 4,096 tokens)
Continuations with all 3 arms: 192 (planned 576); incomplete: 0.

**t = 2048** (12 traces, 96 continuations per arm)
- disagreement with R: K 0.115, S 0.094; d = S - K mean -0.021, trace SD 0.049
- implied 95% half-width at eligible n = 45: 0.014 unadjusted, 0.017 at Holm's first step (alpha/3); SD x1.25 (80% upper bound at 12 traces): 0.022
- per trace (level, ref tokens left, K, S): 133 (L5, 2184, 0.38, 0.25); 2925 (L5, 3330, 0.75, 0.75); 4385 (L5, 7400, 0.00, 0.00); 6559 (L4, 1147, 0.25, 0.12); 1833 (L3, 11654, 0.00, 0.00); 3447 (L5, 15035, 0.00, 0.00); 2558 (L5, 16512, 0.00, 0.00); 3871 (L3, 19005, 0.00, 0.00); 5345 (L5, 20411, 0.00, 0.00); 4075 (L4, 29353, 0.00, 0.00); 3070 (L5, 30974, 0.00, 0.00); 5568 (L4, 28002, 0.00, 0.00)
- seed-noise floor R2 (R at another seed) disagreement with R 0.146; paired K - R2 -0.031 [-0.083, +0.000], S - R2 -0.052 [-0.125, +0.000]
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
- seed-noise floor R2 (R at another seed) disagreement with R 0.177; paired K - R2 -0.042 [-0.094, +0.000], S - R2 -0.062 [-0.167, +0.021]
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
- full design at eligible n (101 trace x t units x 8 samples): R+K+S = 5.8 GPU-h; the 5 registered arms (+S6, Sb, costed at S's rate) = 12.0 GPU-h
<!-- pilot:end -->

## Calls
- 2026-12-11/12 exec_1: wrote code/{probe100.py, analyze100.py, slurm100.sbatch, sjob.sh}, results/, jobs.jsonl, report.md. Ran sanity (1754185, done), an analysis check on the first slice (CPU 1754224, done) and launched 3 pilot jobs (still running; expected to end within about 40 minutes of this call's end, not verified). No file outside experiments/E-0100 changed; E-0098 files were imported or copied, not edited.

- 2026-12-12 exec_2: changed code/probe100.py (modes gsanity, greedy) and code/analyze100.py (R2, greedy section, bootstrap CIs,
  atomic report write; the "full design" cost line no longer counts R2 in R+K+S); added results/smoke/{smoke_greedy.md,
  gsanity.json}, results/greedy/, logs, jobs.jsonl lines; moved the marked block to "## exec_2" in report.md. Ran
  E-0100-gsanity (1754524), E-0100-anacheck2 (1754568, stand-in data); launched E-0100-greedy-R / K / S. Nothing under
  experiments/E-0100 was committed. A stray `cat >` of mine hung and created an empty file
  /login2-data/leesangjun/SJ/login-scratch; I killed that process (exact PID) and removed the file.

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
exec_2: removed results/tmp/ (stand-in files and their script) and the stray empty file above. Kept: code/, results/, logs; the
three running jobs use code/ (do not edit it in place until they end). gs15 not used.
Nothing temporary created. Kept: code/, results/ (smoke, logs, pilot), jobs.jsonl; the three running jobs use code/.
- PI 12-12 00:1x: added arm R2 (= R format, seed offset 7919) to probe100.py and launched E-0100-pilot-R2: the noise floor (R vs R at another seed) the agreement metric needs; analyze100.py does not read R2 yet.
- PI 12-12 00:3x (sampled pilot read, string-equal answers for R2): disagreement with R at t 2K / 16K: K .115 / .135,
  S .094 / .115, R2 (seed noise) .146 / .177; K - R2 -.031 +- .044, S - R2 -.052 +- .064 (2K). Both demotions are below
  the seed-noise floor of this outcome: exec_2 moves to greedy, run-to-completion correctness.
- PI 12-12 02:2x (greedy partial, t = 2K, 45 traces): greedy breaks the reference itself: R correct .244, 27/45
  cap+loop (Qwen thinking under argmax loops); every K / S continuation still diverges from R (median step 43 / 67,
  top-2 margin .125 = bf16 near-ties), flips both ways (K: 8 lost / 5 gained; S: 5 / 5). A one-trace outcome cannot
  resolve doses of 7-43 MB per sequence. Design direction for the lock round: whole-run allocations at matched GiB
  (KV codec vs state codec from token 0, recommended sampler), on many short-total-length items vs long-thinking items,
  so length enters as the task's total length and accuracy differences are of the size E-0096 p4 / E-0098 resolve.
- PI 12-12 03:3x (greedy complete, all eligible traces): paired correct S - K: t 2K +.067 [-.067, +.222] (n 45; S = 4
  GDN layers), 8K -.031 [-.094, .000] (n 32; 18 layers), 16K -.217 [-.391, -.087] (n 23; all 24 layers, 42.9 MB = KV
  of 10.5K oldest tokens). At 16K the state demotion is clearly the costlier per byte; at 2K the sign favours state
  but is unresolved. Caveat: greedy R loops (cap+loop 14-27 per t), so absolute accuracies are low.

LOCKED-FOR-LAUNCH (PI 12-12 04:4x, D-074): launch all arms as soon as the known-answer tests and the smoke pass; review_3
runs in parallel and its findings go into the analysis (finalize100) or a rerun, not into a launch delay.
- PI 12-12 04:5x: review_3 ok_to_lock false (1 issue: per-bin eligible counts, measured packed savings per arm and the
  detectable d(b) under Holm not established). Per D-074 the launch is not held: exec_3 measures the bytes per arm;
  finalize100 must report per-bin n, measured MB per arm and the per-bin detectable d with Holm, and the verdict counts
  as INCONCLUSIVE where the detectable d exceeds the observed one.


## exec_3 (2026-12-12): revision 3 arms built, tested, smoked and LAUNCHED (D-074; PI "LOCKED-FOR-LAUNCH" line above)
status: **running**. Code hash (find code -type f | sort | xargs sha256sum | sha256sum, 16 hex) `43531f3d9e6e08bf`. Brief's generic rules name E-0086; only E-0100 was written. The brief's directives block also holds a stray "E-0100 exec_4 (SealKV fix)" paragraph that I did not act on.

**Engine**: E-0098 exec_7 packed arena path (packed98.EngineArena, W4 awqclipstd packed, Hadamard KV, E-0090 kernels), because E-0098 "## exec_10" has no acceptance table yet ("in progress"). All four arms use the same engine, Tmax 34,304, cap 32,768, per-item seeds SEED_BASE + idx and the recommended sampler (packed98.main unchanged; code/run100.py only maps --row to the arms). Slurm RTXPro6000 (gs15's 8 GPUs were all held by E-0098 chains / others at build time), sdpa, wcheck 0 differing values.
- R = U4 KV + fp32 state; K = U3 KV + fp32 state; S = U4 + GGA@44 packed state (S3_GGA44); Sb = U4 + bf16 packed state (new code/arms100.py Bf16Store: state held bf16 between steps, decoded to fp32 for the layer, re-rounded after it).

**Known-answer tests and smoke**: all PASS, details in `results/smoke/smoke.md` (tests: results/tests/, logs results/logs/E-0100-x3-kat-*.log). Summary: stored packed KV == codec oracle bitwise (2 items x 4 arms); stored state == oracle, 0 mismatches (S, Sb); B 1 vs max-B tokens and top-2 logits 8/8 for each arm (max B R 160, K 192, S 160, Sb 160 at 1,024 tokens); smoke 4 items x 4 arms through finalize87.score (cap 4,096 in the smoke only); score.py on results/smoke shows values for every win / kill row; its only problem is "prereg.lock missing" (the PI's file). Known-answer contrast in smoke.md (d = -5.33 vs analyzer -5.36).

**Bytes freed per sequence (measured, results/bytes100.json)**: S 42,865,664 B (fp32 state 50,331,648 -> 7,465,984 packed); Sb 25,165,824 B (bf16, 25,165,824 held); K 2,048 B / token (layout; arena slice R 10.69 vs K 8.56 GiB per 32 rows at Tcap 34,304 = 68.2 MiB / sequence vs 67.0 MiB by layout). Conv state and the bf16 ring are identical in all arms.

**Jobs** (8 detached Slurm jobs, code/launch100.sh, run ids E-0100-{S,Sb,R,K}-{e90,new200}; slurm ids 1756407-1756414; raw rows /SSD/actquant_rloop/E-0100/raw/<arm>_<part>.jsonl = host /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/raw; jobs resume by item id). All started with no error; B 192 for the four checked at start (peak 72-77 GiB in the first 1,500 steps). Expected cost from the tests' tok/s (R / K 270, Sb 256, S 136 at max B): R / K about 2-3 GPU-h per part, Sb similar, S about 6 h per part (~30 GPU-h total, within the prereg's 40).

**finalize** (code/finalize.sh -> code/finalize100.py, CPU job E-0100-finalize in the tf5 container; then `python scripts/score.py experiments/E-0100 --out experiments/E-0100/verdict.json`): per fp-length bin (<4K, 4-8K, 8-16K, 16-32K, cap) it reports n, R / K / S / Sb accuracy, cost_X in points, measured MB per arm (MB_K(b) = 2,048 B x mean total length of the bin), d(b) for S (registered) and Sb (secondary) with paired bootstrap 95% and Holm-level intervals, Holm p, MDD (80% power at the Holm level), pooled per-MB costs, failure types, transitions vs R. Per the PI's 04:5x note a bin side counts as resolved only when Holm p < .05 AND |d| >= MDD, else INCONCLUSIVE. FLIP / KV-ALWAYS use the 4 length bins (<4K shortest, 16-32K longest); the 35 fp-capped items are a fifth, reported bin (not an end of the rule). per_unit.jsonl groups: shortest_bin, longest_bin, all_bins (+ bin_<name>), metrics d_per_mb (S) and dSb_per_mb. Not run yet; finalize after all 8 end lines exist.

**Not done / notes**: (1) PI addendum in prereg.md (K2 and S6 descriptive dose arms) is not in this call's brief and was not built. (2) prereg.lock does not exist, so score.py reports a hold on every call until the PI writes it. (3) D-070: B differs by arm (largest that fits, <= 200) while Tmax and cap are equal; tokens are B-independent (B 1 vs max-B 8/8 per arm). (4) gs15 had no free GPU; if one frees, a job can be rerun there by name only with the same arm / part (resume by id), but keep one GPU type within a comparison: all arms so far are RTXPro6000.

### Calls (exec_3)
- 2026-12-12 exec_3: wrote code/{arms100.py, run100.py, test100.py, finalize100.py, finalize.sh, launch100.sh}, results/{bytes100.json, tests/, smoke/ (smoke.md, items4*.json, per_unit.jsonl, outputs.jsonl, metrics.json, verdict_record.json, tables.md, inventory.json)}, jobs.jsonl lines, report.md. Ran kat jobs 1756169-72, smoke jobs 1756175-78, fin-smoke 1756285, launched 8 production jobs. No file outside experiments/E-0100 changed; E-0098 code is imported, not edited.

### Cleanup (exec_3)
Removed code/__pycache__. Kept on purpose: results/tests (tokens of the B tests, small), /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/smoke (smoke raw rows cited by smoke.md); raw/ is the running jobs' output.


## exec_4 (2026-12-12): acceptance of all arms on engine98g — launched, NOT finished; no arm moved, old jobs untouched
status (exec_4): **running** (5 detached acceptance jobs). Brief's generic rules name E-0086; only E-0100 was written.
- Sb: the E-0098 x11 chain's result is partly in: Sb B1 done and Bmax (B 128, Tmax 34,304, 146 s, 900 tok/s) identical to B1 on tokens 8/8 and top-2 8/8; mv / short / eager still running there (gs15 GPU 7, chain E-0098-x11-acc). S3 and S2 (pairings with their own KV pick, not U4) passed B1 vs Bmax / mv / short / eager per exec_11 log (S3 38 min, S2 53 min); they do not cover the U4 + state pairings, so S and S5 are rerun here.
- New code (E-0100/code only; E-0098 files unchanged): test100g.py (copy of test98g.py with arms100.ARMS as cases), test100f.py (copy of test98f.py, same), accept100.sh, run100g.py (arms100 + packed98g.main = production entry on engine98g), launch100g.sh (the move; **not run**).
- Acceptance jobs (Slurm RTXPro6000, batch B1 vs Bmax / moved rows / short Tmax / graph vs eager on 8 items x 1,024, then stored == oracle on 2 items x 700): E-0100-acc-R 1757243, -K 1757244, -K2 1757245, -S 1757246, -S5 1757247; all started (n98-n101); logs results/logs/E-0100-acc-<arm>.log, outputs /SSD/actquant_rloop/E-0100/acc (host /data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0100/acc). R / K / K2 have no state codec, so EG.build runs engine98f for them (fp32 state, no FastStore); KV oracle by test100f known.
- Acceptance table: not yet (expected ~1 h). Speeds from the batch logs.
- Next call: read the five logs + the x11 Sb result; if all pass, `bash code/launch100g.sh` (then stop gs15 K / K2 / S5 by pid, add end lines, point finalize100 at raw98g); if any fails, leave old jobs.
- Not done: relaunch, finalize100 repoint. No old job stopped. GPUs 0-7 of gs15 had no free slot, so Slurm was used.

### Calls (exec_4)
- 2026-12-12 exec_4: wrote code/{test100g.py, test100f.py, accept100.sh, run100g.py, launch100g.sh}; submitted Slurm 1757243-47; jobs.jsonl lines; this section.
### Cleanup (exec_4)
Nothing to delete; the acceptance jobs write their own outputs (kept: cited above).
- PI 12-12 10:4x: the S / S5 / Sb stored-state oracle that OOMed in E-0100-acc-S / -S5 is covered by E-0098's x11 chain
  on the same FastStore code: S3 (= S), S2 (= S5), Sb, 2 items x 700 tokens, 0 of 8.8e9 values differ.
- PI interim read 12-12 13:3x (engine98g, code/interim_kv.py, bins by R's OWN length, so the cap bin is 0 for R by
  construction; descriptive): acc / cap: R .780 / .175, K (KV3) .762 / .195, K2 (KV2) .698 / .250; by R-length bin
  (n): <4K (56) R .964 K .964 K2 .911; 4-8K (84) .976 / .940 / .881; 8-16K (94) .926 / .915 / .872; 16-32K (96) .927 /
  .719 / .583; R-capped (70) 0 / .243 / .229. KV loss concentrates in long items.
- PI interim read 2 (12-12 15:3x; bins by R's own length; descriptive): acc / cap / median tokens: R .780 / .175 / 12.3K,
  K .762 / .195 / 12.9K, K2 .698 / .250 / 15.9K, Sb (bf16 state, frees 25.2 MB) .542 / .422 / 20.4K, S5 (GGA+PW,
  frees ~41 MB) .652 / .307 / 15.9K. By R-length bin: <4K Sb .911 S5 .946 (R .964); 4-8K .893 / .929 (.976); 8-16K
  .713 / .851 (.926); 16-32K .177 / .427 (.927; K .719, K2 .583). Rough per-MB (PI arithmetic, KV bytes 2 KB / token / bit
  x total tokens): <4K S5 ~.04 pts/MB vs K2 ~.44; 16-32K S5 ~1.2 vs K ~.42, K2 ~.35 -> the order flips in the direction
  the prereg predicted; bf16 state is far costlier than the 5.78-b mixed codec (rounding bias, cf. 2611.12127). Decision
  waits for S and finalize100 (fp-length bins, bootstrap, Holm, MDD).
- PI 12-12 17:4x FINAL (finalize100 on raw98g, fp-length bins, locked analyzer = verdict of record): INCONCLUSIVE for S
  (GGA@44) and Sb (bf16); score.py 'kill' (point-estimate rows; not the registered rule). d(b) points per MB (state - KV):
  S: <4K +.07 [-.51,+.46] unresolved; 4-8K +.84, 8-16K +1.64, 16-32K +1.12 resolved positive (KV cheaper); Sb: <4K -.18
  [-.75,+.21] unresolved; 8-16K +1.81, 16-32K +1.55 resolved positive. Acc R .780, K (KV3) .762, Sb .542, S .350 (cap
  63.5%). KV3 costs 1.75 points pooled; state codecs cost 24-43 points, almost all by unfinished thinking. NOTE: the PI
  interim read 2 (S5 vs K2 by R-length bins, "flip") is NOT supported by the registered analysis; corrected here.
  audit_1 running.
