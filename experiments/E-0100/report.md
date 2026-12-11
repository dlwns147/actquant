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

(The sampled-pilot block moved to the marked block under "## exec_2".)

Preliminary cost from the sanity run (384 steps, t = 2K): 41 ms per 32-row step for R and K, 62 ms for S with 4 layers, i.e. about 5-8 GPU-s per 4,096-token continuation. S with 24 layers will be slower; the pilot block gives measured values and the full-design cost.

## exec_2
Pre-lock probe round 2: greedy, run to completion. No full run. Jobs E-0100-greedy-R / K / S (Slurm RTXPro6000), running.

<!-- pilot:begin -->
(filled by code/analyze100.py at the end of each greedy job)
<!-- pilot:end -->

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
