status: ready          # exec_1 partial (LS 220 / 248 / 268 of 271 items), see ## exec_1

# Report {id}
<!-- Created at the start of the executor call and updated at every milestone; the PI reads only this page. -->

## Milestones
- [x] code written (code/: vllm110.py = copy of E-0098 vllm98.py + arm LS, run110.py, analysis110.py, x110.sh / job110.sh / env110.sh)
- [x] sanity test: PASS (t*=0 == K3S5 and t*=inf == K, token-identical over 1,000 generated tokens on 2 items; mid-length switch smoke 6 items, 123 mixed fp32 / codec steps)
- [x] smoke: test/LS_mix (6 items, switch inside the batch) + analysis110.py on prod rows
- [x] full run launched and finished: E-0110-prod-LS100 / LS125 / LS150 (gs15 GPUs 0, 1, 2), window 2,000 s each
- [~] partial: LS finished 220 / 248 / 268 of 271 items at 100 / 125 / 150 MB (GPU-h cap reached); analysis in results/gs15/analysis/analysis110.md

## Against published work
<!-- PI, at close, from the audit's `published` lines: published vs our value, difference and tolerance,
reproduction status; for settings that cannot be compared, the difference and the claim still open -->

## Calls
<!-- one line per executor call: date · what it did · files changed -->

## Breakdown and outputs
<!-- score.py per-level table (every Breakdown factor); failure types counted in the outputs; 2-3 quoted examples per
arm (a win, a loss) with their signals -->

## Deviations from the prereg
<!-- each: what, registered, ran, does it change what the win / kill rows compare -->

## Problems / what a fix round needs

## Cleanup
<!-- deleted (paths, size); left on purpose (path, why) -->


## exec_1
status (exec_1): **partial, ready for PI read**. GPU use: 6 unit-test jobs 365 s + 3 production jobs x 2,040 s = 1.80 GPU-h (cap 2).

### Headline
- **PARK rule: the late whole-state switch fails far above the 6 % line.** LS failures (MATH wrong + Zebra puzzle not exactly right, memory-truncated at the K3S5 ceiling):
  100 MB 159 / 220 finished (72 %), 125 MB 140 / 248 (56 %), 150 MB 132 / 268 (49 %). The threshold is < 6 % of eligible (about 13-16 items). Nearly all failures are caps
  (156 / 133 / 126). The eligible items are A0 outputs >= 4K, a set where A0 itself caps often, so the count is not "failures caused by the switch".
  Unfinished LS items are excluded (51 / 23 / 3); failures can only grow if they are counted as non-correct.
- **LS beats K3S5 at equal memory, by a modest margin** (pooled score; MATH accuracy and Zebra cell accuracy pooled over items): 100 MB +0.041 [-0.009, +0.095], 125 MB +0.060 [+0.015, +0.107],
  150 MB +0.085 [+0.041, +0.134]. LS vs K: +0.191 [+0.141, +0.245], +0.201 [+0.149, +0.253], +0.085 [+0.038, +0.134]. K collapses at 100 / 125 MB because its reservation caps generation at 7.4K / 11.2K tokens.

### Table (score = MATH acc / Zebra cell acc; failures = not right; LS = truncated at its own M ceiling, i.e. K3S5's L(M))
| M | set | n | K | K3S5 | LS | LS fail | LS - K3S5 [95% paired] | LS - K [95%] |
|---|---|---|---|---|---|---|---|---|
| 100 | MATH | 133 | 0.143 | 0.286 | 0.308 | 92 | +0.023 [-0.045, +0.090] | +0.165 [+0.105, +0.233] |
| 100 | Zebra | 87 | 0.011 | 0.172 | 0.241 | 67 | +0.068 [-0.012, +0.149] | +0.229 [+0.148, +0.321] |
| 125 | MATH | 154 | 0.299 | 0.383 | 0.442 | 86 | +0.058 [+0.006, +0.117] | +0.143 [+0.084, +0.201] |
| 125 | Zebra | 94 | 0.170 | 0.403 | 0.466 | 54 | +0.063 [-0.021, +0.147] | +0.296 [+0.210, +0.392] |
| 150 | MATH | 168 | 0.405 | 0.423 | 0.506 | 83 | +0.083 [+0.024, +0.143] | +0.101 [+0.042, +0.161] |
| 150 | Zebra | 100 | 0.480 | 0.449 | 0.538 | 49 | +0.089 [+0.029, +0.158] | +0.059 [-0.020, +0.138] |
t* (total length where the live fp32 state is encoded): L* = 7,024 / 10,745 / 14,568 tokens (prereg KV3 bytes + 50.33 MB). LS ceilings L(M) = 13,586 / 17,409 / 21,130 (> cap 16,384 at 125, 150 MB).
Full tables, other pairs, uncut LS: results/gs15/analysis/analysis110.md / .json.

### Deviations / caveats
- K and K3S5 rows are E-0098 exec_17 (MATH, 512 seqs, chunked prefill for K, 13 preempted K3S5 rows) and E-0108 zebra_prod (32 seqs); LS ran at 96 seqs, whole-prompt prefill, 0 preemptions. Same seeds,
  but not the same batch composition, so LS vs K3S5 / K is not a same-runner contrast. The unit test (same runner, 2 items x 1,000 tokens) shows t*=0 and t*=inf are exact; the exec_17 K rows
  never match LS token for token even before the switch (0 of 736 rows), so "first divergence after the switch" cannot be read from these rows.
- t* is on total sequence length (prompt + generated; KV bytes depend on it), switching when tokens processed + 1 >= L*. Not "generated length"; they differ by the prompt (36-1,568 tokens).
- Window 2,000 s per budget (GPU-h cap): 51 / 23 / 3 items unfinished at 100 / 125 / 150 MB, excluded; longest-A0 items were started first.
- Switch cost not timed separately (one encode per layer and row at t*; 214 / 181 / 149 decode-time switches counted in the stats); throughput was 1.7-3.4K tok/s, not isolated.
- Memory truncation of existing rows follows the E-0108 re-read (prefix-exact under seeded sampling); LS itself was generated to cap 16,384 and truncated at its own L(M) only at 100 MB.

### Calls
- 2026-12-13 · exec_1 · vllm110 arm LS, run110, unit tests, 3 production jobs, analysis110 · experiments/E-0110/code, results/gs15, jobs.jsonl

### Cleanup
- left: gs15 /SSD/actquant_rloop/E-0110 (code, triton / vllm_cache copies ~46 MB, prod / test rows). Pulled to results/gs15 (75 MB).
