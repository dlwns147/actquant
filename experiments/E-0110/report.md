status: ready          # exec_2 done (same-runner K, K3S5, LS all 271 items), see ## exec_2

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

## exec_2
status (exec_2): **done, ready for PI read**. GPU use: K 1,292 s + K3S5 1,630 s + LS resumes 427 + 336 + 124 s = 3,809 s = 1.06 GPU-h (cap 4). All arms ran through run110 / vllm110 with identical settings (96 seqs, whole-prompt prefill, same 271 items, seeds, cap 16,384; 0 preemptions in LS). Rows: results/gs15/prod/{K,K3S5}_sr_{math,zebra}.jsonl, LS_b{100,125,150}_*.jsonl (now 271 / 271 each); analysis: results/gs15/analysis_sr/analysis110.{md,json} (code/analysis110b.py = analysis110 with same-runner rows + first-divergence distribution).

### Same-runner result (memory re-read per budget, pooled score = MATH acc / Zebra cell acc over 271 items; paired bootstrap 95%)
| M | arm | MATH (171) | Zebra (100) | pooled | LS - K3S5 pooled | LS - K pooled |
|---|---|---|---|---|---|---|
| 100 | K / K3S5 / LS | .269 / .415 / .421 | .019 / .189 / .309 | .177 / .332 / .380 | **+0.048 [+0.004, +0.092]** | +0.203 [+0.152, +0.254] |
| 125 | K / K3S5 / LS | .368 / .456 / .480 | .179 / .419 / .498 | .299 / .442 / .486 | +0.044 [-0.004, +0.092] | +0.188 [+0.140, +0.239] |
| 150 | K / K3S5 / LS | .462 / .456 / .515 | .400 / .429 / .538 | .439 / .446 / .523 | **+0.077 [+0.029, +0.125]** | +0.084 [+0.044, +0.125] |
Per set LS - K3S5: MATH +0.006 [-0.047, +0.053] / +0.023 [-0.035, +0.082] / +0.058 [+0.000, +0.117]; Zebra +0.120 [+0.041, +0.200] / +0.079 [-0.001, +0.160] / +0.109 [+0.029, +0.192] (100 / 125 / 150 MB).
- LS >= K3S5 at all three budgets, same sign as exec_1 (+0.041 / +0.060 / +0.085) but smaller at 100 / 125 MB (+0.048 / +0.044); the interval excludes 0 pooled at 100 and 150 MB only, not at 125 MB. The gain is mostly Zebra; MATH is within noise except possibly 150 MB.
- K vs K3S5 same runner: K is far worse at 100 / 125 MB (reservation caps generation), equal at 150 MB (-0.007 [-0.055, +0.044]). LS - K at 150 MB is +0.084 [+0.044, +0.125], so LS also beats fp32 state at the same memory when the cap does not bind.
- The memory truncation binds LS only at 100 MB (LS_uncut .450 vs LS .380); at 125 / 150 MB L(M) > cap 16,384.
- PARK count unchanged in meaning: LS failures (not right) 170 / 143 / 132 of 271 = 63 / 53 / 49 %, vs K3S5 183 / 153 / 152 and K 224 / 191 / 153. Failures are nearly all caps (166 / 136 / 126), so the 6 % line is not the right yardstick on this A0 >= 4K set; LS fails LESS than K3S5 at every budget.

### First divergence vs t* (LS vs K, same runner; items whose LS output passes the switch: 229 / 188 / 148)
- Divergence BEFORE the switch: 137 / 99 / 64 items. Tokens are not run-to-run identical even with the same fp32 path before t*, because the two runs have different batch compositions (K finishes sooner, so batch sizes differ; bf16 / kernel numerics under seeded sampling). So "first divergence from K" is NOT a clean switch effect for these items. Identical to K throughout: 0 of those that pass the switch (5 / 8 / 12 of all 271, all ending before the switch).
- Among items that stayed identical until the switch (92 / 89 / 84): first divergence minus switch index (tokens), quantiles min/10/25/50/75/90/max: 100 MB 32 .. 235 (median-area of the post-switch group within 32-235); 125 MB up to 487; 150 MB up to 298. Post-switch divergences within 100 tokens of t*: 32 / 38 / 43 % of passing items (100 / 125 / 150 MB), within 1,000 tokens: 40 / 47 / 57 %; i.e. every item that was still identical at t* diverges within ~500 tokens after the switch (switch codes perturb sampling almost immediately, as expected for lossy re-encoding of the state).
- Full quantile line per budget is in analysis110.md (the 10-90 % range in the printed line mixes pre-switch divergences; read the post-switch group only).

### Deviations / caveats
- Window 2,400 s (not 2,000 s) for K / K3S5; both finished all 271 items. LS resumed in the same row files (tags b100 / b125 / b150), so LS rows come from two runs of the same code (first 220 / 248 / 268 items from exec_1 in a 96-seq batch, the rest alone-ish in small batches); same seeds, sampling is batch-numerics-sensitive, so rows are same-distribution, not identical to a one-run batch.
- Pre-switch divergence (above) shows batch composition changes tokens; the same-runner contrast removes systematic runner differences (chunked prefill, 512 seqs, preemption) but not per-row numerical noise; the paired bootstrap covers sampling noise over items, not seeds-to-seeds replication (1 seed per item).
- t* is on total length (as exec_1). Switch cost still not timed separately.

### Calls
- 2026-12-13 · exec_2 · vllm110 arms K / K3S5 (tag sr) and LS resume, analysis110b · experiments/E-0110/code/analysis110b.py, results/gs15, jobs.jsonl

### Cleanup
- left: gs15 /SSD/actquant_rloop/E-0110 (rows, logs; triton / vllm_cache ~46 MB), pulled to results/gs15. No GPU jobs running.
