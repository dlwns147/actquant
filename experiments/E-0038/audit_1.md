# Audit E-0038

**Audited verdict: HOLD.** The numerical rows give KILL for the two executed picks. Both arms selected the same architecture, so their paired accuracy difference is exactly zero on every task. The matched arm, however, exchanged intervention scores between moves with different swap option signatures. One such exchange put the winning architecture in the matched menu. The preregistration assigns HOLD to insufficient matching or an invalid comparison.

## Recomputed verdict

| Registered row | Value | 95% interval | Decision |
|---|---:|---:|---|
| Win, `macro_delta_lower_pp > 2` | 0.00 pp | [0.00, 0.00] pp | Misses by 2.00 pp |
| Kill, `macro_delta_upper_pp < 2` | 0.00 pp | [0.00, 0.00] pp | Clears by 2.00 pp |

I counted 221 zero differences per task for each row in `per_unit.jsonl`. Every task-stratified resample therefore has macro difference zero. This recomputes both registered one-sided bounds and the reference scorer’s two-sided intervals analytically, including every task and the sole cap. The two-point margin is outside sampling noise for the executed picks. `metrics.json` and `analysis/bounds.json` agree. An interval for the correctly matched comparison cannot be computed from these locked outputs.

## Per level and outputs

All rows use Qwen3-8B, seed 118, a 16,384-token context limit and the 5.762 GiB cap. The cap-level result spans 1,326 paired clusters. The accuracy counts below come from the per-unit rows. Generation and margin summaries were inspected in the recorded results.

| Task | Correct in each arm / 221 | Accuracy | Win / kill row, pp | 95% interval for each, pp | Mean generated tokens | Hit token limit | Mean first-token logit margin |
|---|---:|---:|---:|---:|---:|---:|---:|
| JSON KV | 219 | 99.10% | 0 / 0 | [0, 0] | 100.00 | 221 | 10.95 |
| Natural Questions | 95 | 42.99% | 0 / 0 | [0, 0] | 7.06 | 24 | 3.63 |
| TriviaQA | 193 | 87.33% | 0 / 0 | [0, 0] | 4.19 | 4 | 4.13 |
| HotpotQA | 109 | 49.32% | 0 / 0 | [0, 0] | 5.11 | 12 | 4.94 |
| Banking77 | 183 | 82.81% | 0 / 0 | [0, 0] | 3.90 | 0 | 12.33 |
| Clinic150 | 190 | 85.97% | 0 / 0 | [0, 0] | 4.28 | 0 | 16.24 |

The common pick was `dep2`, with mean calibration JSD 0.03158456 versus 0.03330348 for the incumbent. The analyzer reused the single greedy decode for both copies of the winning hash, as the preregistration permits. There is therefore no first divergent token. No task carries the zero contrast.

The outputs qualify the absolute accuracies. On the first JSON KV item, the model gave the correct UUID, then started another key/value pair and reached 100 tokens. The production substring metric awarded credit. On Banking77, “can you limit my top up” produced class `34` for gold `31`. Its first-token margin was 11.75 and its top-20-normalized probability was 0.999991, both for the leading space. That signal says little about the subsequent class digits. Of the errors on Natural Questions and HotpotQA, respectively 18 of 126 and 10 of 112 reached the token limit. These scoring and generation behaviors apply equally to the two copies of the pick.

## Validity

- **PASS — Coverage.** Each arm supplied eight distinct candidate endpoints plus the shared incumbent. Four candidate endpoints appeared in both arms, leaving 13 distinct architectures including the incumbent. Each has an objective record over 16 windows. All six tasks have 221 distinct clusters per arm.
- **PASS — Production scorer.** The launch commands use `e0013_score2.py`, the locked configuration and frozen panel. The scorer uses greedy generation and the task’s HE­­LMET postprocessor. The per-task accuracy counts agree with `metrics.json`. The generic reference scorer averages each row’s unit values, while `analyze.py` computes the registered bounds. Both calculations give exactly zero here.
- **PASS — Fit/evaluation separation.** The tracing window ends in conversation 10 and objective windows start in conversation 11. I checked the verdict prompt hashes against the frozen panel and found zero prior-panel hash or cluster intersections against both E-0022 panels. All 1,326 items came from the eligible pool.
- **FAIL — Literal label-access order.** `driver.sh` builds the panel before tracing and locking, and `phase_panel` copies answer-bearing item dictionaries. The rank and lock code uses only intervention scores, architecture hashes and calibration JSD. I found no path from verdict answers into selection, but the lock field asserting that labels had never been read is stronger than the execution order supports.
- **PASS — Baseline resources.** The arms share the incumbent, feasible menu, seed, objective, evaluation count, role counts and four-edit distance. Each selected endpoint uses 6,182,513,760 bytes, below the 6,186,900,389-byte cap. The rank records report no selected endpoint hit in either checked archive.
- **FAIL — Registered rival.** The permutation key keeps the old weight bit count and old cache bit count. It omits the new weight setting and both full cache option tuples. The resulting mismatch reaches the winning endpoint, as detailed in the audit block.
- **PASS — Job records.** All 31 launches have terminal records. The 26 engine-era start/end pairs match their original `__RLOOP_T0/T1` log stamps. The five later jobs match their `START` and `EXIT 0` stamps. The failed initial attempts remain visible.
- **PASS — Preregistration lock.** The SHA-256 of `prereg.md` matches `prereg.lock`, `753cc7f86c24cfe1278d9610bc6200fbf3d2ef71329d7cb4ee0e57cc4731d9dc`.
- **PASS — Sanity and smoke.** Identity-patch margin change and repeat-forward margin error were both zero. The planted ranking passed with maximum error \(7.8\times10^{-16}\). The real smoke pair preserved bytes and counts. The one-item production smoke recorded a correct JSON KV output and first-token margin 13.375. The engine runner copies match, and the recomputed code-tree hash matches the smoke hash `fe6efaac…d9bc1d0`. Natural Questions and Banking77 completed on the original production path. The four repaired tasks used the smoked wrapper.
- **PASS — Calibration objective implementation checked.** Each forward consumes the full window and scores its last 512 predictions against the teacher, consistent with the existing last-512 evaluator convention. The recorded JSD is a suffix-token mean over 16 contexts.
- **PASS — Citations.** E-0024 exists as *Size a locked comparison at the two target caps*. Its sizing artifact gives the 0.5146 pp target standard error and identifies the paired grid–knapsack variance source. E-0022 exists as *Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013)*, with both exclusion panels present. The preregistration cites no external paper by title.
- **PASS — Figures and aggregates.** There are no result figures to reconcile. The per-unit counts reproduce the reported accuracies and both macro rows.

**What remains unscorable.** The archived traces can support a corrected permutation once each edge’s canonical endpoint has its full swap signature. The existing verdict outputs cannot establish which architecture that comparison would select or its accuracy if the pick changes. HOLD leaves the direction of that comparison open.

```audit
pass: false
verdict: hold
interval: "Executed picks: macro delta 0.00 pp, one-sided 95% lower and upper bounds both 0.00 pp. Registered matched comparison: unavailable."
blocking:
  - class: D
    flip: "kill -> hold"
    bound: "The matched arm assigned edge 956's score of 0.259765625 to winning edge 954. Edge 956 swaps weight 2→3 and cache (2,128,0)→(3,128,0). Edge 954 swaps weight 2→4 and cache (2,128,64)→(2,128,0)."
    finding: "The common winner entered the matched top eight through a score exchange that the registered swap-signature constraint forbids. Equal total bytes and role counts do not establish that the registered rival selected this winner."
    fix: "Determine each edge's canonical endpoint before permutation and include its full old/new weight and cache options in the stratum. Reapply seed 118 to the stored traces, rerank and reuse existing objective records where available. Apply the registered HOLD rule if eight matched endpoints cannot be locked."
nonblocking: []
```