# Decisions by date

What changed in the ledger and the experiments, newest first, from the engine's records (no model call). [← research status](../HISTORY.md)

## How the idea stage is doing

| What | Last 7 days |
|---|---|
| Gaps found | 13: research 4 · task 9 · missing the significance fields 0 · mean value 3.0/5 |
| Ideas proposed | 15 hypotheses · 4 solutions (methods) · consequence stated (`if_true`) 19/19 (100%) |
| About our own artifacts | 0/32 (0%) of new gaps and ideas name one of our experiments or frozen state sets · median depth in the claim tree 5 |
| Reviews (S2 / P / D) | 22 reviews · 69 major · 3 fatal (0 'not significant') · reviewer searches 36 |
| Owner's answers | accept 31 · alternative 40 · rebut 0 |
| Experiments | 30 runs · audit passed 22/30 (73%) · not runnable 3 · verdicts hold 5 · kill 4 · none 10 · promote 1 |
| Checks | prereg problems fixed before review 0 · caught at admission 2 · one-item pre-runs 2/14 ran (1 skipped: not runnable yet) · verdicts sent back by the engine's recomputation 3 |
| Model cost | Claude $320 + Codex 248 calls (CLI default 143 · 6.2-sol 69 · 6.2-astra 27 · 6-luna 9) · per decided verdict Claude $32 + Codex 25 calls |

## Yield by day

Before / after a process change (the day an engine version started): decided verdicts per day and their cost in both models, every call included.

| Day | Engine started | Candidates (designed) | Runs | Decided P / K / H | Ideas closed · parked | Claude $ | Codex calls (models) · plan % at end | per decided |
|---|---|---|---|---|---|---|---|---|
| 2026-12-02 |  | 0 (0) | 0 | 0 / 0 / 0 | 0 · 0 | 28 | 11 (CLI default 11) | – |
| 2026-12-03 |  | 0 (0) | 10 | 0 / 0 / 0 | 0 · 0 | 131 | 146 (CLI default 132 · 6-luna 6 · 6.2-astra 4 · …) | – |
| 2026-12-04 | 0.17.0 | 12 (4) | 20 | 1 / 4 / 5 | 1 · 0 | 161 | 91 (6.2-sol 65 · 6.2-astra 23 · 6-luna 3) · 43% | $16 + 9 Codex calls |

## Research yield by gap

Does a research question end in decisions, how fast, and at what cost (failed attempts included)?

7/9 research gaps reached a decision · 13 distinct decisions · Claude $133 + Codex 43.9M tok on these threads (per decision ≈ Claude $10 + Codex 3.4M tok). A decision or a call shared by several gaps is counted once in these totals and in each gap's row.
median 0.3 days from gap to first decision

| Gap | Thread | Value | Experiments (run) | Decisions | Days to first | Claude $ | Codex |
|---|---|---|---|---|---|---|---|
| C-0094 What limits fixed-cost joint compression search | T13 | 3 | 5 (4) | E-0025 KILL, C-0096 killed, E-0039 KILL, C-0135 killed | 0.2 | 18 | 12.3M tok |
| C-0116 Pruning-axis coupling gap: ThinK channel pruning and K/V qua | T18 | – | 2 (2) | E-0037 KILL, C-0124 killed, E-0036 HOLD | – | 17 | 4.8M tok |
| C-0114 Search-METHOD gap (efficiency): 162/200 stage-2 batches impr | T16 | – | 4 (4) | E-0040 HOLD, E-0041 HOLD | – | 16 | 8.7M tok |
| C-0108 Shared key scales and allocation ranking | T15 | 3 | 1 (1) | E-0028 HOLD | 0.3 | 35 | 3.3M tok |
| C-0115 Search-METRIC gap (decision level): every fidelity-to-FP16 r | T17 | – | 1 (1) | E-0032 HOLD | – | 16 | 3.2M tok |
| C-0136 Shared value errors and allocation ranking | T20 | 3 | 2 (2) | C-0142 supported | 0.0 | 11 | 3.4M tok |
| C-0073 Grid comparator exceeds memory cap | T12 | – | 2 (2) | E-0021 PROMOTE | 0.3 | 10 | 5.0M tok |
| C-0098 Redundant evidence and allocation ranking | T14 | 3 | 2 (2) | – | – | 8 | 0.6M tok |
| C-0117 Length-transfer gap: the procedure must hold for every lengt | T19 | – | 2 (1) | – | – | 3 | 2.7M tok |


## 2026-12-04

- 18:49 ▶ ran [E-0028](../experiments/E-0028/poc.md) E-T15a: Packing-swap reversal screen for one allocation pair — audit ✓ · Destination-aware donors, 100 items: exposure ratio 1.139 (needed >2; first ten 1.136); exact match key_rich 97/97/97% vs key_lean 80/80/74% (native/apart/together); S=-17 points …
- 18:49 ■ HOLD [E-0028](../experiments/E-0028/poc.md) E-T15a: Packing-swap reversal screen for one allocation pair — between win and kill, or a row without data: reversal_S_lower95 key_lean vs key_rich = -25.99 (> 10.0: not met); exposure_ratio key_lean = 1.139 (> 2.0: not met); reversal_S_upper95_if_exposed …
- 18:18 ▶ ran [E-0032](../experiments/E-0032/poc.md) Long-context passage-order ranking against measured prose divergence — audit ✓ · Reported crash (__file__ NameError in diagnostic job c6ce97) was already fixed and rerun (job 35a886 rc 0); no new change, results unchanged: float16 reference gate fails (0.984 > 0.97 …
- 18:18 ■ HOLD [E-0032](../experiments/E-0032/poc.md) Long-context passage-order ranking against measured prose divergence — between win and kill, or a row without data: pooled_concordance_gain passage_order vs measured_J = -0.02174 (> 0.05: not met); pooled_lower95 passage_order vs measured_J = -0.1522 (> 0.0: not met) …
- 17:55 ⚠ not runnable [E-0043](../experiments/E-0043/poc.md) E-B: Matched-memory disagreement between independent-head and joint value screens — audit ✗ · Known-answer test failed: 8-bit vs 2-bit value cache in the 9 read layers gives lookup EM 0.92 vs 0.90 (+0.02, CI -0.02..0.06, 100 items; required >= 0.20) although gold-row value error is …
- 17:32 ■ HOLD [E-0041](../experiments/E-0041/poc.md) One-edit repair from the next larger cap — between win and kill, or a row without data: robust_extra_record_on_both_traces cross_cap_repair = 0 (> 0.5: not met); neither_trace_has_positive_record_advantage cross_cap_repair = 0 (> 0.5: not …
- 17:32 ▶ ran [E-0041](../experiments/E-0041/poc.md) One-edit repair from the next larger cap — audit ✓ · per_unit.jsonl/metrics.json now numeric (0 = condition not established, guard failed); precheck passes; results unchanged: 0 matched pairs in 798 round-cap opportunities
- 17:31 ▶ ran [E-0036](../experiments/E-0036/poc.md) Final-mask noise deletion as an allocation choice (C-0123) — audit ✓ · Reported crash is the early one-item job 1717990 (probe file not yet written, rc 2); file now exists and all later jobs, including the full run 1719997, exited 0; no rerun needed, results …
- 17:31 ■ HOLD [E-0036](../experiments/E-0036/poc.md) Final-mask noise deletion as an allocation choice (C-0123) — between win and kill, or a row without data: joint_gain_mask_on joint_vs_simple = 0.5452 (> 0.1: met); joint_gain_mask_off joint_vs_simple = 0.5384 (< 0.05: not met); joint_gain_mask_on …
- 17:10 ▶ ran [E-0040](../experiments/E-0040/poc.md) Batch gain at deployment caps — audit ✓ · Reported crash (JSON serialization of NumPy bool in smoke run) was already fixed; the full replay ran with the fixed script, all checks passed, decision withheld (Llama 5.762 GiB target in …
- 17:10 ■ HOLD [E-0040](../experiments/E-0040/poc.md) Batch gain at deployment caps — between win and kill, or a row without data: both_targets_both_traces_save_one_batch cap_gain = 0 (> 0.5: not met); no_target_cell_has_evaluation_lead cap_gain = 0 (> 0.5: not met) · targets C-0139 …
- 17:07 ✗ killed [C-0135](ideas.md) Compound byte-balanced compression exchanges — engine KILL verdict of E-0039: kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met)
- 17:07 ▶ ran [E-0039](../experiments/E-0039/poc.md) Compound exchanges versus greedy cap-fill — audit ✓ · Crash was the pre-run before the script existed; no code change needed. The registered one-item command now exits 0 (fixture passed, empty-support certificate, bounds 0.0/0.0 pp); the full …
- 17:07 ▼ KILL [E-0039](../experiments/E-0039/poc.md) Compound exchanges versus greedy cap-fill — kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met) · targets C-0135 (compound byte-balanced compression exchanges)
- 16:22 ⏸ parked [C-0136](ideas.md) Shared value errors and allocation ranking — Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no …
- 16:22 ⏸ parked [C-0141](ideas.md) Joint value screen beats independent-head screen — Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no …
- 16:22 ✓ supported [C-0142](ideas.md) Current search has no per-head value screen — evidence: review.md, E-0042
- 16:17 ▶ ran [E-0042](../experiments/E-0042/poc.md) E-A: Is any per-head value screen active in the non-knapsack search? — audit ✓ · Fix round 1: traced the s0le lineage (repick_le -> bo3 -> rescored KV pool -> stage-1 search); 0 per-head value screens, 0 archive entries with per-head bits, route_fisher inactive
- 16:06 ＋ proposed [C-0141](ideas.md) Joint value screen beats independent-head screen
- 16:06 ＋ proposed [C-0142](ideas.md) Current search has no per-head value screen
- 15:58 ＋ proposed [C-0139](ideas.md) Batch gain at deployment caps
- 15:58 ＋ proposed [C-0140](ideas.md) One-edit repair from larger cap
- 15:57 ＋ proposed [C-0134](ideas.md) Dependency-guided placement at fixed precision counts
- 15:57 ＋ proposed [C-0135](ideas.md) Compound byte-balanced compression exchanges
- 15:45 ✗ killed [C-0124](ideas.md) Transferred query moments beat prompt-tail mask — killed at iter 115 by both voters: E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036 probe of whether ThinK pruning deletes 2-bit key quantization noise (C-0123) …
- 15:37 ⏸ parked [C-0098](ideas.md) Redundant evidence and allocation ranking — evidence: knowledge/claims.jsonl, arXiv:2608.09412, arXiv:2610.26401, arXiv:2503.04388
- 15:37 ⏸ parked [C-0099](ideas.md) Second copy reverses allocation ranking — evidence: arXiv:2608.14191, arXiv:2402.02750
- 15:37 ⏸ parked [C-0100](ideas.md) Redundancy rescues all allocations equally
- 15:37 ⏸ parked [C-0101](ideas.md) Apparent redundancy gain is nearest-copy recency — evidence: arXiv:2503.04388
- 15:08 ▶ ran [E-0037](../experiments/E-0037/poc.md) Transferred query moments versus the same document's full-prompt mask (C-0124) — audit ✓ · Rerun passed all sanity checks (parity out relerr <= 2.2e-4); transfer_vs_full_ratio_cont p64_k2 = 0.998 (CI 0.983-1.015) vs win >=1.08 / kill <=1.03; switch_gain = 0.0059 (CI -0.016-0.028) …
- 15:08 ▼ KILL [E-0037](../experiments/E-0037/poc.md) Transferred query moments versus the same document's full-prompt mask (C-0124) — kill condition met: transfer_vs_full_ratio_cont p64_k2 = 0.9976 (< 1.03: met) · targets C-0124
- 14:39 ▶ ran [E-0030](../experiments/E-0030/poc.md) Are incumbent precision profiles rare under placement sampling? — audit ✓ · Census ran: 0/4096 uniform placements at either cap have a profile as rare as corrected grid or s0le (percentile 0.0, Wilson upper 0.00094); known-answer and byte checks passed.
- 14:23 ▶ ran [E-0027](../experiments/E-0027/poc.md) Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) — audit ✗ · metrics.json and per_unit.jsonl written from fp16 (400 items) and 30-item pilots; contrast is pilot-only (reversal 0, dist_lo 0.117, abs_hi 0.367); outcome I stands, sanity (a) failed
- 13:41 ▶ ran [E-0034](../experiments/E-0034/poc.md) Pooled recovery from half-batch compression search — audit ✗ · No rerun: results unchanged (allocation_cover trails score_rank by -35.4 pp overall and -76.8 pp late; overall_no_advantage=1, both margin indicators=0). The unit-count flag is reported as …
- 13:16 ＋ proposed [C-0126](ideas.md) Pooled allocation coverage improves gain recovery
- 13:14 ＋ proposed [C-0123](ideas.md) Pruning deletes rotated K-quantization noise
- 13:14 ＋ proposed [C-0124](ideas.md) Transferred query moments beat prompt-tail mask
- 13:14 ＋ proposed [C-0125](ideas.md) No pruning-quantization coupling at tested settings
- 13:11 ＋ proposed [C-0122](ideas.md) Skipped positions improve length-transfer ranking
- 13:11 ⚠ not runnable [E-0033](../experiments/E-0033/poc.md) Skipped-position calibration versus ordinary short calibration — audit ✗
- 13:10 ＋ proposed [C-0121](ideas.md) Passage-order evidence predicts allocation rank
- 13:08 ＋ proposed [C-0120](ideas.md) Feasible allocation coverage improves batch yield
- 13:08 ⚠ not runnable [E-0031](../experiments/E-0031/poc.md) Recovering feasible batch improvements at half cost — audit ✗
- 13:04 ⏸ parked [C-0111](ideas.md) Check answer completion before cap hits — E-0029 found 0 of 3178 eligible wrong cap hits scoring correct at the first newline, first sentence end or first 32 tokens, with scorer replay matching on every row.
- 13:03 ▶ ran [E-0029](../experiments/E-0029/poc.md) E-T15b: Archive census of lookup splices and early-correct cap hits — audit ✓ · After the audit fix: 143 verified json_kv splices in the random draws (95/1228 at 5.155, 48/358 at 5.762), 0 in the knapsack rows; 0 of 3162 eligible draw cap hits (16 knapsack) correct at …
- 12:14 ＋ proposed [C-0113](ideas.md) Key packing reverses allocation order
- 12:13 ✗ killed [C-0096](ideas.md) Task-specific allocation gains transfer — killed at iter 85 by both voters: C-0094 (what limits fixed-cost joint compression search) should next test candidate coverage because the locked per-task choices failed their practical transfer …
- 12:06 ▶ ran [E-0025](../experiments/E-0025/poc.md) Do task-specific allocation gains transfer? — audit ✓ · Held-out task-specific minus common at 5.762 GiB = -3.00 pp, 95% [-6.26, +0.26] (n=50 clusters/task) -> KILL; 5.155 GiB +0.33 pp [-3.44, +4.11]; fix round 1 corrected figure labelling only.
- 12:06 ▼ KILL [E-0025](../experiments/E-0025/poc.md) Do task-specific allocation gains transfer? — kill condition met: kill_flag heldout_5.762 = 1 (> 0.5: met) · targets C-0096 (task-specific allocation gains transfer), under C-0094 (what limits fixed-cost joint compression search).
- 11:48 ✗ killed [C-0038](ideas.md) Small pool plus noise hides winners — killed at iter 82 by both voters: Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version …
- 11:48 ⏸ parked [C-0046](ideas.md) Knapsack sits in the far tail
- 11:41 ▶ ran [E-0022](../experiments/E-0022/poc.md) Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of … — audit ✓ · P1 complete (42 configs + 1 repeat, 600 items each): W=0 of 20 at 5.155 and 5.762 GiB (joint bootstrap reproduction 0.9975) -> c0038_refuted_flag=1, c0046_refuted_flag=0 …
- 11:41 ▼ KILL [E-0022](../experiments/E-0022/poc.md) Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of … — kill condition met: c0038_refuted_flag band_uniform = 1 (> 0.5: met) · targets C-0038 (at least 10% of band-feasible configurations are winners), C-0046 (at most 1%); secondary observations for …
- 09:57 ＋ proposed [C-0103](ideas.md) Low-bit weight base floors UUID retrieval
- 09:52 ⚠ not runnable [E-0026](../experiments/E-0026/poc.md) Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB? — audit ✗ · Prereg weight rule cannot be built: all-3-bit weights already exceed the 5.155 GiB cap for both arms (5.568 and 5.289 GiB). A 2→3-bit rule would fix it. No run was started.
- 09:43 ＋ proposed [C-0099](ideas.md) Second copy reverses allocation ranking
- 09:43 ＋ proposed [C-0100](ideas.md) Redundancy rescues all allocations equally
- 09:43 ＋ proposed [C-0101](ideas.md) Apparent redundancy gain is nearest-copy recency
- 08:05 ＋ proposed [C-0096](ideas.md) Task-specific allocation gains transfer
- 07:52 ▶ ran [E-0024](../experiments/E-0024/poc.md) Size a locked comparison at the two target caps — audit ✓ · Using the per-task paired SDs from E-0023, a 2 pp lead with a familywise one-sided alpha of 0.05 over 4 contrasts and at least 80% joint power needs 423 clusters/task at 5.155 GiB and 221 …
- 06:46 ▶ ran [E-0023](../experiments/E-0023/poc.md) Paired scoring of hard-cap grid and knapsack — audit ✓ · Crash (numpy bool in JSON) was in the first known-answer job and was already fixed before the real analysis; the known-answer rerun and the analysis both exited 0, the precheck passes, and …
- 03:51 ✓ supported [C-0073](ideas.md) Grid comparator exceeds memory cap — evidence: context/codex_rounds/R13_review_by_codex.md, E-0021
- 03:43 ▶ ran [E-0021](../experiments/E-0021/poc.md) Replay the grid and lock hard-cap comparators — audit ✓ · Historical grid replay reproduced all 10 archived picks, and all 10 are over their cap (slack -5.5 to -27.3 MB). The hard-cap rule found an eligible grid row at all 12 caps. The figure was …
- 03:43 ▲ PROMOTE [E-0021](../experiments/E-0021/poc.md) Replay the grid and lock hard-cap comparators — every win condition met: feasible_target_count hard_cap_grid vs archived_grid = 2 (> 1.5: met) · targets C-0073 (archived grid comparator exceeds the memory cap)
- 03:11 ✗ killed [C-0039](ideas.md) Error projected onto answer-discriminating directions — killed at iter 52 by both voters: E-0019 refutes C-0039 (knapsack error avoids answer-separating directions) at both target budgets on two 16-document prose sets, E-0018 had no data, and the …
- 03:11 ⏸ parked [C-0057](ideas.md) Current competitors receive extra protection
- 03:11 ⏸ parked [C-0058](ideas.md) Protection follows the leading token
- 03:11 ⏸ parked [C-0059](ideas.md) Protection spans shared plausible tokens
- 03:11 ⏸ parked [C-0060](ideas.md) Confidence strata explain pooled projection
- 03:11 ⏸ parked [C-0061](ideas.md) Document sampling obscures energy orderings
- 03:11 ⏸ parked [C-0062](ideas.md) Extreme observations determine total error
- 03:11 ⏸ parked [C-0063](ideas.md) Knapsack error grows more slowly with context
- 03:11 ⏸ parked [C-0072](ideas.md) Energy orderings disagree across spaces
- 03:10 ⏸ parked [C-0041](ideas.md) Compression corrects FP16 reference errors — The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label …
- 03:10 ⏸ parked [C-0047](ideas.md) Knapsack wins by preserving FP16-correct answers — E-0014's registered falsifier was met on the primary archive frame, but only through zero-width intervals in cells with no discordant items, it was not met in the HELMET-50 sensitivity frame, and the …
- 03:10 ⏸ parked [C-0048](ideas.md) Compression flips close FP16 decisions symmetrically — The zero-GPU archive split in E-0014 could not resolve either claim: FP16-aligned binary items were too few (7 to 50 per HELMET task) to bound the FP16-wrong fraction, no margin cell had full-label …
- 03:09 ⚠ not runnable [E-0020](../experiments/E-0020/poc.md) E-new: Band-uniform memory-feasible sample versus knapsack on a frozen fresh six-task panel … — audit ✗
- 03:07 ✗ refuted [C-0031](ideas.md) Repeated queries narrow archived intervals — Audited experiment E-0004 resampled all rows of each underlying question together (3 seeds x 10,000 replicates) and the lower 95% bound stayed positive at 5.155 GiB (+0.054 macro points, simulation …
- 03:06 ⏸ parked [C-0024](ideas.md) A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 … — evidence: arXiv:2102.09690, arXiv:2309.17249, context/codex_rounds/R17_review_by_codex.md

## 2026-12-03

- 20:53 ＋ proposed [C-0071](ideas.md) Competitor projection merely tracks total error
- 20:53 ＋ proposed [C-0072](ideas.md) Energy orderings disagree across spaces
- 19:04 ⏸ parked [C-0049](ideas.md) Shuffle agreement gap re-reads FP16 fidelity
- 19:04 ⏸ parked [C-0050](ideas.md) Repeated wrong answers carry agreement excess — evidence: E-0015
- 19:04 ⏸ parked [C-0051](ideas.md) Agreement gap concentrated by gold-document position — evidence: E-0015
- 19:04 ⏸ parked [C-0052](ideas.md) Shuffle agreement ranks a uniform configuration pool
- 19:04 ⏸ parked [C-0053](ideas.md) Archived winner more shuffle-stable on same items
- 18:58 ⚠ not runnable [E-0018](../experiments/E-0018/poc.md) Does the current prefix’s competitor set matter? — audit ✗ · Infeasible as registered: 0 eligible prose documents/recipients/donors; E-0011 archive is synthetic with one decision position per prompt order; no jobs run, 0 GPU-h.
- 06:32 ▶ ran [E-0015](../experiments/E-0015/poc.md) Agreement decomposition of E-0012 shuffle outputs — audit ✗ · Audit round 0 fixes applied (reporting only, statistics unchanged): registered predictions 1 met (5.155 GiB SW-SC excess +0.142), 1 missed (cls delta 0.013 vs <0.01), 3 not estimable; FP16 …
- 06:31 ▶ ran [E-0002](../experiments/E-0002/poc.md) Held-out class offsets on archived TREC coarse questions — audit ✗ · Round 2 changed provenance only: the ten SLURM logs are mirrored as .log.txt because the audit bundler drops *.log; the overwritten first FP16 allocation (0.79–0.80 GPU-hours, total about …
- 06:22 ▶ ran [E-0016](../experiments/E-0016/poc.md) Shuffle stability on archived discordant verdict items — audit ✓ · Cancelled unrun by the prereg gate; fix round 1 re-derived the gate from byte-identical E-0012 copies (sha256-matched) with code/verify_gate.py: 0/35 mismatches vs gate_check.json, 3 of 4 …
- 06:04 ▶ ran [E-0011](../experiments/E-0011/poc.md) Answer-direction error at matched decision positions — audit ✓ · Audit fix 1: logs restored as .log.txt copies with a job-by-job provenance table (orphan 03:55 smoke job 1701625 never ran, 0 GPU-h); E-0012 join inputs archived with hashes and fully …
- 06:02 ▶ ran [E-0009](../experiments/E-0009/poc.md) Can a module cutoff predict errors at fixed precision? — audit ✗ · Round 2 (provenance only): recovered ledger rows for jobs 1701667 and 1701694, verbatim squeue/scancel evidence that the nine discovery jobs were cancelled while pending, a requeued first …
- 05:53 ▶ ran [E-0012](../experiments/E-0012/poc.md) Answer stability under answer-preserving shuffles — audit ✗ · Audit fixes: all 10 job logs present and reconciled (arch rows, prompt counts, exit status all consistent); figure redrawn with 0-1 axes; statistics byte-identical (registered metric still …
- 05:49 ＋ proposed [C-0057](ideas.md) Current competitors receive extra protection
- 05:49 ＋ proposed [C-0058](ideas.md) Protection follows the leading token
- 05:49 ＋ proposed [C-0059](ideas.md) Protection spans shared plausible tokens
- 05:49 ＋ proposed [C-0060](ideas.md) Confidence strata explain pooled projection
- 05:49 ＋ proposed [C-0061](ideas.md) Document sampling obscures energy orderings
- 05:49 ＋ proposed [C-0062](ideas.md) Extreme observations determine total error
- 05:49 ＋ proposed [C-0063](ideas.md) Knapsack error grows more slowly with context
- 05:47 ▶ ran [E-0003](../experiments/E-0003/poc.md) Full-budget seed replay in the fixed Qwen3 stage-2 space — audit ✓ · Feasibility gate failed: ledgered seed-0 replay hit 4/50 archived round-1 candidates (an unverified unledgered run hit 5/50, different batch); new seeds hit 8, 5, 0 of 50; affordability not …
- 05:41 ▶ ran [E-0004](../experiments/E-0004/poc.md) Jointly resampling repeated evaluation questions — audit ✓ · Audit fix: all six job logs named in jobs.jsonl exist on disk but were dropped from the audit package by the engine's *.log copy filter; .log.txt copies and a per-entry register check (all …
- 05:36 ▶ ran [E-0010](../experiments/E-0010/poc.md) Historical panel portability and memory eligibility — audit ✓ · Audit round-2 fix: memory_slack.png now plots all four accountings for both arms in aligned panels and names the shared 5.762 GiB KIVI-word cap violation (knapsack +20,660,443 B, s0le …
- 05:07 ⏸ parked [C-0044](ideas.md) Compressed model returns obsolete value
- 05:07 ＋ proposed [C-0054](ideas.md) Position-dependent access captures retrieval queries
- 05:07 ＋ proposed [C-0055](ideas.md) Payload copy corrupted after correct record
- 05:07 ＋ proposed [C-0056](ideas.md) Retrieval contributes little at target budgets
- 05:06 ＋ proposed [C-0049](ideas.md) Shuffle agreement gap re-reads FP16 fidelity
- 05:06 ＋ proposed [C-0050](ideas.md) Repeated wrong answers carry agreement excess
- 05:06 ＋ proposed [C-0051](ideas.md) Agreement gap concentrated by gold-document position
- 05:06 ＋ proposed [C-0052](ideas.md) Shuffle agreement ranks a uniform configuration pool
- 05:06 ＋ proposed [C-0053](ideas.md) Archived winner more shuffle-stable on same items
- 04:41 ＋ proposed [C-0047](ideas.md) Knapsack wins by preserving FP16-correct answers
- 04:41 ＋ proposed [C-0048](ideas.md) Compression flips close FP16 decisions symmetrically
- 04:06 ＋ proposed [C-0046](ideas.md) Knapsack sits in the far tail
- 03:17 ＋ proposed [C-0037](ideas.md) Memory miscounting inflates knapsack advantage
- 03:17 ＋ proposed [C-0038](ideas.md) Small pool plus noise hides winners
- 03:17 ＋ proposed [C-0039](ideas.md) Error projected onto answer-discriminating directions
- 03:17 ＋ proposed [C-0040](ideas.md) Module precision thresholds cause benchmark damage
- 03:17 ＋ proposed [C-0041](ideas.md) Compression corrects FP16 reference errors
- 03:17 ＋ proposed [C-0042](ideas.md) Answer stability under shuffling explains wins
- 03:17 ＋ proposed [C-0043](ideas.md) Compressed keys collide in retrieval
- 03:17 ＋ proposed [C-0044](ideas.md) Compressed model returns obsolete value
- 03:17 ＋ proposed [C-0045](ideas.md) Early stopping after a correct prefix
- 03:17 ⏸ parked [C-0045](ideas.md) Early stopping after a correct prefix
- 02:46 ⏸ parked [C-0022](ideas.md) Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or … — evidence: context/PROJECT_recent.md, arXiv:2308.14508
- 01:36 ＋ proposed [C-0029](ideas.md) Inferred demonstrations hide fresh clusters
- 01:36 ＋ proposed [C-0030](ideas.md) Independent candidates share item failures
- 01:36 ＋ proposed [C-0031](ideas.md) Repeated queries narrow archived intervals
- 01:36 ＋ proposed [C-0032](ideas.md) Calibration draw changes paired advantage
- 01:36 ＋ proposed [C-0033](ideas.md) Search seeds select distinct near-ties
- 01:36 ＋ proposed [C-0034](ideas.md) Key precision predicts retrieval loss

## 2026-12-02

- 13:20 ＋ proposed [C-0022](ideas.md) Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or …
- 13:20 ＋ proposed [C-0023](ideas.md) Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over …
- 13:20 ＋ proposed [C-0024](ideas.md) A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 …
- 13:20 ＋ proposed [C-0025](ideas.md) Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse …
- 13:20 ＋ proposed [C-0026](ideas.md) The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair …
- 13:20 ＋ proposed [C-0027](ideas.md) At a given target budget, more knapsack generations than s0le generations assert the correct RAG …
- 13:20 ＋ proposed [C-0028](ideas.md) Alias handling or incidental substring matches produced the archived knapsack RAG advantage.
- 12:59 ⏸ parked [C-0017](ideas.md) Does a 16K configuration ranking transfer to longer contexts among allocations feasible at each … — evidence: context/LEDGER.md
- 12:59 ⏸ parked [C-0018](ideas.md) Did late J incumbents move substantially in allocation for sub-noise improvements at the target … — evidence: context/LEDGER.md

## Undated (older engine records)

- ＋ proposed C-0012 R16-H1 answer-name preference: s0le's extra ICL errors follow the label STRING rather than the …
