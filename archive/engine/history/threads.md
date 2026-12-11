# Research threads

One card per problem: gap → key hypothesis → test → PoC → result. [← research status](../HISTORY.md)

## ▶ What limits fixed-cost joint compression search

`Gap ✓ ─ Key hypothesis ✗ ─ Test ◐ ─ PoC ◐ ─ Result ○`

| | |
|---|---|
| **Gap** | At a fixed full-document evaluation budget and hard memory cap, it is open whether joint weight, cache and channel-pruning search loses downstream quality through limited candidate proposal coverage, unstable calibration comparisons or a stable calibration objective that misorders candidates on fresh tasks.<br><sub>C-0094 · From C-0003 On the five knapsack-independent arms with verdicts (s0le, rjsd, sgap, genome, cpf), even a benchmark oracle finishes -1.01 / -0.92 macro behind the knapsack at 5.155 / 5.762: no selector over the existing pool can beat the knapsack there. · source `arXiv:2410.14649`, `arXiv:1902.09635`, `/login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `/login2-data/leesangjun/SJ/actquant/twin/codex/R14_codex.md` · iter 69</sub> |
| **Key hypothesis** | none yet |
| **PoC** | **C-0134 Dependency-guided placement at fixed precision counts** — not tested yet<br>For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, ranking count-preserving joint compression moves by measured producer–consumer dependence yields a locked pick at least two fresh six-task percentage points better than a depth- and role-matched operator with the same actual bytes and full-document evaluation count.<br><sub>E-0030 · audit ✓ · [PoC page](../experiments/E-0030/poc.md)</sub> |
| **Running** | **T13** What limits fixed-cost joint compression search — A analyze results · E-0039 |
| **Model usage** | Claude 17 calls · ≈$10.50 · 8.69M tok | Codex 24 calls (6.2-sol 17 · 6.2-astra 5 · 6-luna 2) · 1.35M fresh of 15.95M tok |
| **Latest change** | Nothing about the result changed. The reported crash came from the engine's first automatic try of the one-item command, which ran before the script existed. The registered command now runs cleanly.<br><sub>iter 130 · S7 run experiment</sub> |

## ▶ Search-METHOD gap (efficiency): 162/200 stage-2 batches impr

`Gap ✓ ─ Key hypothesis ◐ ─ Test ◐ ─ PoC ◐ ─ Result ○`

| | |
|---|---|
| **Gap** | Search-METHOD gap (efficiency): 162/200 stage-2 batches improved no budget and target picks came late (rounds 149-174). Find, in the literature and in the archive traces, why the current multi-budget search wastes evaluations in the joint W/KV/pruning space, and derive a search method with a stated theoretical property (e.g. convergence or regret under the hard memory constraint) that reaches the same or better metric per evaluation. Not a knapsack derivative; test against the archive search at equal evaluations.<br><sub>C-0114 · iter 89</sub> |
| **Key hypothesis** | **C-0126 Pooled allocation coverage improves gain recovery** — not tested yet<br>On the logged Qwen3-8B joint compression search, evaluating 25 of each 50 proposals selected by cap-feasible allocation coverage recovers at least 10 percentage points more available calibration gain than the strongest equal-count rival across ten memory caps, both overall and in rounds 100–200, including after any single-round deletion.<br><sub>other hypotheses: not tested yet 1 · why this one: The allocation coverage prediction met its numerical kill rule, and the exploratory advantage of selecting proposals close to a memory cap needs a frozen test on a separate trajectory.</sub> |
| **Test** | **E-0034** Pooled recovery from half-batch compression search — audit ✗ · [PoC page](../experiments/E-0034/poc.md)<br><sub>No rerun: results unchanged (allocation_cover trails score_rank by -35.4 pp overall and -76.8 pp late; overall_no_advantage=1, both margin indicators=0). The unit-count flag is reported as a deviation; the registered design has one trace and one pooled value per indicator.</sub> |
| **PoC** | **C-0139 Batch gain at deployment caps** — not tested yet<br>Greedy selection by joint forecast improvement at hard deployment caps recovers late feasible calibration targets with fewer complete evaluations than equal-count singleton, byte-only, or resource-axis selection on fixed joint compression proposal streams.<br><sub>E-0040 · audit ✓ · [PoC page](../experiments/E-0040/poc.md)</sub> |
| **Running** | **T16** Search-METHOD gap (efficiency): 162/200 stage-2 batches impr — A analyze results · E-0041 |
| **Model usage** | Claude 13 calls · ≈$16.49 · 8.45M tok | Codex 11 calls (6.2-sol 9 · 6.2-astra 1 · 6-luna 1) · 644.3k fresh of 8.73M tok |
| **Latest change** | Nothing new was measured. E-0041 (one-edit repair from the next larger memory cap) still has 0 matched pairs in 798 round-and-cap slots. This round fixed only how the withheld decision values are recorded, so the engine's file check passes.<br><sub>iter 132 · S7 run experiment</sub> |

## ▶ Shared key scales and allocation ranking

`Gap ✓ ─ Key hypothesis ◐ ─ Test ✓ ─ PoC ○ ─ Result ○`

| | |
|---|---|
| **Gap** | It is open whether an irrelevant span sharing a key-cache quantization scale with fixed evidence can repeatedly reverse complete-answer ordering between memory-matched, intact long-context allocations of weight precision, cache settings, and key-channel pruning.<br><sub>C-0108 · From C-0011 Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?; C-0038 Small pool plus noise hides winners; C-0104 Band-uniform draws lose broadly to knapsack · source `arXiv:2505.10938`, `arXiv:2612.03029`, `arXiv:2612.04275`, `knowledge/graveyard.jsonl`, `/login2-data/leesangjun/SJ/actquant/twin/codex/R15_review_by_codex.md` · iter 83</sub> |
| **Key hypothesis** | **C-0113 Key packing reverses allocation order** — not tested yet<br>On Qwen3-8B at 16K tokens and 5.762 GiB, with the tokenized prompt held fixed, moving an extreme-key-range span into the same key quantization block as a lookup record's answer reverses the complete-answer exact-match ordering of a byte-matched 2-bit-key allocation and a 4-bit-key allocation by at least 10 percentage points on each side, because the shared per-channel range coarsens the evidence keys.<br><sub>why this one: Only the packing-reversal screen can show that key-block sharing matters for ranking allocations, which is the thread's route to a new search metric.</sub> |
| **Test** | **E-0028** E-T15a: Packing-swap reversal screen for one allocation pair — audit ✓ · [PoC page](../experiments/E-0028/poc.md)<br><sub>Destination-aware donors, 100 items: exposure ratio 1.139 (needed >2; first ten 1.136); exact match key_rich 97/97/97% vs key_lean 80/80/74% (native/apart/together); S=-17 points, simultaneous 95% lower bound -26.0; kill row inapplicable; FP16 99%; all sanity tests passed; precheck OK</sub> |
| **Running** | **T15** Shared key scales and allocation ranking — A analyze results · E-0029 |
| **Model usage** | Claude 7 calls · ≈$18.89 · 6.43M tok | Codex 6 calls (6.2-sol 6) · 482.7k fresh of 4.99M tok |
| **Latest change** | E-0028 (packing-swap reversal screen) was rerun with the keys to move chosen specifically to widen the answer block's key range. The best widening this achieved was 1.139 times, against a required 2 times. The 2-bit-key allocation stayed behind the 4-bit-key allocation in every layout.<br><sub>iter 133 · S7 run experiment</sub> |

## ▶ Pruning-axis coupling gap: ThinK channel pruning and K/V qua

`Gap ✓ ─ Key hypothesis ◐ ─ Test ✓ ─ PoC ○ ─ Result ○`

| | |
|---|---|
| **Gap** | Pruning-axis coupling gap: ThinK channel pruning and K/V quantization both perturb attention logits; find (literature + measurement) a theory of how they compound per layer and whether a search metric or search move that respects this coupling changes which configurations win at equal memory (no loss additivity or decomposition analysis, charter §3). The axis is in the charter but no thread studies it.<br><sub>C-0116 · iter 89</sub> |
| **Key hypothesis** | **C-0123 Pruning deletes rotated K-quantization noise** — not tested yet<br>In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears.<br><sub>other hypotheses: ✗ killed 1, not tested yet 1 · why this one: Transferred query statistics were ruled out by E-0037; whether pruning deletes 2-bit key quantization noise and changes an allocation (the running E-0036) now decides whether this thread has anything left.</sub> |
| **Test** | **E-0036** Final-mask noise deletion as an allocation choice (C-0123) — audit ✓ · [PoC page](../experiments/E-0036/poc.md)<br><sub>Reported crash is the early one-item job 1717990 (probe file not yet written, rc 2); file now exists and all later jobs, including the full run 1719997, exited 0; no rerun needed, results unchanged (joint gain 0.545 mask on, 0.538 mask off).</sub> |
| **Running** | **T18** Pruning-axis coupling gap: ThinK channel pruning and K/V qua — A analyze results · E-0037 |
| **Model usage** | Claude 13 calls · ≈$11.80 · 11.92M tok | Codex 6 calls (6.2-sol 5 · 6.2-astra 1) · 378.1k fresh of 4.13M tok |
| **Latest change** | Nothing new was measured. The crash in this fix round is an old failure that has already been resolved.<br><sub>iter 135 · S7 run experiment</sub> |

## ▶ Length-transfer gap: the procedure must hold for every lengt

`Gap ✓ ─ Key hypothesis ◐ ─ Test ◐ ─ PoC ○ ─ Result ○`

| | |
|---|---|
| **Gap** | Length-transfer gap: the procedure must hold for every length (1K-1M); Llama's lead grows 16K->64K, Qwen3 loses recall at 32K and every 128K pick overspent. Find whether a search metric measured at a short length predicts the configuration ranking at longer lengths, and derive from theory what must be measured so one procedure transfers across lengths.<br><sub>C-0117 · iter 89</sub> |
| **Key hypothesis** | **C-0122 Skipped positions improve length-transfer ranking** — not tested yet<br>For a frozen byte-matched pool of eight Qwen3-8B joint compression allocations at 5.762 GiB, calibrating with skipped rotary positions improves agreement with the dense 24,576-token synthetic retrieval ranking and improves the selected allocation's exact-match accuracy relative to ordinary short calibration.<br><sub>why this one: Skipped-position calibration directly tests whether inexpensive short prompts can select a better compression allocation for longer contexts.</sub> |
| **Test** | **E-0035** Skipped-position calibration transfer — not run yet · [PoC page](../experiments/E-0035/poc.md) |
| **Running** | **T19** Length-transfer gap: the procedure must hold for every lengt — A analyze results · E-0035 |
| **Model usage** | Claude 1 calls · ≈$0.29 · 473.5k tok | Codex 4 calls (6.2-sol 3 · 6.2-astra 1) · 254.9k fresh of 2.67M tok |
| **Latest change** | The input checker now accepts the host paths for the replacement of E-0033 (the skipped-position calibration test), and the automatic smoke command has code it can run as soon as the ticket is created.<br><sub>iter 103 · D design experiment</sub> |

## ▶ Search-METRIC gap (decision level): every fidelity-to-FP16 r

`Gap ✓ ─ Key hypothesis ◐ ─ Test ✓ ─ PoC ○ ─ Result ○`

| | |
|---|---|
| **Gap** | Search-METRIC gap (decision level): every fidelity-to-FP16 reading on prose ranks the knapsack below s0le although the knapsack wins, and errors are decision errors in answer identity (R17, ICL 38 vs 5). Find whether a benchmark-free metric derived from a theory of how quantization error changes discrete decisions (not J, not a graveyard item) ranks intact configurations as the verdict does; calibration only on non-verdict data.<br><sub>C-0115 · iter 89</sub> |
| **Key hypothesis** | **C-0121 Passage-order evidence predicts allocation rank** — not tested yet<br>Among intact memory-feasible Qwen3-8B allocations in the historical four-budget panel, a counterbalanced passage-order score under long-context cache use ranks benchmark decisions better than prose Jensen–Shannon divergence from FP16 and improves ranking on copying and question-answering tasks. |
| **Test** | **E-0032** Long-context passage-order ranking against measured prose divergence — audit ✓ · [PoC page](../experiments/E-0032/poc.md)<br><sub>Reported crash (__file__ NameError in diagnostic job c6ce97) was already fixed and rerun (job 35a886 rc 0); no new change, results unchanged: float16 reference gate fails (0.984 > 0.97, HOLD), gain -0.022, no win or kill row passes.</sub> |
| **Running** | **T17** Search-METRIC gap (decision level): every fidelity-to-FP16 r — A analyze results · E-0032 |
| **Model usage** | Claude 5 calls · ≈$10.96 · 6.15M tok | Codex 4 calls (6.2-sol 3 · 6.2-astra 1) · 268.2k fresh of 3.15M tok |
| **Latest change** | Nothing new. The reported crash was in a diagnostic script from the previous round and had already been fixed and rerun successfully.<br><sub>iter 134 · S7 run experiment</sub> |

## ▶ Reconcile shuffle experiment audit status

`Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`

| | |
|---|---|
| **Gap** | The E-0012 shuffle-agreement experiment has a passing narrative verdict and a failing machine audit record, requiring verification of the authoritative disposition before the experiment receives formal evidentiary credit.<br><sub>C-0093 · From C-0011 Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?; C-0042 Answer stability under shuffling explains wins; C-0068 Synthetic code-word lookup scores a preamble token; C-0074 Complete-answer readout of lookup edge · source `experiment/audit_codex.md`, `experiment/audit.json`, `/login2-data/leesangjun/SJ/actquant/twin/codex/R15_review_by_codex.md` · iter 69</sub> |
| **Key hypothesis** | none yet |
| **Model usage** | Claude 4 calls · ≈$1.72 · 2.49M tok | Codex 8 calls (6.2-sol 8) · 977.5k fresh of 13.25M tok |
| **Latest change** | The draft’s four questions narrowed to one research gap about shared cache values, plus checks that belong to existing work.<br><sub>iter 117 · S2 find problems</sub> |

## Waiting

- **Verify verdict cache commit boundary** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`
- **Trace decisive value-cache migration** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`
- **Trace wrong-record suffixes in lookup outputs** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`
- **Inventory upgrade-compatible allocation pairs** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`
- **Classify stored answer failures** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`
- **Grid comparator exceeds memory cap** `Gap ✓ ─ Key hypothesis ○ ─ Test ○ ─ PoC ○ ─ Result ○`

## Finished or stopped

- Shared value errors and allocation ranking (stopped)
- Redundant evidence and allocation ranking (stopped)
- Check answer completion before cap hits (stopped)

## Next steps

- **main** → S2 find problems · C-0074 (Complete-answer readout of lookup edge), C-0093 (Reconcile shuffle experiment audit status)<br><sub>codex: Document the limit of the archived lookup comparison (C-0074) and reconcile the shuffle audit with its locked question (C-0093), while the shared-value allocation-ranking question (C-0136) moves to independent design.</sub>
- **T13 What limits fixed-cost joint compression search** → A analyze results · C-0134 (Dependency-guided placement at fixed precision counts), C-0135 (Compound byte-balanced compression exchanges)
- **T15 Shared key scales and allocation ranking** → A analyze results · C-0113 (Key packing reverses allocation order)
- **T16 Search-METHOD gap (efficiency): 162/200 stage-2 batches impr** → A analyze results · C-0139 (Batch gain at deployment caps), C-0140 (One-edit repair from larger cap)
- **T17 Search-METRIC gap (decision level): every fidelity-to-FP16 r** → A analyze results · C-0121 (Passage-order evidence predicts allocation rank)
- **T18 Pruning-axis coupling gap: ThinK channel pruning and K/V qua** → A analyze results · C-0123 (Pruning deletes rotated K-quantization noise), C-0125 (No pruning-quantization coupling at tested settings)
- **T19 Length-transfer gap: the procedure must hold for every lengt** → A analyze results · C-0122 (Skipped positions improve length-transfer ranking)<br><sub>codex: Queue the repaired test of C-0122 (skipped-position ranking transfer) and analyze the paired dense results after the one-query checks and audit.</sub>
