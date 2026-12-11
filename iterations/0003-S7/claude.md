I ran E-0001, and the result is outcome **I (inconclusive)**. The decision is set by missing inputs, not by the power simulation, so that simulation was not run. GPU use was 0. The prereg is unchanged and still matches its hash lock.

**Why outcome I.** The prereg checks outcome I first, and two of its conditions hold:
- **No grid verdict outputs.** Grid was never run on HELMET-200 at any of the 10 budgets. It has only HELMET-50 + LongBench-16K.
- **No complete variance-source arm.** No independent arm has a full comparison against both knapsack and grid on HELMET-200 + LongBench-16K at all 10 budgets. s0le has one against the knapsack only, at 4.548 / 5.155 / 5.357 / 5.762. sgap has one at 5.357, because its config there is s0le's. The knapsack itself has HELMET-200 only at those four budgets.

**Fresh-item inventory.** I counted exposure across all models, lengths and stored manifests.
- **0 eligible fresh clusters:**
  - msmarco (all 41 queries used);
  - TREC coarse and fine (all 500 questions used);
  - all 8 LongBench tasks. Earlier Llama and Qwen2.5 runs consumed the LongBench-E splits, and qmsum has no LongBench-E split.
- **Hundreds to thousands eligible:** json_kv 373, the three KILT RAG tasks 753–792, banking77 2,375, clinic150 2,392.
- **popqa:** 3 eligible, all of which appear as in-prompt examples.
- **Unresolved provenance:** 0 rows.

The item-limited condition (outcome B) therefore also holds for 11 required tasks, but I comes first in the prereg order.

**Replay checks.**
- All 850 stored HELMET files of the 7 arms rescore exactly against rebuilt prompts, and every LongBench file rescores exactly.
- C-0001's four intervals reproduce within 0.005.
- An arm compared with itself gives exactly 0.
- 110 pairs were audited, 0 disqualified. Gold-span log-probs exist only for s0le vs knapsack on HELMET-200.

**Things that went wrong or differ from the prereg:**
- **CPU overrun:** 6.71 job-hours against the prereg's 4 h. Most of it went to HELMET's slow prompt rebuilding for the RAG tasks, a poorly ordered search in my rescoring step, and two crashed smoke runs.
- **Added exploratory simulation, outside the decision rule.** Because the primary simulation could not run, I ran the same code on the only complete data (HELMET-50 + LongBench-16K, resampled at full verdict size). It is labelled exploratory. Its sanity checks:
  - Recentring and seed agreement pass.
  - The planted-arm check fails narrowly: the simulated pass rate differs from the analytic one by up to 0.0513 against a 0.05 tolerance.
- **Proxy results.** The margin needed for 80% power ranges from 1.39 to 1.76 macro points across the five arms. The chance of a false loss when the pick ties the stronger baseline is 0.03–0.05. Every seed classifies as C. The simple independence baseline gives 1.32.
- **popqa caveat.** My fast row-selection shortcut mismatches HELMET's loader for popqa. Its exposure at lengths other than 16K may be mis-keyed.
- **Smoke tests** used a two-task mode rather than one item.

The scripts are new files under `search/tests/rloop/`. I also added the dated pointer line to `search/PROJECT.md` that the PI's directive requires.

Files are in `experiments/E-0001/`:
- exec_report.md
- results/summary.md
- results/audit.json
- results/inventory.json

```exec-report
status: done
gpu_h_used: 0.0
results_dir: experiments/E-0001/results
sanity_test_passed: false
deviations:
  - "D1: exploratory operating characteristic added (HELMET-50 + LB16K residuals, HELMET-200 + LB16K verdict size); not part of the decision; the only place KA4-KA6 were exercised because outcome I stopped the primary simulation"
  - "KA5 (planted synthetic arm vs MVN) failed on the exploratory proxy: max |sim - MVN| = 0.0513 > 0.05; KA1, KA2 (exact rescoring + C-0001 within 0.005), KA3, KA4 and KA6 passed"
  - "D2: CPU budget exceeded: 6.71 measured job-wall-hours on 4-CPU cpu-max10 jobs vs prereg 'CPU <= 4 h' (HELMET RAG prompt rebuilds, a suboptimal rescoring candidate order, two crashed smoke jobs); GPU 0"
  - "D3: smoke tests used a 2-HELMET + 2-LongBench-task SMOKE mode (audit: --smoke --R 200) instead of one item"
  - "D4: implementation choices left open by the prereg: HELMET rows keyed by prompt hash (C-0001 convention); LongBench resampling units are items while inventory clusters are document/query unions; exposure counted across all models and lengths; 'discordant' = any score difference; analytic MVN probability by 1e6-draw Monte Carlo with fixed sigma; gap CI by cluster bootstrap; TREC coarse+fine resampled as one group (directive fix 1); alignment checked before discordant() (directive fix 2)"
  - "D5: popqa light selection replication mismatched HELMET's loader (3/33 checks); popqa exposure keys at lengths other than 16K may be mis-keyed"
changed_files_outside_experiment:
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0001_inventory.py
  - /login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0001_audit.py
  - /login2-data/leesangjun/SJ/actquant/search/PROJECT.md
summary: "Ordered outcome I: grid has no HELMET-200 verdict outputs at any budget and no independent arm is complete vs both comparators on HELMET-200+LB16K; inventory finds 0 eligible fresh clusters in msmarco, TREC coarse/fine and all 8 LongBench tasks (B condition, superseded by I) and 373-2392 in json_kv/KILT RAG/banking77/clinic150; 850/850 archived HELMET files rescore exactly; exploratory HELMET-50 proxy gives delta80 1.39-1.76 and false-loss 0.03-0.05 (KA5 failed at 0.0513)."
```