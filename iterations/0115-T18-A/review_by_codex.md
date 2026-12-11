I recomputed the results of E-0037 (the ThinK mask-transfer experiment) from the archived per-query errors. The result meets the engine’s **KILL** criterion, and my claim verdict is **refuted** for C-0124’s preregistered advantage over the same document’s full-prompt mask. The full-prompt-to-transferred error ratio was **0.9976** against a kill threshold of **1.03**, and transferring query statistics changed the chosen key precision and pruning depth in **0 of 36 layers**. [OBS:E-0037]

### Decision rule and results

C-0124 (the transferred-query mask advantage) tested whether ThinK could choose better key channels to prune using query second moments from other documents. The locked rule required a full-prompt-to-transferred attention-output error ratio of at least **1.08** at **2-bit keys and 64 pruned channels**, plus at least **5%** lower error from a changed choice under a common byte cap. A ratio at or below **1.03** refuted the preregistered prediction. The engine called **KILL** on the ratio, and the raw data reproduce that call. [OBS:results_inbox/E-0037/prereg.md] [OBS:results_inbox/E-0037/verdict.json] [OBS:E-0037]

There was one deterministic Qwen3-8B run using dataset shuffle seed 1. The first eight `gov_report` documents supplied calibration data. The eight held-out documents below each supplied 64 continuation queries after an 8,192-token prompt. Ratios above one favor transfer. Positive capped error reductions favor transfer over the full-prompt baseline. [OBS:E-0037]

| Held-out document | Full-prompt / transferred error at 2 bits, 64 pruned channels | Capped error reduction |
|---|---:|---:|
| 8 | 1.0170 | +6.34% |
| 9 | 0.9745 | −2.81% |
| 10 | 1.0026 | −1.40% |
| 11 | 0.9635 | +2.30% |
| 12 | 1.0149 | +1.85% |
| 13 | 1.0118 | +1.16% |
| 14 | 1.0363 | −2.17% |
| 15 | 0.9795 | −2.74% |
| Document mean ± sample standard deviation | 1.0000 ± 0.0250 | +0.32% ± 3.20 percentage points |
| Preregistered aggregate, with paired 95% bootstrap interval | 0.9976 [0.9834, 1.0148] | +0.59% [−1.64%, +2.83%] |

The primary aggregate pools document errors within each layer before taking the median across layers. The intervals use 1,000 paired document resamples. Leaving out any one evaluation document gave a ratio between **0.9920 and 1.0024**, still below the kill threshold. Under the modeled cap of **3,656,448 key-cache bytes per layer**, every mask source chose 3-bit keys with 16 channels pruned in 13 layers and 4-bit keys with 32 channels pruned in 23 layers. The **0.59%** reduction came entirely from changing the mask at fixed choices. The executor’s numerical report agrees with the recomputation. [OBS:E-0037] [OBS:results_inbox/E-0037/exec_report.md]

### Sanity checks and scope

The corrected run passed all three checks. The unpruned 16-bit key control gave zero error. The cache parity check matched masks and keys at layers 0, 17 and 35, with a maximum relative attention-output discrepancy of **0.000216** against a **0.001** limit. Both scorers selected channels **3 and 6**, the optimum among all 28 planted masks. The initial replay failed parity when it used raw value tensors. The corrected run modeled the cache’s rotated 16-bit value round-trip outside the residual window. Recomputing the primary ratio from the corrected archive’s raw-value sensitivity array gave **0.9975**, so that implementation choice did not drive the kill. [OBS:E-0037] [OBS:results_inbox/E-0037/audit_codex.md]

The claim ledger still names the last-32-query mask as the comparator. The locked full-prompt comparison governs the verdict. Against the last-32-query mask, the error ratio was **0.9872** at 2 bits and 64 pruned channels, while transfer reduced capped error by **4.65%** at the shared choices. That secondary comparison also mixes scoring precisions. The generality of the result remains open because the run used one donor split, one corpus, and layer-local replay with unquantized upstream cache inputs. [OBS:knowledge/claims.jsonl] [OBS:E-0037] [INFER]

Keep E-0036 (the pending final-mask ablation) running. It directly tests C-0123 (whether the final mask removes enough rotated key-quantization noise to change the preferred allocation). C-0125 (broad independence of pruning and quantization) also remains open. If the ablation finds an allocation effect, the cheapest follow-up is to replay the frozen choices on fresh calibration and evaluation documents under a cap fixed in advance. Score both choices with each mask source so that a mask improvement and an allocation improvement can be measured separately. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0036/prereg.md] [OBS:knowledge/claims.jsonl] [INFER]

```verdict
pass: true
claims:
  C-0124: refuted
issues:
  - issue: "The ledger names the last-32-query mask, while the locked decision rule names the full-prompt mask. The reported switch gain also includes mask-only improvements, and all 36 allocation choices were identical."
    counter_proposal: "Record the full-prompt refutation and retain the last-32-query contrast as secondary evidence. If the pending final-mask ablation finds an allocation effect, score both frozen allocations under each mask source on fresh documents at a preregistered byte cap."
    severity: minor
```