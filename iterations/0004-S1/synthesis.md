I'm writing the merged synthesis now. It addresses each of the eight checker issues.

# Phase C synthesis: iteration 4, Stage S1 (diagnose), main thread

**Summary.** Both candidates propose experiments that need no GPU (graphics processing unit) time and that check the project's archive of earlier runs. The goal is to separate two hypotheses. C-0022 says the prospective verdict is limited because at least one required task has no fresh question clusters left. C-0029 says some clusters were excluded by mistake, because their exposure was inferred from reconstructed prompts rather than witnessed in prompts that were actually run. These are two separate tests, and both hypotheses can be true together. One verified fresh PopQA cluster would show that the inventory contains an error. One fully witnessed task would show that scarcity exists. Each test therefore gets its own decision rule.

The two reviews disagree on which candidate is better. One prefers A for its LongBench arithmetic shortcut and its plan to run grid on the GPU. The other prefers B and calls three of A's rules fatal: inferred-only clearance, count-based exhaustion, and two-budget grid runs. The merged ranking is: (1) a witnessed-exposure audit of PopQA, (2) a bounded certification of task exhaustion with a complete stopping rule, and (3) a retrospective check of whether six tasks reproduce the eight-family result. The proposal to run grid at the two target budgets is kept only in a corrected form and is unranked, because the registered rule needs grid outputs at all ten budgets. Confidence in the ranking is moderate.

Terms used throughout:
- **Question cluster:** a group of benchmark records linked by the registered rules for normalized query text and source-text hash. Clusters are the unit for freshness and for resampling.
- **Fresh:** never exposed in any earlier verdict, diagnostic or calibration run.
- **grid:** the baseline compression configuration, compared alongside the knapsack allocator.
- **s0le:** an archived comparison configuration.
- **Variance-source arm:** an archived independent configuration whose paired contrasts with both knapsack and grid are complete. It is used only to estimate paired variability.

---

## 1. Convergent (both candidates)

- **E-0001's PopQA exclusions are not trustworthy.** E-0001 was the fresh-item inventory and historical-output replay, and its audit failed. Its three PopQA exclusions came from demonstration sets in reconstructed candidate prompts, not from prompts that were observed being run. Their real exposure status is therefore unknown. [OBS:experiment/audit_codex.md]
- **Exposure has to be witnessed, not inferred.** Each cluster gets one of three labels: witnessed exposed, verified fresh, or unresolved. Both candidates also require a fixture with a known answer before the real run. [INFER]
- **C-0014 stays open whatever the inventory shows.** C-0014 asks what effect the prospective joint verdict can resolve against both baselines. It stays open because grid has no HELMET-200 outputs at any budget. [OBS:experiment/audit_codex.md] [OBS:process/directives.md]
- **No GPU is needed for the inventory diagnostics.** Both candidates estimate 0 GPU-hours and a few CPU-hours. [INFER]

## 2. Divergent (one candidate only, kept after review)

- **(B) The PopQA inventory-error test and the exhaustion test are independent, and both can succeed.** The table below gives each its own rule.

  | Test | What decides it | Ledger effect |
  |---|---|---|
  | **T1: PopQA inventory-error test (C-0029)** | ≥1 PopQA cluster is certified fresh. That needs an exact-match witness showing its inferred demonstration was never run, plus full clearance across all manifests. | C-0029 is supported for PopQA, whatever T2 shows. An unresolved cluster elsewhere does not block this. |
  | | All three PopQA clusters have a witnessed exposure | C-0029 is rejected **for PopQA only**. The global claim stays hypothesized, because other tasks have not been traced. |
  | | No cluster is certified and ≥1 is unresolved | C-0029 stays hypothesized, and the unresolved count is published. |
  | **T2: Exhaustion certification (C-0022)** | One required task has a nonempty, independently enumerated source split, with its source revision recorded, and every cluster is witnessed exposed. | C-0022 is supported, whatever T1 shows. |
  | | Every required task, including those outside the bounded search, has ≥1 verified fresh cluster and zero unresolved clusters | C-0022 is falsified. |
  | | The bounded search ends without a certificate and not all required tasks are cleared | C-0022 is left **undecided**. No global falsification follows from a partial search. |

  If all three PopQA exclusions are witnessed, that is a local PopQA finding. It does not refute the inventory-error idea for other tasks. [INFER]
- **(B) Recovering exactly one PopQA cluster does not help estimation.** It corrects the count, but between-cluster variance cannot be estimated from one cluster, so PopQA's outcome stays inconclusive. [OBS:process/directives.md]
- **(B) Fixtures.**
  - A logged prompt plus a rejected reconstruction that differs by one demonstration: only the logged demonstration may receive a witness.
  - An untraceable historical hash: the affected cluster must come out unresolved.
  - Two clusters with two historical rows that both expose the first: equal row counts must still leave the second cluster fresh. This tests the count-based identity bug the audit found.
- **(B) Frozen task order.** The search starts with the provisionally exhausted required task, across all benchmarks, that has the fewest canonical clusters. Ties are broken by task name. If that task cannot be certified, the search moves to the next in the same order. The order is frozen before any outcome is seen.
  - A broader scan of every task with few or no fresh clusters is deferred because of cost. C-0022 needs only one certificate.
  - Cost of this choice: stopping at the first certificate can miss inventory errors in tasks that are never examined. [INFER]
- **(B) Two witness routes.**
  - **Route (a):** a stored prompt text from an executed run contains the item.
  - **Route (b):** a complete historical prompt is reproduced, its hash **exactly matches** the hash of an executed run, and only then is the question or demonstration span located inside it.
  - A reconstruction that only agrees with the run settings (model, task, length, count) is **not** a witness.
  - "Unresolved" is reserved for clusters where neither route works and full clearance also fails. [INFER]
- **(A) LongBench arithmetic pre-check.** If the size of a LongBench task's source pool equals the number of items used, the task is probably exhausted. This is kept only as a cheap screen for ordering the search. It is **not** a certificate, for the reason given in Conflict 1. [INFER]
- **(A) Six-task retrospective (C-0036).** The six tasks that still have fresh clusters are json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77 and clinic150. The question is whether a six-task macro reproduces the sign of the eight-family macro on archived contrasts between knapsack and each other arm, across the 10 budgets.
  - Known-answer check: run the code on all eight families. It must reproduce C-0001 within 0.05 macro points. C-0001 is the archived paired 95% interval for knapsack minus s0le on the eight-family macro, in macro-score points; for example, +0.87 [+0.11, +1.60] at 5.155 GiB.
  - A also reports a hidden trade at 4.548 GiB in that comparison: json_kv about +19 and qasper about −10 per-task score points. These are A's figures and were not re-verified this iteration.
  - Fixes from review (R1 is the first review, R2 the second):
    - **Both R1 and R2** point out that 7/10 agreeing budgets falls between A's two thresholds. The rule needs to say what happens at 7/10.
    - **R2 only** asks that the six-task and eight-family scores be resampled jointly, and that the interval be computed on their *difference*.
    - **R2 only** asks that the six-task weights be specified and that conclusions be limited to the archived configurations and items.
    - **R1 only** asks what this adds beyond C-0008, which already shows a knapsack advantage over FP16 on TREC coarse.
    - **R2 only** notes that C-0008 compares against FP16 (16-bit floating point), so it cannot explain a gain over another compressed arm. [OBS:reviews/R1.md] [OBS:reviews/R2.md]

## 3. Conflicts (not resolved here)

1. **Is LongBench exhausted by arithmetic?**
   - A, backed by R1: if pool size equals used size, the task is exhausted, which supports C-0022 within minutes.
   - R2: duplicate rows can cover the same cluster and leave another one unseen, so a count cannot certify anything.
   - **Cheapest resolution:** a cluster-level witness trace of the smallest LongBench task (B's fixture 3 covers this case). Cost: about 1 CPU-hour, 0 GPU-h.
   - Under the frozen order, LongBench is examined only if it holds the smallest provisionally exhausted task.
2. **Can grid HELMET-200 runs at the two target budgets settle C-0023 or C-0014?**
   - A proposes 16–24 GPU-h at 5.155 and 5.762 GiB. That estimate is speculation; there is no measured wall time behind it.
   - R2 notes the registered rule: the analysis is inconclusive if grid outputs are missing at **any** budget. Two runs would leave eight of the ten comparisons missing. [OBS:experiment/prereg.md]
   - Prospective power also needs verified fresh sample sizes, which the current inventory does not provide.
   - **Cheapest resolution:** read the wall time of one archived knapsack HELMET-200 job (minutes of CPU) and multiply by 10 budgets to cost the full grid run. Then decide on it after T2 has produced verified fresh counts.
3. **Which candidate to prefer.** R1 prefers A and R2 prefers B. This is resolved only by applying the corrections above. No measurement is needed.

## 4. Dropped

- **A's rule "an exclusion that is only inferred means the cluster is fresh."** R2 called it fatal: another prompt could still have exposed the same question. It is replaced by B's full-clearance rule.
- **A's rule "pool minus witnessed count = fresh" as a certificate.** R2 called it fatal because counts are not identities. It is downgraded to a screen.
- **A's refutation rule for C-0023 based on the median arm.** R2 called it fatal. The ledger requires delta80 ≤ 1.0 for **every** variance-source arm, plus a false-loss probability ≤ 0.10. Here delta80 is the margin over the stronger baseline, at both target budgets, that gives 80% joint power.
- **A's fixture 2 (deleting a row ID).** Per R2, the stored prompt can still identify the question, so the expected downgrade need not happen. It is replaced by B's untraceable-hash fixture.

## 5. Ranked shortlist

1. **E-0002 T1: PopQA witnessed-exposure audit.** It has a bounded scope of 3 clusters, takes 0 GPU-h and about 2 CPU-hours, and gives the only direct test of C-0029.
2. **E-0002 T2: bounded exhaustion certificate.** It costs 0 GPU-h and is the decisive positive test for C-0022. It runs alongside T1 as part of the same audit.
3. **Six-task retrospective (C-0036).** It costs 0 GPU-h and about 1 CPU-hour. It informs the PI's six-task decision, with conclusions limited to the archived configurations and items.
4. **Unranked: cost all ten grid HELMET-200 budgets.** This is a prerequisite for C-0014 and C-0023 and should be decided after T2.

R1 also notes that the PI directive of 12-03 asks for S3 (hypothesis generation). These diagnostics are cheap inputs to the S3 design of the verdict under the fresh-item constraint, and they block no other thread.

## 6. Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0036","kind":"question","title":"Six-task subset reproduces eight-family contrasts","statement":"On archived Qwen3-8B 16K verdict outputs, does the knapsack-minus-arm difference on a six-task macro (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150) have the same sign as the eight-family macro difference at each of the 10 budgets?","status":"open","evidence":[{"type":"log","ref":"process/directives.md"}],"parents":["C-0014","C-0001"],"predictions":["The jointly resampled 95% interval of the six-task minus eight-family difference covers zero at both target budgets 5.155 and 5.762 GiB."],"falsified_by":"A sign flip at either target budget, with the jointly resampled difference interval excluding zero, shows that the six-task subset does not preserve the archived knapsack contrast.","source":"A"}
{"op":"update","id":"C-0014","status":"open","notes":"Iter-4: stays open under every inventory outcome. The registered E-0001 rule is inconclusive if grid (the baseline compression configuration) HELMET-200 outputs are missing at any of the 10 budgets; runs at only the two target budgets would leave eight comparisons missing. Open inputs: the GPU cost of all ten grid budgets and verified fresh sample sizes per task from E-0002, the proposed zero-GPU witnessed-exposure archive audit."}
{"op":"update","id":"C-0022","status":"hypothesized","notes":"Iter-4: E-0002 (proposed zero-GPU witnessed-exposure archive audit) supports C-0022 only via one required task with a nonempty, independently enumerated source split, source revision recorded, and a witness for every cluster; global falsification requires verified fresh coverage with zero unresolved clusters in every required task; a bounded search ending without either leaves C-0022 undecided. Count equality (pool size equals used size) is a screen, not a certificate."}
{"op":"update","id":"C-0023","status":"hypothesized","notes":"Iter-4: supported if, with full fresh coverage, delta80 (margin over the stronger baseline at both targets for 80% joint power) exceeds 1.3 macro points for the median variance-source arm (an archived configuration used only to estimate paired variability) or power stays below 80% up to 3.0 points (a lower bound only), or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25; refuted only if delta80 <= 1.0 for every variance-source arm and that probability <= 0.10; anything between is inconclusive. Any new generation must first pass a one-item check matching archived tokens and log-probabilities."}
{"op":"update","id":"C-0029","status":"hypothesized","notes":"Iter-4: tested per task. One PopQA cluster certified fresh (exact-hash witness that its inferred demonstration was never run, plus full clearance) supports C-0029 regardless of the exhaustion test; witnessed exposure of all three PopQA clusters rejects it for PopQA only, not globally. C-0029 and C-0022 can both hold."}
```

```refs-jsonl
{"id":"arXiv:2308.14508","title":"LongBench: A Bilingual, Multitask Benchmark for Long Context Understanding"}
```

~~~prereg
# Preregistration — E-0002 witnessed-exposure archive audit (PopQA trace + bounded exhaustion certificate)

## Question
(T1) Is at least one of the three PopQA clusters excluded by E-0001 genuinely fresh? (T2) Is at least one required task certifiably exhausted?

## Targets
C-0029 (T1), C-0022 (T2). C-0014 stays open under all outcomes.

## Definitions
- Question cluster: records linked by the registered normalized-query and source-text hash rules.
- Witness: (a) a stored prompt text from an executed verdict, diagnostic or calibration run contains the item; or (b) a complete historical prompt is reproduced and its hash exactly matches an executed run's hash, after which the question or demonstration span is located in it. Agreement with model, task, length or count alone is not a witness.
- Certified fresh: no witness, and every plausibly overlapping manifest is cleared (each manifest is either fully scanned, or shown disjoint by source revision or manifest evidence).
- Unresolved: no witness route succeeds and full clearance fails.

## Procedure
1. Freeze the three PopQA cluster IDs and E-0001's rules. For each, attempt witness routes (a) and (b), then clearance.
2. T2 task order (frozen): provisionally exhausted required tasks across all benchmarks (8 LongBench-16K, msmarco rerank, TREC coarse, TREC fine, PopQA), sorted by number of canonical clusters, ties broken by task name. A screen of pool size against used count is recorded but decides nothing.
3. For each task in order: enumerate the source split independently (it must be nonempty, with the revision recorded, LongBench-E aliases included), and map every cluster to a witness. Stop at the first certificate. Report denominator, witnessed, certified-fresh and unresolved counts, and compare them with E-0001.
4. New script under tests/rloop/; never edit e0001_inventory_v2.py. CPU only: 0 GPU-h, about 2–4 CPU-hours.

## Known-answer checks (must pass before the real run)
- F1: logged prompt plus a rejected reconstruction differing by one demonstration: only the logged demonstration is witnessed.
- F2: untraceable historical hash: the affected cluster is unresolved.
- F3: two clusters, two historical rows both exposing cluster 1: cluster 2 is certified fresh.

## Decision rules (independent)
| Test | Outcome | Ledger |
|---|---|---|
| T1 | ≥1 PopQA cluster certified fresh | C-0029 supported for PopQA (after audit); PopQA still "SE not estimable" if only one |
| T1 | All 3 witnessed | C-0029 rejected for PopQA only; global claim stays hypothesized |
| T1 | Otherwise, with ≥1 unresolved | C-0029 hypothesized; unresolved count published |
| T2 | A task certified with every cluster witnessed | C-0022 supported |
| T2 | All required tasks show ≥1 certified fresh cluster and 0 unresolved (requires extending beyond the bounded search) | C-0022 falsified |
| T2 | Search ends with neither | C-0022 undecided; missing revisions or records named |

T1 and T2 can both succeed. Stopping at the first certificate can miss inventory errors in unexamined tasks, which is stated as a limitation.

## Next
Audit, then S3 verdict design under the fresh-item constraint, using the verified counts to cost a ten-budget grid HELMET-200 run.
~~~

~~~brief
**What changed.** The question "is the fresh-item shortage real, or an inventory error?" is now split into two independent zero-GPU tests, and both answers can be "yes" at once.

**Question.** Are there really no unused question clusters left in required tasks (scarcity), or did the earlier inventory (E-0001) wrongly exclude some because it inferred exposure from reconstructed prompts rather than prompts actually run? A question cluster is a group of benchmark records that share a normalized question or source text.

**Result.** Run E-0002, an archive audit with two parts:
- Trace the three disputed PopQA clusters to prompts that were actually run.
- Certify, task by task, whether one required task is fully used. The search starts with the smallest provisionally exhausted task across all benchmarks.

**Why we think so.** This is reasoning only, backed by the failed audit of E-0001. Row counts alone cannot certify exhaustion, because duplicate rows can hide an unseen cluster.

**What would prove it wrong.** Every PopQA cluster is directly witnessed and no task can be certified exhausted.

**Disagreements.** The models disagree on two points. First, whether LongBench can be declared exhausted by arithmetic. Second, whether running grid (the baseline compression configuration) at only the two target memory budgets is useful. The registered rule needs grid HELMET-200 outputs at all ten budgets before the team can test whether a selected configuration beats both baselines.

**Next.** E-0002 needs about 2–4 central processing unit (CPU) hours and 0 graphics processing unit (GPU) hours. The verified counts then feed S3 (hypothesis and verdict design) and the costing of a full ten-budget grid run.
~~~