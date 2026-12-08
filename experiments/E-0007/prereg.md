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
