**Remove the 32 forced FP16 heads at 7 MB and retain 3-bit as an available width.** The controlled comparison supports this decision on both tasks. The main opportunity is reducing generations that exhaust the token budget.

I independently counted the saved per-item scores and verified that all 634 item ID and seed combinations occur across eight arms.

| Allocation | MATH /88 | Zebra /546 | Pooled |
|---|---:|---:|---:|
| G7 published rule | 29 | 132 | 25.4% |
| G7M3 | 22 | 93 | 18.1% |
| F3, original FP16 heads retained | 27 | 119 | 23.0% |
| DPM4, reserve removed | 45 | 364 | 64.5% |
| DB7, reserve removed with 3-bit | 51 | 377 | 67.5% |
| G7M3 + quad | 55 | 158 | 33.6% |
| HX1017 + quad | 62 | 469 | 83.8% |

The decisive comparison is F3 → DB7, which holds the width menu and byte-aware optimizer fixed. Removing the reservation gains 24/88 MATH and 258/546 Zebra, while cap hits fall from 479 to 199 overall. Adding 3-bit with the original reservation fixed loses 15/634. The reported paired intervals support reservation dominance on both tasks.

The quad result also survives the most generous formatting correction. Of 228 finished Zebra errors, 223 lack a scorer-recognized solution. The earlier text inspection identifies approximately 215 missing or malformed outputs. Even crediting all 228 yields 386/546, still 83 answers behind HX1017. Further formatting analysis cannot reverse this comparison.

I verified the width histograms, byte accounting, scoring logic and saved confidence intervals. I did not rerun the bootstrap or independently decode the malformed answers, consistent with the read-only instruction. The conclusion applies to this budget and evaluation population. The independent benefit of 3-bit remains unresolved.

```text
learned: At 7 MB, removing G7's forced FP16 reservation dominates adding 3-bit on both tasks. The independent 3-bit benefit remains unresolved.
next: Retain reservation-free allocation and continue investigating the remaining HX1017-to-exact gap. Keep cost-model claims separate.
evidence: Cluster E-0189/results/pu_{n-F3,n-DB7}_{math,zebra}.jsonl:1–88/1–546 give (51−27)/88 = 27.27 pp and (377−119)/546 = 47.25 pp. code/score189.py:23–30 defines the paired contrasts. results/score189.json:418–422,759–763 gives RESERVE−WIDTH intervals [13.64,45.45] and [43.22,56.04].
settle_by: none
verdict: consistent
level: recomputed
```