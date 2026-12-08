# Candidates (idea board, second gate)

## K7
- question: In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears.
- predictions: ['With FP V and s0le-5.155 weights on 16 gov_report documents at 8K context, one prune depth per layer chosen at 2 bits on documents 0-7 gives, on documents 8-15, at least 12 of 36 layers with 2-bit error at most 0.90 times the p=0 error, no improvement at 4 bits, and no 10% improvement when the final mask is disabled.']
- falsified_by: Three or fewer of 36 layers meet the strict criterion (2-bit gain of at least 10%, no 4-bit gain, gain lost with the final mask off).
- notes: Iter 104 (T18 P, after gate): re-preregistered as a frozen common-byte-cap comparison of a joint bit-and-depth choice against a depth-from-4-bit policy, with the final mask on versus off as the mechanism test; the strict-layer count is secondary. Reasoning only.


## K10
- question: On Qwen3-8B at 16K tokens, memory-matched allocations that keep most weight layers at 2 bits at the 5.155 GiB cap answer fewer than 15 percent or more than 85 percent of UUID key-value lookups correctly with one gold copy, so exact-match accuracy cannot resolve a ranking interaction there.
- predictions: ['In a 30-item pilot with one gold copy, at least one of the weight-lean and cache-lean allocations at 5.155 GiB has mean exact match below 0.15 or above 0.85.']
- falsified_by: Both allocations at 5.155 GiB have mean single-copy exact match between 0.15 and 0.85 on the 30-item pilot.
- notes: 


## K11
- question: On Qwen3-8B 16K key-value retrieval, the worse compressed configuration selects the correct record and emits its record-identifying token but then corrupts the multi-token copy of the value, producing near-miss answers with a wrong suffix.
- predictions: ['In a synthetic probe with exchanged payloads, the excess failures follow the difficult payload across keys and positions, the generated answer contains the correct identifying token followed by an incorrect suffix, and the correct suffix token loses logit support relative to the strongest alternative when both configurations are given the same correct prefix.', "In archived json_kv generations, the excess wrong answers of the worse configuration share a correct prefix with the gold payload and are closer in edit distance to the gold payload than to any other record's payload."]
- falsified_by: The worse configuration consistently emits the rival record's entire value with its first error at the record-identifying token and shows no conditional suffix logit deficit after a correct prefix, or its excess wrong answers are no closer to the gold payload than to other records' payloads.
- notes: Iter 82 A: E-0022 observational row met: 70.3% of 1,602 failed json_kv outputs of band-uniform draws are near-miss copies of the gold value; no payload-exchange test, so status unchanged.


## K17
- question: Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16.
- predictions: ['Positive lower bound on the pairwise log-odds AUROC change, knapsack minus FP16, at 5.762 on P-verdict, with the same direction at 5.155 and under renaming.']
- falsified_by: The AUROC change has an upper bound at or below zero, or lies within the +/-0.02 equivalence margin.
- notes: Iter-6 synthesis (thread T02): C-0025 (compression improves within-pair question ordering on TREC coarse vs FP16) is tested by a six-class terminated-label scoring of the 175 archived TREC coarse questions x 4 R17 label maps on L40S, contrasting the knapsack with FP16 pass 1 at 5.762 GiB (primary) a


## K18
- question: Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25.
- predictions: ['delta80 > 1.3 (or censored) for the median variance-source arm, or false-loss probability > 0.25.']
- falsified_by: delta80 <= 1.0 for every variance-source arm and false-loss probability <= 0.10 under the primary gap scenario.
- notes: E-0004 shows question-level dependence inflates paired macro variance by at most about 8% at the target budgets on the historical panel (query/row variance ratio 1.08 at 5.155, 0.99 at 5.762 GiB); any power limit must come from per-item variance and fresh-item counts rather than clustering.

