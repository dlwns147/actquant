**What changed.** E-0029 (a recount of stored lookup failures) was rerun after the audit fix. There are 143 confirmed "splices" in the random-allocation outputs, up from 126 before the fix. There are still 0 wrong answers that hit the response cap after already being correct at an earlier cut-off point.

**What was run.** A computer-processor-only census (no GPU) of the 42 stored E-0022 output files: 20 random bit allocations per budget plus the two knapsack allocations, 25,200 rows in total. A splice is a failed key-value lookup answer that starts with the first 8 characters of the correct value and ends with text found in exactly one other record. Each wrong answer that hit the response cap was re-scored when cut at the first newline, the first sentence end and the first 32 tokens. The knapsack allocation's outputs, counted the same way, are the comparison. The fix treats repeated copies of the same key-value record as one record instead of several.

**Result.** The prediction was more than 0 splices; observed:
- 95 of 1,228 eligible failures (7.7%) at budget 5.155
- 48 of 358 (13.4%) at budget 5.762
- 0 in the knapsack outputs

The prediction was more than 0 early-correct cap hits; observed 0 out of 3,162 eligible random-allocation cases and 0 out of 16 knapsack cases. There is a single census, so seeds do not apply.

**Checks.**
- The known-answer test passed. All 5 fake splices were found, each with the right other record. The new repeated-record case was found. All 5 fake early-correct cap hits were found. None of the 5 clean controls was flagged.
- Re-scoring the full outputs reproduced the stored scores on all 3,178 eligible rows (random plus knapsack).
- The engine's file check passed.

Deviations: the fix itself; round-1 outputs are kept separately.

**Caveats.**
- 16 failures were left out as ambiguous.
- The scorer can in principle turn a wrong answer into a right one when it is shortened, so a 0 was possible to detect. Across 188,622 shortened stored outputs, this never happened.
- The engine's compute log still shows 0.26 GPU-hours for the first sanity job, although it ran without a GPU.

_E-0029 executed by claude. Codex audit: PASSED after 1 round(s); compute 0 GPU-h (self_reported). Interpretation happens in S8._
