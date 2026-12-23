A) (1) Drop 128 MB as the first test, but 0.6 points is a reference gap, not a ceiling. Moreover, S7/KV3 itself overflows on 7.4%.

(2) The critical error is feasibility. Worst-case length is 16,384 + 1,543 = 17,927 cached tokens. S7/KV2 requires 98,007,616 bytes. At 96 MB, 37 Zebra runs already overflow under static S7/KV2. All scored zero, so truncating preserves its observed score but violates the full-length requirement. The proposed dynamic plan has the same problem.

(3) The pooled gap conceals task heterogeneity. Whole-run comparisons cannot identify the marginal damage of a late state switch. Also, bound.py indexes by ID alone, so additional seeds with repeated IDs would be overwritten.

(4) Delaying compression is sensible under pathwise monotonicity and costless conversion. Greedy ordering is not generally optimal. Requantization compounds errors, state errors propagate, and narrowing KV also reduces future allocation. Decisions interact.

(5) Both rivals are necessary, subject to identical peak-byte accounting, including conversion scratch.

B) Run 99 MB, 16,384 generated, no eviction. Under bound.py accounting, fork S7/KV3 at 12,560 cached tokens. Reuse the frozen S7/KV2 static and unrestricted S7/KV3 results. Replay saved prefixes with matched sampling RNG, then compare bulk KV3→2 against progressive KV narrowing with S7 fixed. Actually requantize existing entries.

I checked the underlying rows. Only 88 prefixes remain open (18 MATH, 70 Zebra), with 536 correct already secured versus 534 static. Thus beating static alone proves remarkably little. Require at least 20 additional correct to recover over 60% of the unrestricted advantage. Compare the dynamic arms paired, reporting task-specific results and peak bytes.

Both continuations total at most 830k generated tokens. Time a pilot including replay, then stratified-subsample and reweight if necessary to stay within three GPU-hours.

C) Joint allocation wins if temporarily protecting sensitive Zebra state groups outweighs earlier KV compression, or cheap state groups can release bytes that preserve sensitive KV. Test against the strongest fixed-state progressive policy. The pooled gap establishes neither outcome.

D) Measure cumulative teacher-forced next-token KL against the unchanged fork over representative remaining suffixes, divided by freed bytes, including subsequent narrower writes. Recompute after each intervention.

WRONG      96 MB cannot guarantee full length
TEST       99 MB, 88 forks, bulk versus progressive
JOINT ROOM Conditional state–KV sensitivity differences
COST       Remaining-suffix KL per byte freed