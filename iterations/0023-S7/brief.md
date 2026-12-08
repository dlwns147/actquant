**What changed.** The memory figure for E-0010 (whether the knapsack's memory is miscounted, and which arm fits its budget) now shows all four memory accountings for both arms. Before, it hid that the strictest accounting puts the `s0le` baseline over its budget at the 5.762 GiB target as well, by 5,296,603 bytes, next to the knapsack's 20,660,443 bytes.

**What was run.** Only the figure script was rerun, on the unchanged raw results from the previous round. The figure now has two side-by-side panels with the same axes, knapsack on the left and `s0le` on the right. Each panel shows bytes above or below the budget cap under four accountings:
- the project's own formula, which the selection used;
- a recount that keeps the stored rotary-position table;
- a recount that stores only the rotary frequency vector;
- that last recount plus KIVI-style packing of whole codes into 32-bit words.

**Result.** No number changed. The two registered outcomes are as before:
- The six-task minus eight-family difference covers zero at both targets, so the count is 2, against a prediction of more than 1.
- The number of memory discrepancies above 0.5% of the budget that change eligibility or reverse the order is 0, against a prediction of more than 0.

Under the word-packing accounting, the knapsack is over the cap at 8 of 10 budgets and `s0le` at 4 of 10. Both arms are over at 5.762 GiB.

**Checks.** The known-answer checks from the previous round still pass and nothing was recomputed. I checked the new caption's numbers against the raw memory table. There are no deviations from the prereg.

**Caveats.** None of the four accountings matches the runtime memory layout. Weights are not packed at runtime, and the KIVI sink and residual buffers are not modelled. So whether either arm actually fits its budget is still unknown.

_E-0010 executed by claude. Codex audit: PASSED after 3 round(s); compute 0 GPU-h (measured). Interpretation happens in S8._
