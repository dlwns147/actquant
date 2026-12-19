## A1
- name: Generated-history head prices
- cause: C1. Teacher conditioning erases the measured 33/1024 exit difference.
- objective: Fit regularized per-head width contrasts to freely generated missing-exit fractions. Minimize their sum under the exact state ledger.
- changed_choice: Estimate contrasts on 16 parental allocations and hybrids, validate by allocation, optimize by DP and apply the finished-answer safeguard.
- incumbent_choice: Eq. 8 selects DB7.
- example: DB7 935 missing exits versus HX1017 902. Two-parent fitted saving 33/1024 selects HX1017.
- predicted: MATH 64 ± 6 pp, Zebra 76 ± 6 pp. Judgmental interpolation from E-0169 p5.
- rival_predicts: Failed transfer 52 ± 4 and 68 ± 4. DB7 52 ± 3 and 68 ± 4.
- falsifier: No held-out prediction improvement, duplicate control choice, or fresh simultaneous upper gain bound below 2 pp on both tasks.
- control: Direct empty-history selection, forecast 66 ± 4 and 78 ± 4 from E-0169.
- nearest_method: AMQ searches proxy-scored weight allocations. This estimates recurrent-head prices from plan-dependent generation.
- cost: Approximately two engineering days and 15 GPU-h for calibration at 0.00090 GPU-h per generation, plus safeguard replay. Zero incremental runtime bytes or operations.

## A2
- name: Worst-panel accumulated-error prices
- cause: C2. Accumulated recurrence damage changes ordering across matched E-0165 trace panels.
- objective: Minimize maximum predicted panel log-distance excess over each panel's best calibration allocation.
- changed_choice: Fit eight per-head log-distance tables, solve the common byte-constrained minimax problem and bootstrap the decision.
- incumbent_choice: Eq. 8 selects DB7.
- example: Worst relative replay excess DB7 4.31%, HX1017 3.17%. Choose HX1017.
- predicted: MATH 61 ± 8 pp, Zebra 74 ± 7 pp. Judgmental interpolation between E-0168 B1 and E-0169 HX1017.
- rival_predicts: Mean-replay behavior 55 ± 4 and 69 ± 4. DB7 52 ± 3 and 68 ± 4.
- falsifier: Unresolved paired replay advantage, duplicate mean-replay choice, or fresh simultaneous upper gain bound below 2 pp on both tasks.
- control: Identical panels and search with arithmetic mean distance, forecast 55 ± 4 and 69 ± 4 from E-0168 B1.
- nearest_method: E-0168 B1 searches mean replay distance locally. This minimizes worst relative accumulated damage across reasoning-length panels globally within parental widths.
- cost: Approximately three engineering days and estimated 5–10 GPU-h replay. Shared verdict budget approximately 2.66 GPU-h per distinct plan. Zero incremental runtime bytes or operations. Packed throughput remains unverified.
