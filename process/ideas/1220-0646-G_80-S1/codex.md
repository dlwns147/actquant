## 1. Price widths by their effect on generated histories

Eq. 8 chooses DB7 because its calibration cost is 1.8681 against HX1017’s 5.3846. Yet DB7 loses 33 exits per 1,024 nonbenchmark generations. Conditioning on teacher histories eliminates that difference entirely.

Let \(x_{phb}\) indicate that allocation \(p\) assigns head \(h\) width \(b\). Let \(m_p\) be its freely generated missing-exit fraction. Estimate head prices \(c_{hb}\) by minimizing

\[
\sum_p(m_p-a-\sum_{hb}x_{phb}c_{hb})^2+\lambda\sum_{hb}c_{hb}^2 .
\]

Here \(a\) is an intercept. This estimates the allocation-dependent consequence of changing widths, including downstream changes to generated text.

Build 16 calibration allocations using DB7, HX1017 and 14 hybrids. For each hybrid, independently draw each head’s parental width with probability ½, conditioning by backward sampling through the byte DP on either parental byte total, alternating totals. Use PCG64 seed 169, rejecting duplicates.

Generate 512 disjoint DeepScaleR prompts × two common seeds per allocation. Choose \(\lambda\) from \(10^{-4},10^{-3},\ldots,10^3\) by leave-one-allocation-out squared error, resolving ties toward larger values. Optimize the resulting head table by byte DP over parental widths. Add that allocation and four further independently drawn hybrids to the common selection pool.

The two-parent example has an exact direction. With \(k\) differing heads, minimum-norm interpolation assigns each HX1017 substitution an average saving of \(0.03223/k\). Their combined saving reverses Eq. 8. The additional hybrids test whether these contributions generalize.

The earlier `vsp1` direct estimator lacked resolution. Here only the parental width contrasts are estimated, with shrinkage and explicit held-out prediction checks. Individual head effects remain underidentified. Retire the approach if held-out allocation prediction fails to improve on the constant predictor or the resulting allocation duplicates the empty-history winner.

**Finished-answer safeguard.** For each shortlisted allocation, measure bf16-teacher JSD on its own generated post-`</think>` tokens, sampled every 32 tokens. Reject candidates whose mean exceeds both parents with a positive paired 95% lower bound on shared finishing prompts. This guard cannot detect every semantic error.

## 2. Price accumulated damage by worst relative replay loss

A useful correction to the first diagnosis comes from E-0165 p2. Its matched-reference replay actually reports both base allocations’ distances on the same trace splits. DB7 wins one split and loses the other.

Persistent rounding contributions can reinforce each other. Their accumulated effect is observable by running the complete quantized recurrence on identical tokens. A single pooled mean can nonetheless conceal a vulnerable trace population.

Divide 48 fresh nonbenchmark bf16-generated traces into eight consecutive six-trace panels after ordering by teacher reasoning length, breaking ties by ID. Replay all calibration allocations through PW-S8 with actual generation writes, K3 and 128-token cache boundaries. Sample output distributions every 16 tokens. Use E-0155’s matched W4/K3 FP32-state distance, then apply the separate bf16 finished-answer safeguard above.

For panel \(j\), fit the first remedy’s regression separately to log mean replay distance, retaining the same allocation folds. Let \(\hat d_{pj}\) denote the exponentiated prediction. Choose the complete feasible allocation minimizing

\[
\max_j\log\frac{\hat d_{pj}}{\min_q\hat d_{qj}},
\]

where \(q\) ranges over calibration allocations. Implement with binary head-width variables and one auxiliary upper-bound variable in a mixed-integer linear program.

**Worked decision.** E-0165’s discovery and untouched panels give DB7 distances 0.007570 and 0.006105, against HX1017’s 0.007810 and 0.005853. DB7’s worst relative excess is \(6.105/5.853-1=4.31\%\). HX1017’s is \(7.810/7.570-1=3.17\%\). The rule chooses HX1017. These historical splits illustrate the calculation. They do not establish a resolved advantage.

E-0168 B1 optimized mean replay over nearby exchanges on eight WikiText streams. The new rule changes the loss, trace population and search extent. Its strongest objection is that panel noise can dominate a maximum. Bootstrap entire prompts 2,000 times and require the selected allocation to beat DB7 in at least 95% of resamples before advancing.

## Forecast and feasibility

Both forecasts below are judgmental percentage-point ranges anchored to E-0169 p5, with wider uncertainty for untested hybrids. The demonstrated parental opportunity is 14.09/9.80 points. Neither method has evidence supporting a gain beyond HX1017. Freeze all picks before fresh verdicts and require distinct decisions against the controls.

The closest published allocation precedent is [AMQ](https://arxiv.org/abs/2509.12019), which searches layer-wise weight widths using a quality proxy. [OnQ](https://arxiv.org/abs/2610.29378) supplies a related precedent for student-generated histories through on-policy distillation. Neither establishes these recurrent-head prices.

```remedies
remedies:
- name: "Generated-history head prices"
  cause: "C1. Teacher conditioning erases the measured 33/1024 exit difference."
  objective: "Fit regularized per-head width contrasts to freely generated missing-exit fractions. Minimize their sum under the exact state ledger."
  changed_choice: "Estimate contrasts on 16 parental allocations and hybrids, validate by allocation, optimize by DP and apply the finished-answer safeguard."
  incumbent_choice: "Eq. 8 selects DB7."
  example: "DB7 935 missing exits versus HX1017 902. Two-parent fitted saving 33/1024 selects HX1017."
  predicted: "MATH 64 ± 6 pp, Zebra 76 ± 6 pp. Judgmental interpolation from E-0169 p5."
  rival_predicts: "Failed transfer 52 ± 4 and 68 ± 4. DB7 52 ± 3 and 68 ± 4."
  falsifier: "No held-out prediction improvement, duplicate control choice, or fresh simultaneous upper gain bound below 2 pp on both tasks."
  control: "Direct empty-history selection, forecast 66 ± 4 and 78 ± 4 from E-0169."
  nearest_method: "AMQ searches proxy-scored weight allocations. This estimates recurrent-head prices from plan-dependent generation."
  cost: "Approximately two engineering days and 15 GPU-h for calibration at 0.00090 GPU-h per generation, plus safeguard replay. Zero incremental runtime bytes or operations."
- name: "Worst-panel accumulated-error prices"
  cause: "C2. Accumulated recurrence damage changes ordering across matched E-0165 trace panels."
  objective: "Minimize maximum predicted panel log-distance excess over each panel's best calibration allocation."
  changed_choice: "Fit eight per-head log-distance tables, solve the common byte-constrained minimax problem and bootstrap the decision."
  incumbent_choice: "Eq. 8 selects DB7."
  example: "Worst relative replay excess DB7 4.31%, HX1017 3.17%. Choose HX1017."
  predicted: "MATH 61 ± 8 pp, Zebra 74 ± 7 pp. Judgmental interpolation between E-0168 B1 and E-0169 HX1017."
  rival_predicts: "Mean-replay behavior 55 ± 4 and 69 ± 4. DB7 52 ± 3 and 68 ± 4."
  falsifier: "Unresolved paired replay advantage, duplicate mean-replay choice, or fresh simultaneous upper gain bound below 2 pp on both tasks."
  control: "Identical panels and search with arithmetic mean distance, forecast 55 ± 4 and 69 ± 4 from E-0168 B1."
  nearest_method: "E-0168 B1 searches mean replay distance locally. This minimizes worst relative accumulated damage across reasoning-length panels globally within parental widths."
  cost: "Approximately three engineering days and estimated 5–10 GPU-h replay. Shared verdict budget approximately 2.66 GPU-h per distinct plan. Zero incremental runtime bytes or operations. Packed throughput remains unverified."
```