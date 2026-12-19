## 1. Select complete allocations by downstream interference

GGA’s two-stage allocation protects individually expensive writes. It cannot distinguish two errors that reinforce one another from two that cancel downstream.

Let \(p\) be a complete assignment of widths to 768 heads, \(P_t\) the bf16 teacher’s next-token distribution, and \(Q_t(p)\) the candidate’s distribution on the same prefix. Minimize

\[
D(p)=\frac1N\sum_{t=1}^{N}\operatorname{JS}(P_t,Q_t(p)).
\]

Here \(N\) counts sampled positions. Locally, JS is proportional to the squared norm of the **sum** of downstream perturbations in the probability-weighted metric. Expanding that square retains their signed cross-products. Replaying the complete codec also retains nonlinear effects.

Start with every distinct E-0153 locked allocation satisfying the 6,998,368-byte cap, including G7 and DB7. From the lowest-distance plan, enumerate byte-feasible exchanges of two heads’ widths. Draw 64 uniformly without replacement using seed 80, evaluate on eight calibration traces, retain eight, then compare those and the parent on 16 independent traces. Repeat twice using the same discovery split. Break ties lexicographically by width vector. Use non-benchmark cal76 prompts, real 128-token cache writes, PW-S8 decode and full-vocabulary JS every 32 tokens.

**Changed choice.** E-0153 records Eq. 8 costs 5.2413 for HX0 and 5.3846 for HX1017. It prefers HX0. E-0155 measured complete-plan distance lower by 0.000683 for HX1017. The proposed comparison selects HX1017. Its archived MATH advantage was 23.33 points. The deployed-path reversal remains a prediction.

E-0155 evaluated a fixed archive using approximate replay. This proposal makes whole-plan replay the allocation decision and tests jointly applied exchanges, including ones individually unfavorable under Eq. 8.

Closest published work is [EvoPress](https://proceedings.mlr.press/v267/sieberling25a.html), which evolves compression assignments by output KL. Here the mutations redistribute recurrent-state widths and fitness includes repeated state encoding along the deployed trajectory.

## 2. Preserve the probability of completing a reasoning trajectory

An average token loss gives little importance to a rare transition that determines whether thousands of additional tokens are generated. Instead, optimize the distribution of completion itself.

For each non-benchmark prompt \(i\), let \(T_i\) be the first natural generation stop, with infinity assigned to an unfinished trajectory. Let \(s_i(p)\) denote the probability that \(T_i>16{,}384\) under plan \(p\). Use the bf16 teacher \(b\) as reference. Minimize

\[
R(p)=\operatorname{mean}_i [s_i(p)-s_i(b)]^2.
\]

This is the excess Brier risk for predicting the teacher’s completion event. Both premature completion on difficult prompts and excessive continuation on easy ones incur penalties.

Use the same feasible archive as remedy 1. Generate four independent continuations per plan and teacher on 48 disjoint non-benchmark cal76 prompts, with identical sampler settings and paired seeds. Split seeds into two independent halves. Multiply the two half-sample differences in cap frequency per prompt, then average. Independence makes this an unbiased estimate of the squared difference. Keep the three best plans and repeat on 48 fresh prompts with eight seeds. Select by the second estimate. No stopping intervention, answer detector or benchmark label enters selection.

**Changed choice.** On the archived HX0/HX1017 comparison, cap probabilities were 0.6521 and 0.4063. The squared pooled completion discrepancy prefers HX1017 whenever teacher cap probability is below their midpoint, 0.5292. F3 scored 77.50% across 960 cells, so even concentrating every possible failure in the matched 480 gives a cap ceiling of 0.45. At that ceiling the pooled discrepancies are 0.0408 versus 0.0019. This demonstrates the aggregate reversal. The prompt-conditioned reversal requires measurement.

The closest published method is [RTAQ](https://arxiv.org/abs/2611.37751), which protects termination-related MoE experts. This rule estimates the complete allocation’s free-running first-passage probability without designating termination heads.

## Frozen forecasts and feasibility

Forecasts below are judgmental percentage-point estimates, with approximate one-standard-deviation uncertainty. They extrapolate E-0153’s 9.17-point HX1017 gain over DB7 and E-0153 p5’s 48.2% conclusion share. The new MATH selection and Zebra grid mix introduce substantial uncertainty.

| Plan | MATH | ZebraLogic | Pair-order errors |
|---|---:|---:|---:|
| G7 | 23 ± 7 | 5 ± 6 | 24% ± 7% using Eq. 8 |
| DB7 | 46 ± 7 | 23 ± 10 | 24% ± 7% |
| Interference | 51 ± 8 | 27 ± 11 | 15% ± 7% |
| Completion | 55 ± 9 | 31 ± 13 | 12% ± 8% |

The ordering anchors are E-0155’s 23.8% and 14.3% archive errors. Freeze predictions for all six prospective pairs before verdicts. Retain the registered simultaneous accuracy contrasts and retrieval evaluation.

Estimated additional calibration budgets are 8 and 12 GPU-hours respectively, giving 45.4 GPU-hours including the projected four-arm verdict. Both deploy static plans with zero additional resident bytes or operations. The existing packed parity discrepancy and sub-6,000-token/s throughput remain unresolved qualification risks.

```remedies
remedies:
- name: "Complete-plan interference search"
  cause: "Additive write costs omit downstream interaction; replay corrects 11/12 large live-score errors."
  objective: "Minimize mean teacher-to-plan JS on forced prefixes under 6,998,368 B."
  changed_choice: "Replay complete allocations and paired width exchanges jointly."
  incumbent_choice: "Minimize additive Eq. 8 costs with GGA pivots."
  example: "HX0 5.2413 versus HX1017 5.3846; replay favors HX1017 by 0.000683."
  predicted: "MATH 51 ± 8%, Zebra 27 ± 11%, ordering error 15 ± 7%, E-0153/E-0155 extrapolation."
  rival_predicts: "DB7 46 ± 7%, G7 23 ± 7% MATH."
  falsifier: "No ordering improvement and simultaneous upper bound below +4 pp versus DB7."
  control: "DB7 with the same feasible width menu."
  nearest_method: "EvoPress uses output KL for compression search; this evaluates recurrent codec interactions."
  cost: "Two engineering days, 8 GPU-h estimated, zero extra runtime bytes or operations."
- name: "Completion-probability matching"
  cause: "Missed reasoning exits contribute to excess caps; E-0153 p5 broad conclusion share 48.2%."
  objective: "Minimize prompt-mean squared teacher-candidate noncompletion probability difference."
  changed_choice: "Estimate paired completion risk with independent seed halves and select on fresh prompts."
  incumbent_choice: "Price individual writes independently of eventual completion."
  example: "HX0 versus HX1017 pooled squared risks 0.0408 versus 0.0019 at teacher cap 0.45; conditional comparison unmeasured."
  predicted: "MATH 55 ± 9%, Zebra 31 ± 13%, ordering error 12 ± 8%, E-0153 extrapolation."
  rival_predicts: "Whole-plan replay 51 ± 8%, G7 23 ± 7% MATH."
  falsifier: "Reduced calibration risk fails to reduce held-out excess caps and accuracy ordering errors."
  control: "Whole-plan forced-token replay without completion scoring."
  nearest_method: "RTAQ protects designated termination experts; this matches free-running completion probabilities."
  cost: "One engineering day, 12 GPU-h estimated, zero extra runtime bytes or operations."
```