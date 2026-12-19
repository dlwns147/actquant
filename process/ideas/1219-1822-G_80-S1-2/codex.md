DB7 minimizes additive head error. A1 overrode that decision whenever state drift threatened a doubling over the generation horizon. The matched sham's **4.46-point MATH advantage** contradicts the assumption that preventing those doublings deserves priority. B1 also preferred A1 to the sham, even though their teacher JS differed by only 0.000094.

The replacement should measure whether a complete allocation preserves the ability to leave reasoning **from a common reasoning history**.

## Remedy — Conditional reasoning-exit survival

Let \(H\) be a prefix sampled from a bf16 teacher's reasoning trajectory, \(L=16,384\) the generation limit, and \(T_b\) the first generated `</think>` position under allocation \(b\). Define

\[
S_b(H)=P_b(T_b>L\mid H).
\]

At each subsequent position, the probability of remaining in reasoning is one minus the conditional exit hazard. Multiplying these probabilities along surviving trajectories and averaging over their continuations gives \(S_b\). Thus small, persistent reductions in exit probability can accumulate into substantial failure even when the average next-token divergence improves.

Minimize

\[
J(b)=E_H[S_b(H)].
\]

This changes B1's decision in two ways. The continuation runs freely, allowing errors to alter subsequent histories. Every candidate starts from the same teacher history, reducing the influence of earlier search quality on the comparison. Unlike A2's squared gradient, the criterion distinguishes suppressed exits from accelerated exits. Unlike B2's prompt-level probability matching, it intervenes partway through reasoning.

**Concrete decision.** E-0159 records DB7 and `d` at exactly 6,998,368 bytes. DB7 is the Eq. 8 optimum. In E-0168's non-verdict smoke item `zebra|lgp-test-3x5-39`, DB7 never emitted `</think>` in 16,384 tokens. `d` emitted it and completed in 14,344. On `mathtrain|counting_and_probability|6`, both exited. For the initial-history special case, empirical survival therefore ranks `d` ahead of DB7, 0 versus 0.5. This establishes a changed decision on observed data. The intermediate-history comparison remains unmeasured.

**Implementation.** Freeze eight candidates consisting of DB7, B1, E-0159 `a`, `b`, `c`, `d`, HX1017 and G7. Verify their ledgers and codec parity. Generate bf16 reasoning on disjoint non-benchmark prompts, using the first 512 completed traces ordered by prompt hash with reasoning lengths of 4,096–16,384 tokens. Take the midpoint of each reasoning segment rounded down to 128 tokens. Rebuild every candidate's own cache from the identical text through real 128-token chunks. Sample two continuations with common seed IDs, retaining the original remaining token budget. Count missing reasoning exits, average equally over prompts, and break ties by Eq. 8 then candidate name.

The simplest control runs the identical selection from empty reasoning histories. Also record premature exits and retrieval. A winner that merely terminates prematurely should fail the answer verdict.

**Attainable gain.** Transferring E-0153's 48.2% right-conclusion share to the 4.41-point A1–sham cap difference gives 2.13 points of potentially recoverable MATH loss. This is a scale estimate, not an upper bound on all candidate improvements. Forecasting a four-point advantage from this mechanism alone would be unjustified.

The closest published method I found is [RTAQ](https://arxiv.org/abs/2611.37751), which protects termination-associated MoE experts at higher weight precision. Here the decision compares complete recurrent-state allocations through conditional continuation survival without designating protected heads.

```remedies
remedies:
- name: "Conditional reasoning-exit survival"
  cause: "C1. Drift screening and mean teacher JS misprice persistent exit suppression. A1 lost 4.46 pp MATH to its sham with 4.41 pp more caps. E-0153 p5 attributes 48.2% of historical net excess caps to traces already stating the correct conclusion."
  objective: "Minimize prompt-mean probability of failing to emit </think> by token 16384 after replaying the same bf16 teacher reasoning midpoint into each candidate's own cache."
  changed_choice: "Freeze DB7, B1, a, b, c, d, HX1017 and G7. Use 512 disjoint teacher traces, midpoint prefixes rounded down to 128 tokens, two common continuation seeds, original decoding settings and remaining horizon. Select minimum missing-exit fraction, breaking ties by Eq. 8 then name."
  incumbent_choice: "DB7 minimizes additive Eq. 8 error. B1 minimizes complete-plan forced-text JS. Neither conditions the choice on subsequent reasoning exit."
  example: "E-0168 smoke Zebra lgp-test-3x5-39 and MATH counting_and_probability/6, initial-history special case. Eq. 8 chooses DB7. DB7 misses 1/2 exits, d misses 0/2 at identical bytes, so survival chooses d. Midpoint ordering is unmeasured."
  predicted: "MATH 55.3 ± 3 pp, ZebraLogic 68.0 ± 4 pp, ordering error 20 ± 10%. Estimates use E-0168 DB7 plus 0.482 × 4.41 pp MATH and 0.482 × 3.11 pp Zebra with conservative rounding. Retrieval 91 ± 1%. Development-panel-equivalent forecasts."
  rival_predicts: "If early search dominates, remedy and empty-history control both approximately DB7 at 53.2% MATH and 66.9% Zebra. Under C1 the control forecasts 54.2% and 67.4%, assuming half the conditional gain."
  falsifier: "Retire the conditional advantage if its simultaneous upper accuracy bound versus empty-history selection is below +1 pp on MATH and ordering does not improve, or if improved exit survival accompanies significantly worse answer accuracy."
  control: "Identical candidates, prompts, seeds and exit statistic from the original prompt without teacher reasoning replay."
  nearest_method: "RTAQ, arXiv 2611.37751, protects termination experts in weight allocation. This prices conditional free-running exit survival of complete recurrent-state plans."
  cost: "Approximately two engineering days. Both selectors require 16384 continuations, about 14.5 GPU-h at E-0168's 0.000882 GPU-h per generation before prefix overhead. Allow 25 GPU-h calibration, 20 verdict and 10 qualification, 55 total projected within 64. State at most 6998368 bytes. No runtime additions. Reference throughput approximately 4000–4700 tok/s, still below the packed deployment target."
```