**K1 — REJECT as specified. Class: strong.** Whether a hybrid deployment needs to choose its recurrent-state codec conditional on its KV policy is a consequential question. The proposed JOINT selector cannot make that conditional choice.

At any fixed budget split \(f\), let \(S_f\) and \(K_f\) be the eligible state and KV policies. The registered knapsack scores a pair by adding the two component scores. Its optimum therefore satisfies

\[
\min_{s\in S_f,\;k\in K_f}\bigl[D_S(s)+D_K(k)\bigr]
=\min_{s\in S_f}D_S(s)+\min_{k\in K_f}D_K(k).
\]

Changing the KV schedule cannot reverse JOINT’s ranking of two eligible state policies. With the same attainable splits, feasibility rules and tie-breaking, ASSEMBLED already has JOINT’s within-split pick. ASSEMBLED also measures the loss of the assembled pair when choosing *between* splits. Identical picks would establish that these selectors returned the same policy. They would leave open whether another pairing performs better because of an interaction.

**A concrete independence rival can also win.** Suppose state and KV errors are exactly additive, and a discrete codec upgrade makes 15% the best state share. The unrestricted knapsack can select it. ASSEMBLED’s 10%-step grid can miss it because neither adjacent split admits the same pair. If that upgrade yields 24 JOINT-only correct answers and four ASSEMBLED-only correct answers on 400 items, JOINT wins by five points with an approximate paired 95% interval of 2.5 to 7.5 points. That clears WIN at equal peak with zero interaction. Precision is sufficient in this example. The comparison itself is what fails.

The nearest published result gives independence a substantive basis. HybridQuant reports that “the two errors are only weakly super-additive,” but §4.4 holds loss at its 512-token value when extrapolating the 32K frontier. PM-KVQ establishes progressive demotion with block-specific precision. GGA+PW establishes a competitive state choice at 5.784 bits per value. None compares conditional and independent selection on 32K hybrid MATH generation. [HybridQuant §4.4 and Fig. 4](https://arxiv.org/html/2611.38968v1) · [PM-KVQ §§3.1–3.2](https://arxiv.org/html/2505.18610v1) · [GGA+PW Tables 7–8](https://arxiv.org/html/2610.39931v1)

Internally, E-0078 found a 10.8-point gain from progressive KV over static KV2 **at fixed PACE48**. C-0159 is parked. E-0097 is running and compares long-trace scoring against the existing knapsack on the proposed 400-item endpoint. Neither result settles whether changing KV policy changes the preferred state codec. PI-18’s earlier rejection concerned a weaker comparator, so it supplies no basis for MERGE.

The comparison that would decide the deployment question gives both selectors the same attainable splits and measured-peak feasibility rules, and gives JOINT a score that can reverse a within-split policy ranking when the other memory changes. A held-out accuracy win would justify paying for conditional selection. An upper bound below four points would support independent selection against that conditional method at the tested tiers.

```gate
gate:
- id: "K1"
  verdict: REJECT
  class: strong
  pattern: "strawman-rival"
  parent: ""
  missing: ""
  searched: "2026-12-11. Live searches for joint KV-cache and recurrent-state quantization, hybrid joint allocation and knapsack, progressive mixed-precision KV, GGA pure-write allocation, and nonadditive KV/delta-state interactions. Searched internal history, experiment index, claims, graveyard, outcomes and literature by mechanism and experiment ID."
  nearest: "arXiv:2611.38968 §4.4, Fig. 4 and additivity analysis; arXiv:2505.18610 §§3.1–3.2; arXiv:2610.39931 Tables 7–8. Internal: PI-18 rejected; C-0159 parked / E-0078 completed exploratory; E-0096 and E-0097 running."
  shown: "HybridQuant predicts near-independence on short-window loss. PM-KVQ and GGA+PW establish the component rivals. E-0078 tests progressive versus static KV with the state codec fixed. E-0097 tests long versus conventional knapsack scoring."
  open: "Can a selector that conditions state-codec rankings on the KV schedule, or vice versa, gain at least four paired accuracy points on 32K Qwen3.5-4B MATH over independent selection with identical attainable splits and measured peak?"
  reason: "The additive objective factorizes at each split. An unrestricted allocator can still clear WIN under exact independence by accessing a split omitted from ASSEMBLED's grid. Equalizing splits removes that advantage but leaves JOINT without a conditional ranking."
  contribution: "A decisive comparison would determine whether conditional codec selection earns its calibration cost in long-thinking hybrid deployment, or whether independent selection stays within four accuracy points at the tested budgets."
```