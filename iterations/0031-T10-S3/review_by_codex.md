I prefer A for testing C-0039, the hypothesis that the knapsack allocation produces more total hidden-state error than the search-selected allocation (`s0le`) but less error along directions separating likely next tokens. The full-sample prose experiment has no audited result in the supplied record, so confidence in that reversal remains low. [OBS:knowledge/claims.jsonl] [OBS:experiment/prereg.md] A identifies a controlled test of whether the current competitors matter. B contributes a valuable historical comparison, but its proposed token-set sweep cannot distinguish its leading explanations from the location of a sign change. [INFER]

## Candidate A

**Fatal flaws.** None identified. A correctly makes E-0018, the matched competitor-substitution test, conditional on E-0011, the full-sample test of the reversal at both memory budgets. This preserves the distinction between whether the reversal occurs and what explains it. [OBS:experiment/prereg.md]

**Evidence problems.** A calls the repeated centered-logit direction the nearest historical test of broadly shared protection. A closer comparison is available at the level of the actual model pair. Total centered-logit squared error was higher for knapsack than for `s0le` by about 6.2% at 5.155 GiB and 3.3% at 5.762 GiB, with one model per allocation per budget. Those measurements constrain explanations about aggregate logit distortion, although they leave orthogonal projected energy open. [OBS:context/PROJECT_recent.md] [INFER]

**Fixable weaknesses.** Three explanations describe how widely an advantage might persist across token sets. The fourth predicts that the parent reversal is absent. This gives good coverage of competitor specificity, but little coverage of how averaging across positions could produce the reversal. B’s confidence-stratified comparison would add a distinct mechanism. A should also specify what size of change would count as “comparable retention” before interpreting a donor comparison as evidence of equivalence. [INFER]

**Unique value.** A distinguishes squared error *inside a span* from squared changes in the logit gaps defining that span. Rescaling a gap vector preserves its span while changing its squared gap error. A also explains why the matched own and donor estimates must be shown separately. A negative own-minus-donor contrast can occur even when `s0le` has lower error under both measurements. Both points should survive synthesis. [INFER]

**Clarity.** Replace “a resolved contrast favoring substitution” with the observable result. If replacing the current competitors gives knapsack a larger relative advantage at either budget, the prediction of an extra own-competitor advantage at *both* budgets fails. The original full-sample reversal can still hold. [OBS:experiment/prereg.md] [INFER]

## Candidate B

**Fatal flaw in the recommended discriminator.** B interprets an early sign change in centered-logit error as evidence of prefix-specific protection and a late change as evidence of protection shared across prefixes. Increasing the number of tokens changes their ranks, their output-weight geometry, and the weights given to pairwise gaps. It never exchanges competitors between prefixes. Either mechanism can therefore produce either crossing pattern. Even for a single gap vector \(v\) and hidden-state error \(e\), squared gap error is \((v^\top e)^2\), while projected energy is \((v^\top e)^2/\|v\|^2\). Different vector lengths across prefixes can change the aggregate ordering. The sweep can describe where logit distortion accumulates, but its principal mechanistic conclusion is unidentified. [INFER]

**Evidence problems.** B accurately reports the historical centered-logit ordering. Its assertion that a different full-vocabulary ordering would prove a pipeline error is too strong. Reproduction first requires matching prefixes, token support, centering, and aggregation to the archived calculation. B also uses panel-wide concordance for the top-two gap as evidence against the target pair, even though the reported statistic combines many pairs and the target pair’s ordering is unknown. [OBS:context/PROJECT_recent.md] [INFER] The cited papers have identifiable arXiv records. The evidential overreach is local attribution. For example, *Massive Activations in Large Language Models* documents large activations, while the proposed concentration of **post-normalization compression error** in those channels remains unmeasured for these allocations. [FACT:arXiv:2402.17762] [INFER] [Paper](https://arxiv.org/abs/2402.17762)

**Fixable weaknesses.** B labels own-competitor specificity “C-0039 as stated,” although the registered claim permits an advantage shared across contexts. Its noise explanation also combines document sampling with variation across calibration draws. Resampling documents from one fixed model per allocation can assess the former only. Finally, removing positions with large total error could reverse the total ordering while leaving the projected advantage intact, especially if those positions contribute little projected error as B proposes. Report the two trimming outcomes separately. [OBS:knowledge/claims.jsonl] [OBS:experiment/prereg.md] [INFER]

**Unique value.** Retain the historical centered-logit comparison, the proposed lookup of the target pair’s archived top-two gap error, and the confidence-stratified comparison of total error and projected fraction. The lookup would provide a cheap descriptive check if the archive contains per-allocation values. Confidence stratification addresses a distinct question: whether the aggregate advantage comes from *which positions* carry the error. [OBS:context/PROJECT_recent.md] [INFER]

**Clarity.** Define `J` as the project’s average next-token distribution divergence from the 16-bit reference on prose. Define panel concordance as agreement with benchmark ordering across configuration pairs. Mark the proposed crossing ranges as illustrative because no derivation or measurement fixes a token count at which either mechanism should change sign. [OBS:CHARTER.md] [INFER]

## Head-to-head judgment

A gives the more informative next step because matched substitution changes the competitor set while holding the recipient prefix and its measured error fixed. Preserve B’s archived gap lookup and position-stratified analysis as secondary diagnostics. Neither candidate establishes that an effect measured on prose explains the benchmark advantage. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "The token-set-size sweep cannot identify prefix specificity from the location of a sign change."
fabrication_suspected:
  A: []
  B: []
```