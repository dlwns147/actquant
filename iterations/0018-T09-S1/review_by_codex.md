Candidate A gives the stronger test of C-0041 (the hypothesis that correcting errors made by the 16-bit floating-point reference, FP16, contributes to the knapsack allocation’s advantage over the fidelity-selected allocation, `s0le`). It compares all three models on the same questions and distinguishes corrections from cases where the knapsack preserves a correct FP16 answer that `s0le` loses. [INFER] Candidate B adds a useful question about how close FP16 was to choosing the correct answer, but its decision rules could reject C-0041 even when the registered prediction holds. Archive coverage remains the main uncertainty for both proposals. [INFER]

## Candidate A

**Fatal flaws.** None in the primary diagnostic. On an item with binary scoring, a knapsack-only win and an incorrect FP16 answer identify a correction relative to both comparators. Repeating that accounting for `s0le` directly tests the predicted asymmetry. [INFER]

**Evidence.** The project ledger supports the motivating observation that the knapsack exceeded FP16 on TREC coarse question classification and roughly matched it on the fine-label version and Banking77. [OBS:knowledge/claims.jsonl] The cited paper also supports the narrower literature claim that compression can produce correct-to-incorrect and incorrect-to-correct flips at similar aggregate accuracy. [*Accuracy is Not All You Need*, arXiv:2407.09141](https://arxiv.org/abs/2407.09141) [FACT:arXiv:2407.09141]

**Fixable weaknesses.** Make the first deliverable a task-by-budget inventory of complete, aligned three-model outputs. E-0001 (the earlier verdict-coverage audit) recorded that the HELMET-200 grid verdict was missing at every budget. That leaves individual comparisons worth checking, but a missing compressed arm would prevent a three-way comparison even if FP16 outputs exist. [OBS:process/directives.md] Also distinguish failure of the joint prediction at both budgets from meeting the ledger’s stated falsifier across every eligible family. Report the family-by-budget bounds so a positive result at one budget survives an inconclusive or negative result at the other. [INFER]

**Unique value.** Keep the four-item fixture and the requirement that correction and preservation contributions sum to the official paired score difference. Together they test the sign, denominator and weighting before interpreting any benchmark result. Keep the native partial-credit scores and the distinction between a label-score reversal and a formatting change. Neither route alone measures the penalty assigned by a fidelity metric evaluated on separate prose prompts. [INFER]

**Clarity.** Define the “FP16-wrong fraction” as the fraction *among one compressed arm’s exclusive wins*, and publish the numerator and denominator together. Specify how task weights enter each family fraction. Pooling raw wins gives greater influence to tasks with more disagreements, which can yield a different contrast from averaging task fractions under the official weights. [INFER]

## Candidate B

**Fatal flaws.**

- The proposed known-answer check requires the knapsack’s exclusive wins to have a higher FP16-wrong fraction on TREC coarse. Aggregate accuracy cannot establish that. For example, if each arm’s exclusive wins correct FP16 errors half the time, the arm with more exclusive wins can still beat both its rival and FP16. The proposed check could therefore fail on correctly joined and scored data. [INFER]
- The margin proposal would refute C-0041 if correction and spoil rates matched at comparable FP16 margins. C-0041 predicts enrichment relative to `s0le` and places no lower bound on the original margin. Corrections concentrated on near-ties can satisfy its prediction at both budgets. Moreover, a net accuracy gain implies more corrections than spoils **in counts**. The corresponding rates have different denominators because one conditions on FP16 errors and the other on FP16 successes. [INFER]
- The random-allocation proposal scores only FP16-wrong items and then asks for a spoil rate. A spoil requires an initially correct FP16 answer, so the proposed sample has no eligible denominator. A random arm matching the knapsack’s correction rate would also leave open whether the knapsack corrects more errors than `s0le`. [INFER]

**Evidence.** C-0008 (the archived identity-label classification comparison) supports B’s quoted TREC accuracies, but supplies neither the exclusive-win fractions nor a matched-margin result. [OBS:knowledge/claims.jsonl] The statement that *every* FP16-referenced metric counts a correction as damage exceeds the evidence. A metric evaluated on other prompts never observes that specific correction. B also supplies no verified literature comparison for its proposed gap. These are unsupported inferences and an omission, with no indication of a fabricated citation. [INFER]

**Fixable weaknesses.** Remove the new 25% contribution threshold and the prediction that corrected items must constitute a majority of knapsack wins. The registered hypothesis requires a larger count, fraction and score contribution than `s0le` in at least one eligible family at both target budgets. It specifies neither threshold. [OBS:knowledge/claims.jsonl] Preserve official partial credit, include every archived budget in descriptive reporting, and price any replay only after identifying all missing arms. The proposed FP16-only fallback assumes the compressed outputs exist, while the random-allocation benchmark would consume fresh verdict items and is costed on L40S despite the project assigning benchmark runs to A100 GPUs. [OBS:process/directives.md] [INFER]

**Unique value.** Retain the distribution of FP16’s wrong-label versus gold-label score difference as a descriptive follow-up on classification items with comparable stored scores. It would show whether observed corrections occur mainly at close decisions. Comparing repeated, identically configured FP16 passes on the same items would separately reveal whether reference decisions themselves vary between runs. [INFER]

**Clarity.** Define “share of gain” before interpreting it. Dividing the correction contribution by the net advantage is unstable when the advantage is close to zero and undefined when it is zero. Reporting percentage points of the whole task gives an interpretable quantity in both cases. Define the scored answer sequence as well, since a first-token margin can be zero for two distinct labels that share their first token. [INFER]

## Head-to-head judgment

Prefer A. Its fixture has a known answer, its primary comparisons match the registered prediction, and it provides an explicit inconclusive outcome when an arm or denominator is missing. The cheapest next step is the three-model archive inventory. B’s margin analysis earns its place as a follow-up wherever that inventory confirms comparable label scores. [INFER]

```verdict
preferred: A
fatal:
  A: []
  B:
    - "Aggregate TREC accuracy cannot validate the required exclusive-win fraction ordering."
    - "Equal matched-margin correction and spoil rates cannot refute the registered comparison with s0le."
    - "Sampling only FP16 errors makes the proposed spoil rate unmeasurable."
fabrication_suspected:
  A: []
  B: []
```