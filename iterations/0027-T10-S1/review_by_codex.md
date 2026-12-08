**Prefer B.** E-0011 (the running experiment targeting error in answer-discriminating directions) already addresses C-0039, the hypothesis that the knapsack allocation has larger total hidden-state error than the `s0le` search pick but smaller projected error at both 5.155 and 5.762 GiB. The ledger still lists the hypothesis as untested. [OBS:STATE.yaml] [OBS:knowledge/claims.jsonl] B asks what a reversal would mean by holding the error fixed and changing the competitor directions. A includes useful controls, but its main decision rule could reject C-0039 even when the experiment observes the predicted reversal. [INFER]

## Candidate A

**Fatal flaws**

- A equates orthogonal projection energy with squared logit-gap error. Let \(V\) have the answer-minus-competitor output-weight vectors as rows, and let \(e\) be the hidden-state error at the output-head input. Projection energy is \(\|V^\dagger V e\|^2\), where \(V^\dagger\) is the pseudoinverse. Squared gap error is \(\|Ve\|^2\). Doubling one row leaves its span and the projector unchanged but doubles that row’s gap error. The distinction determines both the test statistic and whether subtracting it from total energy yields a valid orthogonal remainder. [INFER]
- A would falsify C-0039 if projected energy ranks six configurations similarly to TR, the archived centered-logit mean squared error. The ledger’s falsifier concerns the knapsack–`s0le` ordering of projected versus **total hidden-state error** at either target budget. Six-configuration rankings can agree on nearly every pair while reversing the one pair under test. The proposed rule could therefore retire a hypothesis whose stated prediction held at both budgets. [OBS:knowledge/claims.jsonl] [INFER]

**Evidence problems.** The historical record supports A’s account of the earlier spectral diagnostic and its trace control. The projected-energy hypothesis, however, predicts neither that the knapsack falls below an isotropic random-subspace baseline nor that its advantage comes from variance rather than mean error. Either is an additional hypothesis. Likewise, an average signed gap shift across changing prose tokens would not establish C-0024, the fixed-label-pair offset hypothesis for TREC coarse question classification. Its comparator, label maps, and held-out criteria differ. A acknowledges that it did not verify the literature gap and gives no timing record for its estimate of 0.3 GPU-hours per configuration pass. These are evidence gaps, with no indication of a fabricated citation. [OBS:context/LEDGER.md] [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [INFER]

**Fixable weaknesses.** Compare the first proposal with the running experiment before budgeting another forward pass. In the labelled diagnosis, A correctly recognizes that the decisive token can occur after the first answer token, but choosing the first observed divergence uses the outcome to choose the measurement position and leaves concordant outputs without an equivalent position. Its sanity check also confuses a gap with a *change* in that gap. A correct answer can retain a positive winning margin after either a positive or a negative perturbation. A known-answer fixture should specify the reference margin and verify the perturbed margin directly. [OBS:STATE.yaml] [OBS:candidates/A.md] [INFER]

**Unique value.** Preserve the isotropic-noise and in-span injection checks. For a rank-\(r\) orthogonal projector in \(d\) dimensions, isotropic noise has expected projected fraction \(r/d\), and a nonzero in-span perturbation has fraction one. Also preserve the six-token centered-logit control as a separate measurement. It can reveal whether weighting the actual gaps changes the conclusion obtained from their span. [INFER]

**Clarity.** Specify the exact post-normalization tensor entering the output head. Actual differences at that point give exact linear logit-gap differences under a shared head, whereas applying a normalization Jacobian to an earlier perturbation gives a first-order approximation. In the transfer proposal, define the numerator and denominator of “captured share.” A rank-64 pooled prose span can have little overlap with task labels even when a different local span at each prefix is informative, so a null overlap cannot settle transfer of the original statistic. [INFER]

## Candidate B

**Fatal flaws.** None identified. B preserves the original full-sample test and gives the matched-prefix analysis a narrower interpretation. Holding an error vector fixed while substituting another plausible competitor span directly tests whether the choice of span matters on eligible prefixes. [INFER]

**Evidence problems.** The queue confirms that E-0011 is running, targets C-0039, and has no recorded analysis. It does not document the saved tensors or exact implementation. B appropriately makes the zero-additional-GPU-hour estimate conditional on recoverable states. It identifies the nearest internal experiment, but supplies no session-verified literature comparison for the proposed specificity test. Neither candidate cites an external paper whose identity appears fabricated. [OBS:STATE.yaml] [OBS:candidates/B.md] [OBS:process/directives.md]

**Fixable weaknesses.** The first synthetic check assigns every prefix the same projector. If it also assigns identical competitor sets, the different-set eligibility rule removes every donor and the check never exercises subtraction. Test the arithmetic with an explicit donor map, then test eligibility separately with distinct competitor sets of known span. Also report how many competitor tokens each donor shares with its recipient. Two eligible sets can share four of five competitors, making a small contrast compatible with substantial prefix specificity. B correctly leaves a zero-containing interval unresolved. [INFER]

**Unique value.** Matching the reference answer token retains the output-weight vector common to all five gap directions. Using the same recipient errors for both projections then isolates the effect of substituting competitors more closely than A’s random-subspace control. Averaging within documents and retaining the full-sample result separately also prevents repeated donor comparisons from being counted as independent runs or silently changing the population used to judge C-0039. [INFER]

**Clarity.** Define the “reference answer” as the next token ranked first by the 16-bit reference model on that prose prefix. State that a negative specificity contrast means the knapsack’s projected-error advantage over `s0le` is larger for the prefix’s own competitors than for matched donors. Give a reproducible rule for when donor coverage is too sparse to estimate that contrast. [INFER]

## Head-to-head judgment

B offers more information per additional GPU-hour if the running experiment retained paired states. Its donor comparison can distinguish explanations that predict the same full-sample reversal. The first decision is whether the saved artifacts support that comparison. A’s projection fixtures and restricted-logit control should survive as checks, while the ledger’s paired falsifier should govern the claim. [INFER]

```verdict
preferred: B
fatal:
  A:
    - "The proposed energy conflates orthogonal projection with squared logit-gap error."
    - "Agreement with the six-configuration trace ranking can falsely reject the paired hidden-state hypothesis."
  B: []
fabrication_suspected:
  A: []
  B: []
```