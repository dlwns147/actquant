E-0011 (the running experiment on compressed-model errors in prose) already tests C-0039 (whether the knapsack allocation has larger total hidden-state error but smaller error along directions that distinguish likely next tokens). The claim remains hypothesized at both target memory budgets, 5.155 and 5.762 GiB. [OBS:STATE.yaml] [OBS:knowledge/claims.jsonl] The most informative follow-up holds each observed error fixed and changes only the competing tokens used to measure it. That comparison can distinguish two explanations for a reversal at zero additional GPU-hours if the required states were saved. [INFER]

## Convergent

Both candidates compare the same two intact Qwen3-8B configurations. The **knapsack** comparator allocates precision using per-layer sensitivities. **`s0le`** is the existing search pick selected using divergence from a 16-bit floating-point reference model (FP16). On each common prose prefix, the “answer” is the token ranked first by FP16, and the competitors are the next five tokens in its ranking. These definitions fix the comparison across configurations without using benchmark labels. [OBS:CHARTER.md] [OBS:candidates/A.md] [OBS:candidates/B.md]

Both candidates ask whether the *direction* of compression error explains an ordering that its total magnitude misses. For each configuration, let \(e\) be its actual post-normalization hidden state minus the FP16 state at the input to the shared output head. Let \(V\) contain one output-weight difference \(u_a-u_c\) per answer–competitor pair. Under a shared linear head, \(Ve\) gives the five changes in logit gaps exactly. Error orthogonal to every row of \(V\) leaves all five gaps unchanged. The ledger predicts larger total error and smaller in-span error for the knapsack at **both** budgets. [INFER] [OBS:knowledge/claims.jsonl]

## Divergent

- **B — Change the competitors while preserving the answer.** Use another prefix from the same document with the same FP16 answer, the same numerical span rank, and a different competitor set. Project the *recipient’s* error onto both spans. Matching the answer preserves the output-weight vector common to all five differences. Report how much of the original advantage survives substitution, how many competitors overlap, and which prefixes qualify. The result applies to that eligible population, which may overrepresent frequent function words. [OBS:candidates/B.md] [INFER]
- **A — Compare geometry with logit fidelity.** Retain total, orthogonal and projected energies, the projected fraction, full-vocabulary centered-logit mean squared error (the archived **TR** reading), and centered-logit mean squared error restricted to the same six tokens. Where all six archived configurations are available, report Kendall’s rank correlation separately at each budget. The earlier spectral diagnostic, G-0084 (spectral error compared with its trace control), makes this a relevant control. Also retain random rank-matched subspaces, frequency-matched random vocabulary directions, and the mean and variance of signed gap changes by competitor rank. These measurements can describe an effect without establishing a fixed task-label preference. [OBS:candidates/A.md] [OBS:context/LEDGER.md] [INFER]
- **A — Examine transfer to classification labels.** Compare the leading 64 principal directions of the pooled prose gap vectors with label-difference spans for Banking77, Clinic150 and TREC question classification. Report principal angles per task. If aligned decision-position errors already exist, define the captured share as \(\sum_i\|P_{\rm prose}P_{{\rm label},i} e_i\|^2/\sum_i\|P_{{\rm label},i} e_i\|^2\), reporting a zero denominator as undefined. A rank-64 isotropic span in 4,096 dimensions captures \(64/4096\), about 1.6%, in expectation. Projecting label components back onto their own full span must capture 100% of nonzero energy. A weak result limits the **pooled** representation. Local prose spans remain a separate question. [OBS:candidates/A.md] [INFER]

## Conflicts

| Disagreement | Cheapest resolving action |
|---|---|
| A treats squared logit-gap change and orthogonal projection energy as interchangeable. B uses orthogonal projection energy. They give different weights to directions within the same span. [OBS:candidates/A.md] [OBS:candidates/B.md] | Double one row of \(V\) in a CPU fixture. Its gap change doubles while the span and its projector remain fixed. Record \(\|V^\dagger Ve\|^2\) in squared hidden-state units for the ledger prediction, and \(\|Ve\|^2\) in squared logit units as a control. Only the former gives an orthogonal remainder when subtracted from total hidden-state energy. Cost is zero GPU-hours. [INFER] |
| A would retire C-0039 on agreement with the six-configuration TR ranking. B judges the specific knapsack–`s0le` pair against total hidden-state error. A high global correlation permits a reversal on that pair. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER] | Tabulate the paired full-sample orderings at each budget beside the descriptive rank correlations. Reuse E-0011 and the archived rankings at zero additional GPU-hours where available. Apply the original ledger falsifier at analysis. [INFER] |
| A proposes fresh forward passes. B’s follow-up assumes recoverable states, while the run record establishes only that the experiment is running. [OBS:STATE.yaml] [OBS:candidates/A.md] [OBS:candidates/B.md] | Inspect the artifact schema, output-head identity and one aligned prefix on CPU. Scalar energies cannot reconstruct donor projections. If prefix identities permit a targeted replay but states are missing, the review estimates roughly one GPU-hour for the matched subset. That estimate is unverified and would require a separate budgeted registration. [OBS:reviews/R2.md] [INFER] |

## Dropped

- **Duplicate full prose collection.** A’s proposed 13 configuration passes, estimated at 4–6 L40S GPU-hours, overlap the running experiment. No timing record substantiates the estimate. Retain the additional controls wherever the existing outputs permit them. [OBS:candidates/A.md] [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **Outcome-selected benchmark diagnosis.** Measuring the first token where two outputs diverge chooses the position using the outcome and provides no equivalent position for concordant outputs. The reused benchmark panel can serve as labelled diagnosis only. A future flip fixture would need a specified reference margin and perturbed margin, since a correct winner can experience a gap change of either sign. [OBS:CHARTER.md] [OBS:reviews/R1.md] [INFER]
- **Unsupported decision rules.** Falling below an isotropic null, a variance-driven advantage, and a particular six-arm correlation are additional predictions absent from C-0039. An average over varying prose tokens cannot establish C-0024 (a constant class-preference offset for fixed TREC label pairs). The alternative that permitted every outcome also provided no discriminating prediction. [OBS:knowledge/claims.jsonl] [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **A claim that pooled overlap decides metric viability.** A pooled span can miss locally informative directions. Even strong overlap alone would give no prospective evidence that a search metric selects better configurations. [INFER]

## Ranked shortlist

1. **Matched competitor substitution.** It distinguishes prefix-specific protection from protection shared across competitor sets even when both explanations predict the same full-sample reversal. It needs one archived run per configuration and budget if paired states exist. [INFER]
2. **Fidelity and random-subspace controls within the same analysis.** They show whether rank weighting, total error or generic subspace geometry reproduces the projection finding. They require no separate configuration runs and do not replace the paired test. [INFER]
3. **Pooled prose-to-label geometry, retained as a conditional diagnostic.** Principal angles cost approximately zero GPU-hours with saved token indices and output weights. Computing captured error share additionally requires aligned task states. Its narrower pooled-span interpretation gives it lower priority than the matched-prefix comparison. [INFER]

## Knowledge updates

C-0039 remains **hypothesized**. No new observation, claim-status change, or graveyard entry follows from designing the test. Neither candidate supplied a verified precedent for matched competitor substitution. A targeted literature search during synthesis did not establish priority for that comparison, so novelty remains unknown. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]

```concept
flowchart LR
  X[Common prose prefix] --> R[FP16 answer and five competitors]
  X --> E[Paired output-head input errors]
  R --> O[Own competitor span]
  R --> D["Matched donor competitors (changed)"]
  E --> P[Project the same errors twice]
  O --> P
  D --> P
  P --> C[Compare advantages within documents]
```

~~~prereg
# Preregistration — Does the projected-error advantage depend on the current competitors?

**In plain words.** Two compressed configurations can differ in how well they preserve distinctions between likely next tokens. If the knapsack has an advantage, measuring the same errors against a second plausible set of competitors tells us how much of that advantage depends on the original prefix. [INFER]

- Type: discriminative
- Target claims: C-0039 (larger total error but smaller own-competitor projected error for the knapsack at both target budgets). The follow-up tests a conditional explanation of that claim.
- Depends on: E-0011
- Question: On eligible prose prefixes showing the original reversal, is the knapsack’s advantage larger for the prefix’s own competitors than for other competitors matched on document, answer token and rank?

## Machine-readable predictions

```predictions
- claim: C-0039
  metric: own_minus_donor_energy_difference
  group: knapsack_minus_s0le_5.155_GiB
  direction: below
  threshold: 0
  why: "Conditional on the full-sample reversal, a negative difference favors current-competitor specificity at 5.155 GiB."
- claim: C-0039
  metric: own_minus_donor_energy_difference
  group: knapsack_minus_s0le_5.762_GiB
  direction: below
  threshold: 0
  why: "Conditional on the full-sample reversal, a negative difference favors current-competitor specificity at 5.762 GiB."
```

## Hypotheses under test & predictions

Let \(T,A,D\) be mean knapsack-minus-`s0le` differences in total, own-span and donor-span energy, respectively, in squared hidden-state units. All three use the same eligible recipients. Full-sample results retain E-0011’s original population and decision rule. [INFER]

| Explanation | Expected outcome at both budgets | Discriminating outcome |
|---|---|---|
| Protection depends on the current competitors. | \(T>0,\ A<0,\ A-D<0\). Donors may retain part of the advantage. [SPEC] | A clearly positive contrast opposes this directional prediction. [INFER] |
| Protection is shared across same-answer competitor sets. | \(T>0,\ A<0,\ D<0\), with \(A-D=0\) in expectation. [SPEC] | Simultaneous intervals strictly below zero favor additional own-prefix protection. An interval containing zero leaves the distinction unresolved. [INFER] |
| The underlying reversal fails. | Full-sample projected error is larger for the knapsack at either budget, or projected and total errors have the same ordering. [OBS:knowledge/claims.jsonl] | Apply E-0011’s audited full-sample decision. The conditional explanation then has no established reversal to explain. [INFER] |

## Design

- Manipulated variable: Substitute the donor’s five competitor tokens when constructing the projector.
- Controlled variables: Keep the recipient prefix, both error vectors, shared output weights, FP16 answer token, numerical span rank and document fixed. Use all distinct eligible donor prefixes with equal weight within each recipient. Require a different competitor set. Compute rank and the projector from the same float64 singular-value decomposition, retaining singular values above the largest singular value times the larger matrix dimension times machine epsilon.
- Strongest simple baseline: The matched donor preserves the shared answer direction. Report total error and full-sample own-span error separately. [INFER]
- Model and data: Reuse E-0011’s archived Qwen3-8B prose prefixes and intact knapsack, `s0le` and FP16 states at 5.155 and 5.762 GiB. Verify document and prefix alignment, reference token IDs, exact post-normalization state location and common output weights. Record the actual document and prefix counts.
- Seeds: Use one existing deterministic forward run per configuration and budget. Use seeds 11, 23 and 47 for synthetic nulls and document-bootstrap stability checks. The three seeds do not create independent model runs.
- Known-answer checks: First supply an explicit donor map and identical projectors. Own-minus-donor energy must be zero. Then use two orthogonal rank-one spans and unit errors along the opposite span. Own energy must be zero and donor energy one squared unit per row. Test eligibility separately with different token sets of known equal rank. An in-span nonzero error must have projected fraction one. Isotropic errors must approach mean fraction \(r/d\) for rank \(r\) in dimension \(d\), within Monte Carlo uncertainty. Rescaling one gap row must preserve the projector while changing its squared gap error. [INFER]

## Metrics

- Primary: Compute \(A-D\) at each budget. Average donors within recipients, recipients within documents, and eligible documents with equal weight. Resample whole documents jointly across both budgets. Use two-sided 97.5% marginal bootstrap percentile intervals for simultaneous coverage of at least nominal 95% by Bonferroni adjustment, subject to bootstrap approximation. Use 10,000 resamples per seed. Report seed 11 as primary and the other two as numerical checks.
- Coverage: Use documents with eligible aligned recipients at both budgets for joint inference. Report coverage by document, answer token, number of donors, and shared competitor count from zero to four. Report eligible and excluded prefix counts. Fewer than two eligible documents makes document-level uncertainty unassessable. With sparse coverage, restrict interpretation explicitly to the represented documents and answer tokens. [INFER]
- Secondary: Report \(T,A,D,T-A\), full-sample measurements, six-token centered-logit error, squared gap error, signed mean and variance by competitor rank, and projected fractions against isotropic and frequency-matched vocabulary nulls. Use archived six-configuration TR rankings only where aligned data exist. Report missing controls individually. [INFER]

## Decision rule

| Outcome | Interpretation | Ledger and next stage |
|---|---|---|
| E-0011 meets its audited original falsifier. | The proposed full-sample geometry fails at a target budget. | Judge C-0039 under its original rule at S8, the post-audit analysis stage. Stop the conditional test. |
| The full and eligible samples show the reversal and both specificity intervals lie below zero. | Current competitors show a larger advantage than eligible donors. Report \(D\) as well, since shared protection may coexist. | At S8 record the narrower audited observation with its coverage. |
| Both donor estimates retain an advantage but a specificity interval includes zero. | The effect survives substitution to the extent measured. Equality remains unresolved. | Record estimates at S8 and leave specificity open. |
| The contrast is positive, differs across budgets, or the eligible sample loses the reversal. | The predicted two-budget specificity result fails or depends on the selected population. | Preserve the full-sample decision and return the narrower explanation to S3, hypothesis revision. |
| The parent result is inconclusive, required artifacts are absent, checks fail, or coverage precludes inference. | The conditional explanation is unassessable. | Report the specific blocker and leave the explanation open. |

## Budget

- Max GPU-hours: 0 additional GPU-hours. The proposed matched-subset replay is outside this registration.
- Max wall-clock: One CPU batch job capped at 24 hours of execution, excluding queue wait. This is an execution limit, not a measured runtime.

## Pseudocode

```text
read the parent experiment's audited full-sample result
if the reversal is unconfirmed, report the parent outcome and stop
validate paired artifacts and synthetic fixtures
construct the own-span projector for each reference prefix
find eligible donors using document, answer, rank and competitor sets
for each eligible recipient and budget:
    measure both configurations' errors using the own projector
    measure the same errors using each donor projector
    average donor energies and form paired configuration differences
report coverage, overlap, document means and secondary controls
resample document pairs jointly and apply the registered decision table
```
~~~

~~~brief
**What changed.** We identified a way to test whether a possible compression advantage depends on the particular tokens competing to come next, using the experiment already running.

**Question.** Can the knapsack allocation distort the model’s hidden state more overall while better preserving the distinctions that matter at the current prefix?

**Result.** E-0011 (the running prose projection experiment) tests that reversal at memory budgets of 5.155 and 5.762 GiB against the existing search pick. If it finds the reversal, the follow-up keeps each observed error fixed and substitutes competitors from another prefix where the 16-bit reference predicts the same next token. A larger advantage with the original competitors would link part of the effect to the current prefix.

**Why we think so.** The design rests on mathematical reasoning. There is no audited result yet. We do not know whether enough prefixes have suitable matches or whether the necessary states were saved.

**What would prove it wrong.** The underlying explanation fails if projected error ranks the knapsack worse at either budget or follows total error in the full sample. A clearly larger advantage with substituted competitors would contradict the narrower prediction.

**Disagreements.** One model proposed judging the mechanism by a six-configuration fidelity ranking. That ranking can miss the specific reversal being tested, so it remains a secondary control.

**Next.** Inspect the saved fields and count eligible prefixes. The registered analysis uses zero additional GPU-hours.
~~~