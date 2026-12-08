# Phase C′ faithfulness check: synthesis for thread T10 (C-0039)

## Summary
I compared the synthesis with both candidates, both reviews, the ledger entry for C-0039 and the experiment queue in `STATE.yaml`. The synthesis is mostly faithful and the preregistration can be queued. Every substantive item from both candidates is either kept or dropped with a reason. Every fatal flaw the reviews raised is handled with a resolving action. The prereg is complete and costs 0 GPU-hours.

I still reject it, for two narrow reasons. The opening sentence misstates C-0039's comparison. And the term "knapsack", which Review R2 flagged as unexplained, is still never defined in the body or in the PI brief. The brief also gives the two GiB figures without saying they are memory budgets. All of these are quick text fixes, and none touches the design.

## 1. Dropped items
Nothing substantive was dropped without a reason.
- Candidate A's duplicate forward pass (13 passes, 4–6 GPU-h) was dropped because E-0011 already makes that measurement. E-0011 is the running prose projection experiment, and `STATE.yaml` confirms it is running and targets C-0039.
- A's decision-token AUROC experiment was dropped because it picks the measurement position from the outcome. A's attribution to C-0024 was dropped because a signed mean over changing prose tokens is not a fixed-label-pair offset. A's catch-all "H-irrelevant" row was dropped because it predicts every outcome.
- A's other pieces were kept:
  - the TR (full-vocabulary centred-logit MSE) Kendall-τ control;
  - the 6-token restricted TR;
  - the random-subspace and frequency-matched nulls;
  - the mean-versus-variance split;
  - the transfer test from prose subspaces to label subspaces;
  - the noise-injection fixtures and the check that the archived TR ordering reproduces.
- B's donor contrast, its document-level aggregation and its "unassessable" outcome were all kept.

## 2. Distortions and misattributions
- **The opening sentence misstates C-0039.** It describes the claim as "compression preserves directions separating likely answers despite increasing total hidden-state error". That is compression against the uncompressed model. The ledger statement compares two compressed allocations: at 5.155 and 5.762 GiB, the knapsack has *larger total error than s0le* but *smaller error energy in the subspace*. Convergent bullet 2 and the brief state this correctly, but the summary paragraph is what an outsider reads first. (Candidate B's opening had the same paraphrase, and the synthesis copied it.)
- **Minor.** Convergent bullet 1 says both candidates use "the same Qwen3-8B prose prefixes". A actually proposed new passes on 16 gov_report documents at 16K tokens, while B proposed reusing E-0011's prefixes. This is not decision-relevant.
- No speculation was promoted to fact. The prereg's hypothesis rows stay speculative, and the brief says the support is "reasoning only".

## 3. Conflicts
All three conflicts end in a concrete action rather than an argument:
- **Projection energy versus squared logit-gap energy** (‖V†Ve‖² versus ‖Ve‖²): a synthetic fixture that doubles one row, plus reporting both quantities.
- **TR-concordance falsifier versus the ledger's paired falsifier**: tabulate both, and apply the ledger falsifier.
- **New passes versus reusing E-0011**: inspect E-0011's manifests first, at 0 GPU-hours.

Choosing the orthogonal projector for the ledger prediction is justified by the claim's own wording ("error energy in the subspace spanned by…"), and gap energy is kept as a control.

## 4. Review flags
- R1's fatal flaws for A (projection energy conflated with gap error; the six-arm ranking used as a falsifier) are both handled.
- R2's fatal flaw for A (it duplicates E-0011) is handled.
- R1's fixable points are all reflected in the prereg:
  - an explicit donor map, with eligibility tested separately;
  - counts of shared competitors;
  - the post-normalization head input as the measured tensor;
  - a definition of "captured share";
  - a rule for when donor coverage is too sparse.
- **R2's clarity flag was ignored.** R2 said that calling the comparator "the knapsack" without saying what it is will lose an outsider. Neither the synthesis body nor the brief ever says what the knapsack allocation is. The body also refers to "six configurations" (in the Conflicts table and the Dropped section) without naming them; R2 flagged that the other arm names were undefined.

## 5 / 5c. Machine-readable blocks and queue admission
- No claim IDs are added, so the next free ID, C-0049, is unaffected. No status change or graveyard entry is proposed, which is consistent with having no new evidence.
- The prereg is complete:
  - type, target and a dependency on E-0011, which exists and is running;
  - a `predictions` block with metric, group, direction and threshold;
  - known-answer fixtures;
  - seeds, coverage rule, metrics, simultaneous intervals (Bonferroni 1.25th/98.75th percentiles, correct for two intervals) and a priority-ordered decision rule;
  - pseudocode and a budget of 0 GPU-hours, under the 64 GPU-hour per-experiment cap.
- It is runnable as written. If E-0011 did not save the states it needs, decision row 3 records the result as unassessable instead of leaving the slot stuck.
- The YAML is valid.

## 6. Readability for an outsider
These passages need fixing:
- **Body, opening sentence:** misstates the comparison (see item 2).
- **Body, throughout:** "knapsack allocation" is never defined. One clause would do: it is the baseline mixed-precision/compression allocation chosen by a knapsack solver. The project treats it as a baseline only.
- **Body, Conflicts row 2 and Dropped:** "six configurations" needs the list (knapsack, s0le and the four other independent search arms), or one sentence saying what they are.

## Brief
- "The knapsack allocation" is used without any explanation, and "the existing search pick" is not tied to a name. The brief is otherwise in English, has all sections, contains no evidence tags or A/B labels, and does not overstate anything: it says "reasoning only" and that the outcome is unknown.
- "At both 5.155 and 5.762 GiB" does not say these are memory budgets for the compressed Qwen3-8B model.

## 7. Research overview
There is no `research-md` block in this synthesis, so there is nothing to check.

```verdict
approved: false
issues:
  - "Synthesis opening sentence misstates C-0039 as 'compression preserves answer-separating directions despite increasing total hidden-state error' (compression vs FP16); the ledger claim is comparative: at 5.155 and 5.762 GiB the knapsack allocation has larger total final-hidden-state error than s0le but smaller error energy in the answer-minus-competitor unembedding subspace. Rewrite the sentence to state the knapsack-vs-s0le comparison."
  - "The term 'knapsack allocation' is never defined in the synthesis body or the brief, although Review R2 flagged this exact gap. Add one clause at first use in both places saying what it is (the baseline compression allocation chosen by a knapsack solver, used only as a baseline)."
  - "Conflicts row 2 and the Dropped section refer to 'six configurations' / 'six-configuration rank correlations' without naming them; list the arms (knapsack, s0le and the four other independent search arms rjsd, sgap, genome, cpf) or describe them in one sentence."
  - "Brief: state that 5.155 and 5.762 GiB are the two target memory budgets for the compressed Qwen3-8B model, and name the 'existing search pick' (s0le, the allocation selected by the existing search) at first use."
```