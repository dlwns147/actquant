# Phase B blind review, thread T11 (C-0042: answer stability under shuffling)

## Summary

Both candidates address C-0042. That claim says the benchmark ranking of compressed configurations follows how often each configuration gives the same answer when demonstrations or documents are shuffled in ways that leave the correct answer unchanged. No FP16 reference is used.

- **Candidate A** notices that E-0012, a running experiment that targets C-0042, already exists. It adds one analysis at 0 GPU-hours (GPU-h) to E-0012's saved outputs: does the more stable configuration repeat the correct answer or the same wrong answer?
- **Candidate B** proposes three new GPU experiments, about 20, 14 and 28 GPU-h. It never mentions E-0012, and its top proposal mostly repeats E-0012's test of the four budget signs.

I prefer A for the next step because it costs nothing and duplicates nothing. B has several pieces that should survive into the synthesis, chiefly the fidelity-confound hypothesis and the experiment that generalizes across a pool of configurations. My confidence that B's Proposal 1 overlaps E-0012 is moderate to high. STATE.yaml records E-0012 as running, in thread main, created in iteration 15, targeting only C-0042. C-0042's own prediction is the four-budget synthetic test B proposes. The E-0012 preregistration itself is not in the bundle, so I could not compare designs line by line.

## Candidate A

### Fatal flaws
None.

### Evidence problems
- **Citation checked and correct.** I searched for the citation in this session: *Fantastically Ordered Prompts and Where to Find Them: Overcoming Few-Shot Prompt Order Sensitivity* (Lu et al., ACL 2022) is arXiv:2104.08786. A's summary of it is accurate: order sensitivity is established, but nothing is said about compression.
- **A tag claims slightly more than the source shows.** A calls E-0012 "the synthetic shuffle probe" and tags it `[OBS:STATE.yaml]`. STATE.yaml only shows that E-0012 targets C-0042 and is running. The word "synthetic" comes from C-0042's prediction text, not from STATE. This is minor, but the tag claims more than STATE records.

### Fixable weaknesses
1. **The fidelity confound is missing from the rival hypotheses.** The project's most damaging prior pattern is that every FP16-fidelity reading ranks the knapsack below `s0le` at 5.155 and 5.762 GiB (CHARTER §6). If shuffle agreement is only a proxy for agreement with FP16, A's same-correct / same-wrong split cannot detect that. A should report each arm's FP16 match rate next to the agreement split.
2. **The added value depends on unknowns.** The plan needs E-0012 to have saved item-level rows: item id, permutation, generated answer and gold answer. E-0012's preregistered analysis may already include a correctness cross-tab, since C-0042 states "correctness is reported separately". A admits the first unknown but not the second. The cheapest check is to read the E-0012 preregistration and its output schema before claiming any new information.
3. **This is an analysis plan, not a new observation.** "Same-correct vs same-wrong" is the cross-tabulation of agreement against accuracy. Its value is in interpreting C-0042's mechanism; it cannot change the outcome of the ranking test. A says so correctly ("would qualify the mechanism"), but it should not be presented as the thread's main discriminating experiment.
4. **Only one proposal.** The stage allows up to three, so this is not a violation. But A leaves nothing ready to queue if E-0012 lacks item-level outputs.

### Unique value (keep in the synthesis)
- **The E-0012 overlap.** A is the only candidate to identify E-0012 as the nearest prior attempt, and so it avoids a duplicate GPU run.
- **The same-correct / same-wrong / different / invalid split,** averaged within each item first and resampled by original item. The known-answer fixture is correct: outputs A,A,B and B,B,A both have 1/3 agreement but opposite composition, and the analysis must also be invariant to row order.
- **The logit check.** At the first token where the two answers diverge, report the gold-minus-repeated-wrong logit gap, and flag a scoring audit if the parser and the tokens disagree.
- **The 4.548 GiB caveat.** The archived knapsack-minus-`s0le` verdict at 4.548 GiB is −1.31 with a 95% interval of [−2.62, +0.04], which crosses zero. A "correct sign" there is weak evidence. B ignores this.

### Clarity
The writing is mostly clear. "S8" is explained, and the knapsack and `s0le` are introduced. The comparison table needs a third column for FP16 match.

## Candidate B

### Fatal flaws
1. **The top proposal repeats a running experiment without saying so.** STATE.yaml lists E-0012 as running and targeting C-0042. C-0042's only registered prediction is the four-budget synthetic test. B's Proposal 1 is a synthetic shuffle-agreement probe of the knapsack against `s0le` at the same four budgets, with C-0042's own falsifier. The 12-02 directive says each proposal must name its nearest previous attempt. B names R14 NL, PERM and FD, but not the running experiment on the same claim. As a result, B's ranking ("Proposal 1 … no dependency on another thread") and its ~20 GPU-h estimate of information gain are wrong. The rival hypotheses H-fid and H-pos are new relative to the bare claim, so they could be added to E-0012's analysis instead.

### Evidence problems
- I checked B's ledger references against `context/LEDGER.md`. PERM (spectral permutation control, mean concordance 0.47, descriptive only), FD (first divergence from teacher text, did not replicate) and R14 NL (self-noise nonlinearity index, closed before running) are all correct.
- B honestly marks Lu et al. and "Lost in the Middle" as unverified recollections, which follows the rules. It still does not meet the 12-02 directive to verify every gap against literature found in this session. Lu et al. exists (arXiv:2104.08786, verified above).
- None suspected as fabricated.

### Fixable weaknesses
1. **The ceiling falsifier can be avoided by tuning the generator.** B's sanity check says that if FP16 agreement is at or above 0.99, "the generator is too easy and must be made harder before any arm is read". C-0042's `falsified_by` includes "every arm's agreement > 0.98". If the generator is made harder until it stops saturating, the H-ceil outcome can never happen. Any difficulty adjustment should use FP16 only, under a rule fixed before tuning, and the saturation result should be reported, not hidden.
2. **Proposal 2's control is confounded by item difficulty.** B compares `s0le`'s stability on the items the knapsack alone gets right with its stability on items both arms get right. Wrong answers are less stable than right ones under perturbation for any model, so H-stab's prediction ("lower") would appear even if C-0042 were false. Better controls:
   - compare the knapsack's own stability on its 5 losses at 5.762 GiB;
   - or compare items both arms get wrong;
   - or condition on correctness and compare the arms within each stratum.
3. **The "partial correlation with FP16 match, across items" row is underspecified.** It is not said which variables are correlated or what the null distribution is. As written, "clearly nonzero" is not a testable criterion.
4. **The determinism check is weak.** Rerunning one order with greedy decoding will give 1.000 almost by construction. The damaged control (uniform 2-bit KV cache) is the useful known-answer check.
5. **The 4.548 GiB interval is ignored.** That archived sign has a 95% interval crossing zero, so counting a "correct sign at 3 of 4 budgets" weights a noisy cell the same as the others.
6. **Proposal 3 depends on T07**, the thread scoring a uniform feasible sample against the knapsack on fresh items. B says so. Its cost (~28 GPU-h) is reasonable, but it cannot be queued now.

### Unique value (keep in the synthesis)
- **H-fid (the fidelity confound),** with a reading that separates it from H-stab. This is the most important rival given the project's history, and A lacks it.
- **H-pos (position, not identity),** tested by contrasting demonstration shuffles with document shuffles, with gold-document position split into quintiles. It links to C-0043 (key collision).
- **Damaged-control sanity check:** a uniform 2-bit KV cache must have lower agreement than FP16, with a confidence interval that excludes zero.
- **Proposal 3:** rank correlation between agreement and verdict across T07's knapsack-independent uniform pool, with J as the comparator. B correctly notes that only this experiment could promote C-0042 to a candidate search metric.
- **Proposal 2:** a mechanism check on the historical discordant items, used only as labelled diagnosis (charter-compliant), after the control in weakness 2 is fixed.

### Clarity
The writing is generally clear. IDs C-0039, C-0041 and T07 are explained. The partial-correlation row needs a definition.

## Head-to-head

A is more useful for the project's next step. It finds that C-0042 is already under test by E-0012 and adds a 0 GPU-h analysis that separates stability on correct answers from stability on repeated errors. B's top proposal would spend ~20 GPU-h repeating E-0012. The synthesis should take A's plan as the immediate step. It should fold B's H-fid and H-pos readings and its damaged-arm control into the E-0012 analysis if the saved outputs allow it, and keep B's Proposal 3 (pool-level correlation) as the follow-up once T07's verdict exists.

```verdict
preferred: A
fatal:
  A: []
  B: ["Top proposal (synthetic four-budget shuffle-agreement probe, ~20 GPU-h) repeats running experiment E-0012, which already targets C-0042, and B never names E-0012 as the nearest prior attempt"]
fabrication_suspected:
  A: []
  B: []
```

Sources:
- [Fantastically Ordered Prompts and Where to Find Them (arXiv:2104.08786)](https://arxiv.org/abs/2104.08786v1)
- [ACL Anthology 2022.acl-long.556](https://aclanthology.org/2022.acl-long.556)