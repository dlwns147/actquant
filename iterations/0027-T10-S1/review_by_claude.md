# Phase B review: thread T10 (C-0039, error in answer-separating directions)

## Summary
I read both candidates and checked their main factual claims against `STATE.yaml`, `knowledge/claims.jsonl` and `knowledge/graveyard.jsonl`. Candidate A's top proposal mostly repeats E-0011, the projection experiment on non-benchmark prose that is already running and targets C-0039. Candidate A never mentions E-0011. Candidate B builds on E-0011 and proposes a zero-GPU follow-up that separates two explanations which E-0011 alone cannot tell apart. That follow-up is narrow, and it depends on saved artifacts that may not exist. I prefer B with moderate confidence. A still has unique pieces worth keeping: the check against TR (centred-logit MSE, the archived fidelity reading), the random-subspace null, and the prose-to-task transfer test.

---

## Candidate A

### Fatal flaws
1. **Proposal 1 duplicates a running experiment.** The queue in `STATE.yaml` lists E-0011 (thread `main`, status `running`, target C-0039). The project directive of 12-03 03:45 created it as the C-0039 GPU proof of concept, and its Slurm outputs are to be reused, not rerun. A never names E-0011. It proposes 13 new L40S passes (about 4–6 GPU-h) to measure in-subspace energy E_in, the remaining energy E_⊥ and total error on 16 gov_report prose documents for the same arms and budgets. That is the measurement E-0011 already makes. Spending GPU time on a duplicate breaks the "information gain per GPU-hour" ranking the stage asks for. The parts of A that add something (the TR control, the random-subspace null, the signed-mean versus variance split) could all be computed from E-0011's outputs.

### Evidence problems
- I found no fabricated citations, because A cites no papers. A openly says it did no literature search. That fails the 12-02 directive to verify every research gap against literature found in the session, though A is honest about it.
- The internal references check out against the ledger:
  - C-0002: TR ranks the knapsack below s0le at both targets.
  - G-0084: the R10 spectral S reading, where the trace control equalled or beat S.
  - G-0022: one-sided margin erosion.
  - C-0005: 38 versus 5 uniquely-correct ICL items at 5.762 GiB.
  - C-0006: s0le's json_kv suffix-copy errors.
- "About 0.3 GPU-h per pass" is presented as coming from earlier probe timings, but no file is cited for it. It should be tagged as an estimate.

### Fixable weaknesses
- **Proposal 2 uses verdict items and the over-used panel, and A admits it cannot support a metric.** It also builds the subspace S from the gold label's first token, even though C-0005 says first-token top-1 is 1.000 for both arms. A notices this and moves to the first token where the arms diverge. But that position depends on the outputs, which introduces selection bias into the AUROC.
- **The H-irrelevant row in Proposal 1's table predicts "either" for every column.** By the stage's own rule, a hypothesis that predicts every outcome adds nothing to the table.
- **Both A and B use the same top-5 competitor set, but define the energy differently.** A uses the Gram metric (logit-gap energy). B uses an orthogonal projector. These rank arms differently whenever the difference vectors are far from orthogonal. A synthesis should pick one and state why.

### Unique value (keep in the synthesis)
- The test of whether E_in simply reproduces TR: a Kendall τ against TR across six arms, plus a 6-token TR control. This is the most direct guard against C-0039 being "another fidelity variant".
- Known-answer fixtures for injected noise:
  - isotropic noise should give ρ = E_in/‖δh‖² ≈ 5/4096;
  - noise along the answer-minus-competitor direction should give ρ ≈ 1.
- The split of the signed gap error into its mean over positions and its variance. A difference in the mean would point to C-0024's constant class-preference offset (thread T01) rather than to C-0039.
- Proposal 3: principal angles between the pooled prose subspace and the label subspaces of banking77, clinic150 and TREC, at about 0 GPU-h. This decides whether a benchmark-free E_in can serve as a metric at all.

### Clarity
The writing is generally clear. TR, s0le and the arm names rjsd, sgap, genome and cpf are not defined at first use.

---

## Candidate B

### Fatal flaws
None.

### Evidence problems
- B tags its reading of `knowledge/claims.jsonl` and `STATE.yaml` as `[OBS:…]`. That is a bookkeeping use of the tag, not an experimental observation, but it is accurate: E-0011 is running and targets C-0039.
- B cites no papers and does no literature check, so it has the same gap as A against the 12-02 directive, and unlike A it does not admit it.

### Fixable weaknesses
- **Feasibility is unknown.** B needs per-position error vectors or recoverable hidden states, and scalar energies are not enough. B says so and allows an "unassessable" outcome, but it does not give the cheap fallback. That fallback is to recompute the hidden states for the matched subset only, at roughly 1 GPU-h.
- **Donors may be sparse.** A donor must be a prefix in the same document with the same FP16 answer token and a different competitor set. That is plausible for frequent tokens, but it biases the sample toward function words. B reports coverage but does not say what happens to the interpretation under that bias.
- **The follow-up only means something if E-0011 shows the reversal.** If E-0011 falsifies C-0039, this whole proposal is moot. B lists this as one row of its table, but the stage asked for up to three proposals, and B gives only one, with no hedge for the falsifying outcome. Two things are missing: A's check against TR, and A's prose-to-task transfer test.
- **The "orthogonal projector" energy is not the logit-gap error energy.** B's claim that it "measures the part of the perturbation capable of changing those five logit differences" holds for the span, not for the magnitude.

### Unique value (keep in the synthesis)
- **Builds on E-0011 instead of repeating it.**
- **The own-prefix versus donor-prefix contrast (A−D).** Here A is the energy in this prefix's own competitor subspace and D the energy in the subspace of a donor prefix with the same answer token. The contrast separates two readings: the knapsack protecting this prefix's competitors, or protecting directions shared by an answer token.
- Clean fixtures for the analysis code:
  - giving every prefix the same projector must yield A−D = 0;
  - two orthogonal rank-one projectors with swapped errors must yield own-prefix energy 0 and donor energy 1.
- Statistics that respect the data: average within documents first, then compute simultaneous intervals across the two budgets.

### Clarity
B is dense but self-contained. T, A and D are defined. Calling the knapsack "the intact Qwen3-8B knapsack comparator" without saying what the knapsack is will lose an outsider.

---

## Head-to-head
B is more useful for the next step. It respects the running E-0011 and costs no GPU, and its contrast is something E-0011's original prediction cannot resolve. A's top proposal would re-measure E-0011's quantity on new GPU time. A's best parts are the TR τ control, the noise-injection nulls and the transfer test in Proposal 3. All of them can run on E-0011's outputs and should be merged into B's plan. A synthesis should ask E-0011's analysis to report A's TR and random-subspace controls, and should add B's donor contrast as the S1 follow-up.

```verdict
preferred: B
fatal:
  A: ["Top proposal re-measures what running experiment E-0011 (C-0039 prose projection PoC) already measures and never acknowledges E-0011, spending 4-6 new GPU-h on a duplicate"]
  B: []
fabrication_suspected:
  A: []
  B: []
```