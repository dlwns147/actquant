**C-0042 (shuffle agreement predicts the archived benchmark winner) is refuted.** In E-0012 (the audited synthetic shuffle test), the more stable configuration lost the archived comparison at three of four memory budgets. Two reversals were enough under the locked rule, and all three persisted across the three prompt-generator seeds. [OBS:E-0012] At 5.155 GiB, repeated wrong first tokens explain the stability advantage on the synthetic items. The other target budget has no resolved stability winner, so the two-budget mechanism remains open. [OBS:E-0015] E-0016 (the archived-item test) correctly stopped at its gate, and the same gate calls for cancelling queued E-0017 (the configuration-pool test). Neither downstream hypothesis has been measured. [OBS:E-0016] [OBS:experiment/prereg.md]

### C-0042 — The four-budget ranking test

E-0012 compared two compressed Qwen3-8B configurations at equal memory. The knapsack baseline uses a multiple-choice knapsack allocation. `s0le` is the allocation selected by searching for low next-token divergence from the 16-bit reference. Agreement is the fraction of the six unordered pairs of four prompt orders that yield the same first output token. Each of 201 prompts receives equal weight. The rule retains the hypothesis for replication if all four signs match without saturation. It falsifies the hypothesis if at least two signs oppose the archived winners or every arm exceeds 0.98 agreement. [OBS:E-0012]

I recomputed the seed means from the paired item rows. Differences below are **knapsack minus `s0le`**, in agreement-share units. The standard deviation is across three generator seeds with 67 prompts each. The separate 95% intervals are the upstream paired item-bootstrap intervals. There was one deterministic decoding run per configuration and budget. [OBS:results_inbox/E-0015/results/per_item_components.csv] [OBS:E-0012]

| Budget (GiB) | Archived winner | Seed 0 | Seed 1 | Seed 2 | Mean ± seed SD | 95% item interval |
|---|---|---:|---:|---:|---:|---:|
| 4.548 | `s0le` | +0.095 | +0.037 | +0.050 | +0.061 ± 0.030 | [+0.018, +0.104] |
| 5.155 | Knapsack | −0.102 | −0.102 | −0.047 | −0.084 ± 0.032 | [−0.119, −0.050] |
| 5.357 | `s0le` | +0.144 | +0.157 | +0.104 | +0.135 ± 0.027 | [+0.096, +0.176] |
| 5.762 | Knapsack | +0.042 | −0.055 | +0.022 | +0.003 ± 0.051 | [−0.033, +0.040] |

The fourth point estimate matched the archived sign, but its interval spans zero. The highest arm agreement was 0.902, so the sign reversals alone trigger the falsifier. Identical-order repeats matched on every item in every arm-budget cell, and a planted constant-wrong arm scored 1.0 agreement with zero accuracy. The proposed ledger change is `refuted` with evidence `{"type":"experiment","ref":"E-0012"}`. The finding applies to the registered synthetic probe and these fixed allocations. [OBS:E-0012]

### E-0015 — What the configurations repeated

E-0015 decomposed the archived pairs into repeated correct answers, repeated wrong answers, different valid answers and invalid pairs. The original scorer accepts every generated token, so the invalid share is zero. All three fixture groups passed, including reversal of row order, the invalid-pair example and the planted 16-bit-reference regression. Reconstruction error was zero for every item and all eight arm-budget means. The numerical execution report agrees with the final result files. The audit records conflict, however. The written review passes the corrected analysis, while `audit.json` records `pass: false` and `decisive_pass: false`. I treat the decomposition as descriptive and propose no status change from it. [OBS:results_inbox/E-0015/results/fixtures.json] [OBS:E-0015] [OBS:results_inbox/E-0015/audit.json] [OBS:results_inbox/E-0015/audit_codex.md]

**C-0050 (extra agreement comes from repeating errors) — open.** The registered rule requires a resolved stability winner at both targets. At each, its excess repeated-wrong share must be positive, exceed its excess repeated-correct share with an interval above zero, and accompany no accuracy advantage. The reverse component ordering at both targets would refute the claim. At 5.155 GiB, `s0le` minus knapsack was +0.113 [0.074, 0.153] for repeated-wrong pairs, −0.029 [−0.051, −0.008] for repeated-correct pairs, and −0.076 [−0.103, −0.051] for accuracy. The wrong-minus-correct excess was +0.162, +0.157 and +0.107 by seed, averaging +0.142 [0.091, 0.197]. At 5.762 GiB the stability interval crosses zero, so the registered winner-oriented quantity is undefined. [OBS:E-0015]

The retrieval tokens narrow the interpretation. Counting unordered pairs directly from the four saved answers, `The` accounts for **498 of 498** repeated-wrong retrieval pairs for `s0le` and **367 of 367** for knapsack at 5.155 GiB. This establishes repetition of a sentence-opening token. Whether the model would subsequently produce the correct value is unknown. The cheapest discriminating check is to continue decoding the same retrieval prompts through the answer and score first-token agreement beside extracted-value agreement. A fresh, independently sized item sample at 5.762 GiB would address the unresolved stability ordering. [OBS:results_inbox/E-0015/results/per_item_components.csv] [INFER]

**C-0049 (agreement is explained by fidelity to the 16-bit model) — open.** Support requires significant, same-sign agreement and reference-match differences, a positive regression slope, and an intercept interval wholly within ±0.01 at both targets. A same-sign intercept excluding zero and retaining at least half the original gap at either target would refute the claim. No aligned 16-bit floating-point (FP16) answers were collected, so neither slope nor intercept is estimable. The missing arm triggers the registered design review. If the fidelity question is pursued independently, decode only the missing FP16 arm on the saved permutations first. The compressed outputs can be reused, and the unresolved original difference at 5.762 GiB still limits the support branch. [OBS:E-0015] [INFER]

**C-0051 (gold-document position explains the gap) — open.** Support requires three results at both targets: a resolved document-minus-demonstration generator contrast, a demonstration interval inside ±0.01, and a resolved middle-minus-edge position contrast. In order of increasing target budget, the generator contrasts were −0.127 [−0.194, −0.058] and −0.020 [−0.092, +0.051]. The demonstration differences were −0.021 [−0.051, +0.008] and +0.013 [−0.003, +0.033]. Neither establishes equivalence. Neither the same-sign demonstration falsifier nor generator-contrast equivalence was established. [OBS:E-0015]

The preregistration required saved gold positions. The executor reconstructed them from the generator, checked the prompt hashes, and obtained exploratory middle-minus-edge differences of +0.023 [−0.067, +0.114] and −0.017 [−0.115, +0.084]. These intervals allow position effects in either direction. The document and demonstration generators also differ in task content. A direct follow-up would move the gold record between prespecified middle and edge slots **within the same retrieval item**, save its slot at generation, and measure the paired change in extracted-answer agreement. [OBS:E-0015] [INFER]

### Downstream claims and queue decision

**C-0053 (knapsack is more stable on archived items at equal original correctness) — open.** E-0016 required positive knapsack-minus-`s0le` agreement intervals in both the originally both-correct and both-wrong strata at both targets. An interval wholly at or below zero in a qualifying stratum would refute the claim. A stratum below 15 items or an interval crossing zero would leave it unresolved. The audited gate reproduced the upstream falsifier and cancelled the run before sampling. There are zero measured strata, no seed estimates, and no outcome for the 98% original-answer reproduction check. The report agrees with the empty metric arrays. Any independently motivated future registration should include all four comparisons in its machine-readable predictions. The cancelled registration omitted the both-correct comparison at 5.155 GiB from that list. [OBS:E-0016]

**C-0052 (agreement ranks a pool of configurations better than the existing search score) — open.** E-0017 requires positive within-budget rank correlations at both targets, a positive lower bound on their mean, and a positive lower bound on the mean advantage over the negative divergence score. Its falsifiers include a nonpositive upper bound on either mean comparison or registered saturation. No pool correlation was measured. **Cancel E-0017 unrun under its locked gate.** The three pairwise reversals settle C-0042 but cannot supply a pool correlation. The next warranted step is the design review of the missing reference arm and first-token scoring. [OBS:experiment/prereg.md] [OBS:E-0012] [INFER]

```verdict
pass: true
claims:
  C-0042: refuted
  C-0049: open
  C-0050: open
  C-0051: open
  C-0052: open
  C-0053: open
issues:
  - issue: "The written audit of the agreement decomposition passes, while its machine-readable audit records failure. The discrepancy affects evidence eligibility, although all three mechanism claims remain open. [OBS:results_inbox/E-0015/audit.json] [OBS:results_inbox/E-0015/audit_codex.md]"
    counter_proposal: "Reconcile the machine-readable disposition against the final signed review before using the decomposition for a ledger status change."
    severity: minor
  - issue: "At 5.155 GiB every repeated-wrong retrieval pair in both configurations repeats the token The, leaving the eventual retrieved value unknown. [OBS:results_inbox/E-0015/results/per_item_components.csv]"
    counter_proposal: "Continue decoding the saved retrieval prompts through the answer and compare agreement on the extracted value with agreement on the first token."
    severity: minor
  - issue: "The archived-item registration specifies four primary stratum comparisons in prose and three in its machine-readable list. The gate cancelled the experiment before the omission affected a result. [OBS:E-0016]"
    counter_proposal: "If the archived-item hypothesis receives independent motivation, include both correctness strata at both budgets in the new registration and retain the original-answer reproduction check."
    severity: minor
```