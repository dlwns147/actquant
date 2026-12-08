The synthesis is faithful to both candidates and both reviews, so I approve it. I compared it against both candidate proposals, both blind reviews and the project log. I found no fabrication, no claim made stronger than its support, and no substantive item dropped without a reason. The preregistration can be run as written. I'm fairly confident in this verdict. The only weaknesses are minor and listed under item 6 below; none of them is a validity problem.

## Checks

**1. Dropped items.** Every substantive item from either candidate is kept or dropped with a stated reason:
- Candidate A's free precision-coverage check is now the CPU gate in the preregistration.
- A's one-module-at-a-time dose-response sweep is ranked second, with the reason: it changes total precision and costs more.
- A's per-task check against historical benchmark scores is ranked third and limited to rejection.
- A's breakdown of output events (wrong label, copied suffix, early stop) is kept as a secondary endpoint.
- A's open question to the PI about reading the knapsack's allocation is dropped with a reason: the charter forbids using that allocation, which is also what review R2 said.
- A's 24 module groups, its "known" two-bit cliff and its slope-ratio threshold of 3 are dropped, each with the reason both reviews gave.
- Candidate B's design is kept whole: bit permutations that keep mean precision fixed, a sealed holdout, a control that uses the same modules' raw bit widths, and simulations with planted known answers.

**2. Distortion or misattribution.**
- The prior log result (the 12-01 part-swap experiment) is reported accurately when checked against `context/PROJECT_recent.md`. The effect was spread over the gate, up and down projections, no single projection carried half of it, swapping the feed-forward weights changed TREC accuracy by about 8.87 points at 5.762 GiB, and the effect was smaller and depended on the rest of the configuration at 5.155 GiB.
- The calibration accuracies (98.8% versus 59.0%) and the never-run plan for eight memory-preserving permutations are also reported correctly.
- The synthesis does not repeat the log's "adds up" wording. That reads as deliberate, since the charter excludes additive decompositions, and it is not a distortion.
- Speculation stays tagged as speculation. The budget, for example, is still tagged as an untimed estimate.

**3. Conflicts.** All three disagreements become actions rather than being settled by argument:
- local sweep versus fixed-inventory transfer: run the holdout test first;
- whether the result can support the benchmark mechanism: inspect the frozen search picks for crossings after the model is locked;
- accuracy near ceiling at 5.762 GiB: simulate paired errors on CPU and keep the decision margin as a recorded endpoint.

**4. Review flags.** Every flag from the reviews is addressed:
- R1's point about the missed 12-01 result is now included.
- R1's count of independent arms is corrected from eight to five.
- R2's fatal flaw (Candidate A let a local sweep accept or retire the benchmark mechanism) is removed.
- R2's degenerate mean-bit control is fixed by centering within each inventory.
- R2's request for power at realistic noise, not just noiseless recovery, is met.
- The failed revival of G-0023 (the retired additive single-module price model) is handled.
- Multiple comparisons are dealt with by fitting on discovery data and testing on a sealed holdout.

**5. Machine-readable blocks.** No claim or graveyard entries are changed, so the next free claim ID (C-0046) is not used. The `refs-jsonl` and `predictions` blocks parse as valid. HAQ (arXiv:1811.08886) was confirmed as a real paper by both reviews.

**5c. Queue admission.** The preregistration meets every requirement:
- the estimate of 8–24 GPU-hours and the hard maximum of 64 stay within the charter's per-experiment cap;
- it has known-answer checks: planted mean-only, linear and single-knee responses, plus identical duplicate runs of the 16-bit reference;
- its `predictions` block gives a metric, direction and threshold for each of the four gains;
- it depends on no other experiment.

**6. Readability.** The body is understandable without opening other files. I noticed three small gaps, none serious enough to reject:
- The arm names (`rjsd`, `sgap`, `genome`, `cpf`) are not explained.
- The `predictions` threshold of 0 does not mention the simultaneous lower-bound rule. The decision rule states it instead.
- The brief's "Result" heading describes a proposal, not a result.

Otherwise the brief has every section, uses no tags, IDs or candidate labels, and does not overstate anything.

**7. Research overview.** The synthesis has no overview block, which is allowed.

```verdict
approved: true
issues: []
```