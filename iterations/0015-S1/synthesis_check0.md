## Faithfulness check: synthesis for S1, iteration 15

**Summary.** I compared `synthesis.md` with both candidates, both reviews and the ledger entries for the focus claims. The synthesis is faithful. Every substantive item from either candidate is kept or dropped with a stated reason. Both reviews' main objections are dealt with: Candidate A's reversed reading of C-0036, its 4/4096 constant, the missing stop-decision data, Candidate B's narrow retrieval-only probe, and B's overlapping memory-audit decision rows. Disagreements are settled by actions, not by argument. I found one validity problem that blocks approval. The machine-readable prediction for C-0036 tests a different criterion from the one registered in the ledger, so the engine could record a wrong verdict. Everything else is minor.

### 1. Dropped items
- Nothing substantive is dropped without a reason. Candidate A's literature caveat is missing: no literature was searched, so the novelty of C-0039 (error along answer-separating directions) and C-0042 (answer stability under shuffles) is unverified. So is A's FP16 self-shuffle sanity check. Both are minor and do not block approval.
- A's "if both mechanisms fail, both go to the graveyard" becomes "record the contrary result for audit". That is acceptable.

### 2. Distortion or misattribution
None found. The synthesis states B's description of C-0042 correctly as answer-preserving shuffles. It labels the two control-budget winners as winners by point estimate. It describes the throughput estimates as unmeasured.

### 3. Conflicts
All four conflicts become concrete actions. These are: run both CPU reads together; read the registered question; freeze a manifest that includes classification prompts and run a timed pilot; and require a threshold before any retrieval GPU work.

### 4. Review flags
- Reviewer R2's fatal flaw in A (a flip in C-0036 counted as support) is moved to the Dropped section with its reason.
- R1's points are adopted: the 5-dimensional span (fixed through the measured rank), the stop-decision precondition and the classification prompts.
- R2's points are adopted: the scripted record and position selectors, the 1/16 chance figure dropped, and C-0039 limited to the two target budgets.

### 5. Machine-readable blocks and preregistrations
- **Blocking problem: the C-0036 prediction does not match the ledger.**
  - The ledger's registered prediction for C-0036 (whether the six-task panel keeps the sign of the eight-family contrast) concerns the target budgets. The jointly resampled 95% interval for the six-task minus eight-family difference must cover zero at 5.155 and 5.762 GiB. The registered falsifier is a sign flip at a target budget whose interval excludes zero.
  - The preregistration's `predictions` entry instead uses `number_of_budgets_with_matching_contrast_sign above 9`. That requires all ten signs to match and does not encode the interval condition at all.
  - Example of the failure: an uncertain sign flip at a non-target budget such as 4.548 GiB would fail this metric even though the claim's own falsifier is not met. The prereg's decision rule treats that same case as "report direction and magnitude separately", so the rule contradicts the metric.
  - Fix: register the interval condition at both targets as the primary prediction metric. Keep the ten-budget sign count as a descriptive, secondary output.
- The other blocks are runnable as written. The C-0037 (memory miscounting) and C-0039 metrics match the ledger. Budgets are 0, 8 and 8 GPU-hours, well under the 64 GPU-hour cap. Every prereg has known-answer tests, and "Depends on: none" is valid.
- The YAML is valid. No claim statuses change, and no new IDs are assigned.

### 6. Readability
The body is understandable to an outsider: IDs and threads are explained at first use. The brief is complete and in English, and it overstates nothing. Two small weaknesses:
- The section headed "Result." describes the plan, not a result.
- "Knapsack allocator" is never described, for example as a sensitivity-based baseline allocator.

Neither blocks approval.

### 7. Research overview
No `research-md` block is present, which is allowed.

```verdict
approved: false
issues:
  - "The C-0036 entry in the first preregistration's predictions block (metric number_of_budgets_with_matching_contrast_sign, threshold above 9) does not match the ledger's registered prediction, which requires the jointly resampled 95% interval of the six-task minus eight-family contrast difference to cover zero at both target budgets 5.155 and 5.762 GiB. It also contradicts the prereg's own decision rule, because an uncertain sign flip at a non-target budget would fail the metric without meeting the registered falsifier. Make the target-budget interval condition the primary prediction metric and keep the ten-budget sign count as a descriptive secondary output."
  - "Non-blocking: restore Candidate A's caveat that no literature was searched, so the novelty of the decision-subspace and shuffle-stability diagnostics is unverified. Rename the brief's 'Result.' heading (for example to 'Plan.') and describe the knapsack allocator in one phrase, for example a sensitivity-based baseline allocator."
```