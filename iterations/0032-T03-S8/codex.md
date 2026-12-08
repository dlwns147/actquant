E-0004 (the audited reanalysis that resampled repeated evaluation questions together) refutes C-0031 (the prediction that query clustering would erase the archived knapsack advantage at 5.155 GiB). The 95% interval widened by 4.7% against the matched row control at 5.155 GiB, but its lower endpoint remained positive at **+0.054 macro-score points**. The second registered target, 5.762 GiB, also had a positive lower endpoint, **+0.392 points**. Simulation uncertainty leaves both signs resolved for these archived comparisons. [OBS:E-0004]

### Registered decision

The outcome is the knapsack allocation’s score minus the archived prose-search selection’s score (`s0le`), averaged equally over eight benchmark families. A positive value favors knapsack. The preregistration predicted that drawing all occurrences of each question together would preserve the point estimate and widen the 5.155 GiB interval enough to include zero. That outcome would support C-0031. Positive joint-query lower endpoints at **both** targets would refute it. A crossing only at 5.762 GiB, another unmatched pattern, or a failed validation would leave it hypothesized. A crossing only under document clustering was a separate sensitivity. [OBS:E-0004]

### Raw results

Each interval below is in macro-score points relative to `s0le`. The query intervals pool 10,000 bootstrap draws from each of three seeds. The matched row control preserves task counts while allowing individual rows to be drawn separately. I recomputed the width and variance ratios from the stored endpoints and variances. [OBS:E-0004]

| Budget (GiB) | Observed difference | Matched row-control 95% interval | Joint-query 95% interval | Query/control width ratio | Query/control variance ratio |
|---:|---:|---:|---:|---:|---:|
| 4.548 | −1.310 | [−2.601, −0.013] | [−2.634, +0.032] | 1.030 | 1.054 |
| **5.155** | **+0.867** | **[+0.089, +1.623]** | **[+0.054, +1.660]** | **1.047** | **1.097** |
| 5.357 | −0.744 | [−1.413, −0.077] | [−1.484, −0.019] | 1.096 | 1.191 |
| **5.762** | **+1.056** | **[+0.396, +1.715]** | **[+0.392, +1.723]** | **1.009** | **1.017** |

The primary metric was the **lower endpoint**. The last column below gives its mean and sample standard deviation across the three resampling seeds. These seeds quantify numerical repeatability on one archive. They do not measure variation across independent searches or evaluation datasets. [OBS:E-0004]

| Budget (GiB) | Seed 17 | Seed 31 | Seed 53 | Mean ± standard deviation (points) |
|---:|---:|---:|---:|---:|
| 4.548 | −2.6290 | −2.6203 | −2.6527 | −2.6340 ± 0.0168 |
| 5.155 | +0.0662 | +0.0468 | +0.0541 | +0.0557 ± 0.0098 |
| 5.357 | −1.4784 | −1.4864 | −1.4872 | −1.4840 ± 0.0048 |
| 5.762 | +0.3927 | +0.3966 | +0.3892 | +0.3929 ± 0.0037 |

The original archive replay at 5.155 GiB recovered **+0.8673 [＋0.1129, +1.5973]**. The observed estimate was preserved under query clustering. The simulation bounds for the pooled query lower endpoints were [+0.0447, +0.0655] at 5.155 GiB and [+0.3817, +0.4025] at 5.762 GiB. Keeping benchmark frames separate gave lower endpoints of +0.058 and +0.384 points. Document clustering gave +0.066 and +0.387 points, so its separate crossing prediction also failed. The executor’s final numerical account agrees with the stored results. [OBS:E-0004]

### Validation and alternative explanations

- **Pairing and implementation.** Archive replay and the fixed-task-count row control passed. No matched pairs were excluded in the four primary budget analyses. The known-answer checks recovered row equivalence for singleton queries, invariance to duplicating rows within a query, and a width ratio of 0.706 for the duplication fixture. For the shared-query fixture, simulated covariance was 0.05552 against the exact value of 1/18, while independent draws gave 0.000038. Together these checks make a resampling implementation error a weak explanation for the two positive endpoints. [OBS:E-0004] [INFER]
- **Question identity.** Eight HELMET tasks depended on a reconstructed prompt-hash-to-question map because their stored rows lacked independent source identifiers. A missed link could split a true question cluster. Neither additional bootstrap draws nor rerunning the same seeds tests that possibility. Comparing the frozen map with original question identifiers is the cheapest direct check if those identifiers become available. [OBS:E-0004] [INFER]
- **Direction of repeated errors.** At 5.155 GiB, only 15 of 41 query clusters with at least two unequal-score pairs consistently favored the same configuration. Across 143 cross-task clusters, shared identity alone therefore gives insufficient grounds to assume that all repeated evaluations reinforce one arm. MS MARCO reranking and Qasper accounted for approximately 33% and 24% of total query-resampled macro variance, respectively. Those shares describe uncertainty in the macro score and do not identify which tasks caused the increase over the row control. [OBS:E-0004] [INFER]
- **Execution differences.** Deduplicated prompt rows served as the within-task prompt design. The four-budget analysis shared draws across budgets, with the archive’s original draws replayed separately. The executor added a separate-frame sensitivity and a same-seed rerun. Stored logits did not cover the discordant configuration pairs, so gold-answer log probabilities could not be audited. The preregistration allowed verified scored pairs to stand in that case. [OBS:E-0004]
- **Diagnostic limits.** The per-family diagnostic table and per-task width ratios were omitted, and winner agreement was reported only in aggregate. The auxiliary ten-budget task intervals used 2,000 draws with seed 17, despite a code comment saying 10,000. The final execution report discloses these differences and corrects the earlier report’s omissions about deviations and the externally placed analysis script. The audit passed with nonblocking qualifications. [OBS:E-0004]

### Sensitivity to the choice of benchmark families

At 5.155 GiB, the full eight-family interval cleared zero by only 0.054 points. The registered leave-one-family-out analysis changed the benchmark average by giving the seven retained families equal weight. All eight point estimates favored knapsack, but three intervals included zero. This qualifies the historical advantage independently of the query-clustering verdict. [OBS:E-0004] [INFER]

| Family omitted | Knapsack minus `s0le` (points) | Joint-query 95% interval (points) |
|---|---:|---:|
| Recall | +1.134 | [+0.250, +1.994] |
| Retrieval-augmented generation | +0.688 | [−0.184, +1.534] |
| Reranking | +1.274 | [+0.525, +2.018] |
| In-context learning | +0.495 | [−0.396, +1.360] |
| Single-document question answering | +0.515 | [−0.296, +1.307] |
| Few-shot learning | +0.925 | [+0.011, +1.813] |
| Summarization | +0.981 | [+0.059, +1.885] |
| Code | +0.926 | [+0.029, +1.803] |

### Proposed ledger and next stage

| Claim | Proposed status | Standalone finding | Evidence |
|---|---|---|---|
| C-0031 (repeated questions erase the lower-budget advantage) | `hypothesized` → `refuted` | The audited joint-query 95% lower endpoints for knapsack minus `s0le` were positive at both registered targets, satisfying the explicit falsifier even though clustering widened the interval at 5.155 GiB. | `{"type":"experiment","ref":"E-0004"}` |
| C-0064 (family omission changes lower-budget interval coverage) | `observation`, `observed` | At 5.155 GiB, the joint-query 95% interval for knapsack minus `s0le` included zero after separately omitting retrieval-augmented generation, in-context learning, or single-document question answering. It remained positive after each of the five other single-family omissions. | `{"type":"experiment","ref":"E-0004"}` |
| C-0065 (row and query controls differ at 4.548 GiB) | `observation`, `observed` | At the descriptive 4.548 GiB budget, the matched row-control 95% interval excluded zero while the joint-query interval included it. The original archived row replay also included zero, so the crossing is specific to the matched-control comparison. | `{"type":"experiment","ref":"E-0004"}` |

**Proceed to S8 synthesis and close the registered test.** The main thread should carry forward both the positive eight-family result and its family-composition sensitivity. This thread has no pending experiment to cancel. The archive does not determine prospective search power or performance on new evaluation questions. [OBS:STATE.yaml] [OBS:E-0004] [INFER]

```brief
E-0004 (the audited repeated-question reanalysis) refutes C-0031 (the prediction that repeated questions explain away the archived knapsack advantage at 5.155 GiB). Drawing repeated occurrences of a question together widened the 95% interval by 4.7% against the matched row control. Its lower endpoint still favored knapsack over the prose-search selection by 0.054 macro-score points at 5.155 GiB and by 0.392 points at 5.762 GiB. All three resampling seeds gave positive lower endpoints at both targets.

The smaller advantage depends on which benchmark families are averaged. At 5.155 GiB, omitting retrieval-augmented generation, in-context learning, or single-document question answering individually made the interval include zero. We do not yet know whether every repeated question was linked correctly in eight tasks whose source identifiers were unavailable. The cheapest direct check is to compare the reconstructed links with original question identifiers if they become available. The registered test can close with that qualification.
```