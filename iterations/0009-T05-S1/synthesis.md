Changing the search seed has never been tested directly for C-0033, the hypothesis that a fixed search budget produces different compression allocations with nearly equal prose scores and different benchmark scores. Earlier measurements establish that some archived allocations with nearly equal prose scores perform differently, but all those allocations came from one search trajectory. [OBS:knowledge/claims.jsonl] [OBS:context/LEDGER.md] The highest-priority experiment is a replay with three new seeds, conditional on showing that exact reuse of archived scores makes it affordable. One completed new seed would answer a narrower question, and resampling documents would answer a different one. [INFER]

## Convergent

- Both candidates would hold the model, calibration draw, scoring documents, search procedure, and search budget fixed when varying the seed. The historical Qwen3-8B search used 50 candidates per round for 200 rounds. Its picks at 5.155 and 5.762 GiB appeared in rounds 149–174, so an early match or mismatch gives little basis for predicting the final picks. [OBS:CHARTER.md] [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]
- Both distinguish three measurements at each memory target: the identity and distance of the selected allocation, its prose score \(J\), and its eight-family benchmark macro score. \(J\) is token-averaged Jensen–Shannon divergence from the 16-bit floating-point reference on 16 government reports. Distinct allocations with a reproducible gap in \(J\) would indicate that seeds reach different objective values at the fixed budget. Distinct allocations tied on \(J\) could still be equivalent on the benchmark panel. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]
- The existing HELMET-200 and LongBench-16K items can measure a difference on the archived panel. Fresh-item coverage is insufficient for a prospective eight-family verdict. Each memory target therefore receives its own diagnostic result, and neither target supplies a new deployment pick. [OBS:process/directives.md] [OBS:candidates/A.md] [OBS:candidates/B.md]

The scope is **stage 2 only**. Stage 1 supplies the component sets over which stage 2 searches. At both targets, the historical stage-1 sets excluded all three components of the knapsack baseline allocation: attention weights, feed-forward weights, and the joint key/value-cache and pruning configuration. Even a positive seed result would establish variation only inside that restricted space. C-0011, the parent question of whether an independently generated pool contains a configuration that beats both baselines, would remain open. [OBS:context/PROJECT_recent.md] [OBS:knowledge/claims.jsonl] [INFER]

## Divergent

**A — Geometry of the visited archive.** If `iter_200.stats` retains aligned per-document scores, jointly resample the 16 documents 2,000 times for the 10 archived budgets. Report each feasible allocation’s probability of minimizing \(J\), the effective number of winners \(\exp(-\sum p\log p)\), and allocation dispersion among configurations with at least 1% winning probability. Report the first discovery round of each such configuration within the historical run. For this descriptive analysis, split exact ties equally: five identically scoring configurations should give five effective winners, while one configuration that wins every draw should give one. A concentrated distribution and a dispersed distribution distinguish stable and document-sensitive **archived rankings**. This is a calibration-sensitivity result to share with the thread studying calibration draws. [OBS:candidates/A.md] [OBS:reviews/R2.md] [INFER]

**A — Historical scale for interpreting benchmark gaps.** G-0112, the archived comparison of absolute macro-score differences, reported 1.10 points for prose-tied configuration pairs versus 1.08 for random configuration pairs. G-0123, a comparison at 4.548 GiB, found one configuration only 0.001 log-\(J\) units from the minimum that lost 2.54 macro points. Both are observations about different allocations. Neither measures execution noise, and neither supplies a required threshold for the seed experiment. The historical item-half reliability estimate of 0.84 also leaves uncertainty about differences on another item panel. [OBS:context/LEDGER.md] [INFER]

**B — Preserve the adaptive search and lock its outputs.** Reuse \(J\) only for an exact match of effective allocation and scoring conditions. Charge a hit as one original search evaluation. Score every miss on all 16 documents before advancing the trajectory. Lock all picks before opening benchmark outputs, and compare new picks with one another as well as with the archive. Three seeds could all move far from the archived winner yet select exactly the same new allocation. [OBS:candidates/B.md] [INFER]

## Conflicts

| Disagreement | Cheapest resolving action and cost |
|---|---|
| A ranks the archive bootstrap first. B ranks changing the seed first. | The distinction is identifiable without GPU work: resampling a fixed archive cannot reveal an allocation the historical seed never visited. Inspecting the archive for per-document scores costs 0 GPU-hours and determines whether the separate calibration diagnostic is feasible. Only a completed new trajectory can establish whether that seed reaches a different pick. [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER] |
| A proposes one new seed for affordability. B retains the registered three-new-seed range. | Replay the archived trace, inspect exact matches for available new proposals, and price misses plus benchmarking from timing records. This costs 0 GPU-hours where replay is fully cached and the search implementation runs deterministically on CPU. Later cache hits depend on unseen scores, so report a cost interval and its assumptions. Historical uncached searches took 31–48 GPU-hours each. [OBS:context/LEDGER.md] [OBS:reviews/R1.md] [OBS:reviews/R2.md] |
| A uses a historical document-noise band and repeat benchmark scoring. B uses fixed-input prose repeats and paired resampling of benchmark items. | Measure fixed-input prose repeatability separately. The historical 0.02 log-\(J\) band describes document variation. For benchmark uncertainty, resample stored outputs by shared query cluster at 0 GPU-hours. An identical-input benchmark repeat can check execution variability if outputs or determinism are in doubt. A assumes roughly 4.4 A100-hours per repeat, extrapolated from a job that reused LongBench outputs. One repeat yields one discrepancy. [OBS:context/LEDGER.md] [OBS:context/PROJECT_recent.md] [OBS:reviews/R2.md] [INFER] |

## Dropped

- **Cancelling seed replay after a stable archive bootstrap, or retiring the claim after one matching seed.** Both decision rules have a fatal mismatch with the registered prediction. The bootstrap conditions on visited candidates, and a single comparison cannot measure a range among three new seeds. [OBS:knowledge/claims.jsonl] [OBS:reviews/R1.md] [OBS:reviews/R2.md]
- **Unconditional GPU launch.** Three uncached searches imply 93–144 GPU-hours before benchmarks. The original one-seed plan with four benchmark evaluations implies 48.6–65.6 GPU-hours before replay checks, using a benchmark rate that omits some new-output generation. Neither estimate guarantees completion under 64 GPU-hours. [OBS:context/LEDGER.md] [OBS:context/PROJECT_recent.md] [INFER]
- **Archived-only shuffling, truncated search, and another benchmark survey of archived near-ties.** The first two change the discovery process. The survey repeats a comparison already present in the ledger without varying the seed. [OBS:CHARTER.md] [OBS:context/LEDGER.md] [INFER]
- **Treating 1.08 points as a noise cutoff or identical-input repeats as item-panel uncertainty.** The former includes genuine allocation differences. The latter can be zero even when the estimated gap is sensitive to which queries are scored. [OBS:reviews/R1.md] [OBS:reviews/R2.md] [INFER]

## Ranked shortlist

1. **Three new full-budget stage-2 seeds, with an exact-cache feasibility check first.** This is the only proposal that measures the registered three-seed range and separates convergence, unequal objective values, and benchmark differences between near-ties. Its GPU phase is conditional. [OBS:knowledge/claims.jsonl] [INFER]
2. **One full-budget seed versus the archived seed, if separately costed and registered.** A distinct result demonstrates seed dependence for that pair. A matching result records one agreement. Historical cost implies 31–48 GPU-hours for search and roughly 8.8 additional A100-hours for two picks under the optimistic reuse assumption, plus checks and any missing benchmark generation. [OBS:context/LEDGER.md] [OBS:context/PROJECT_recent.md] [INFER]
3. **Document bootstrap of the fixed archive.** Estimated at under one CPU-hour and 0 GPU-hours if aligned document scores exist, this measures sensitivity of the ranking to document weights. Its lower rank reflects the seed question assigned to this thread. [OBS:candidates/A.md] [INFER]

## Knowledge updates

C-0033 remains hypothesized. This iteration produced an experiment design and no new seed observation, audited result, citation, or graveyard entry. [OBS:knowledge/claims.jsonl] [OBS:candidates/A.md] [OBS:candidates/B.md]

~~~prereg
# Preregistration — Full-budget seed replay in the fixed Qwen3 stage-2 space

**In plain words.** Run the same compression search with three new random seeds and check whether it chooses different allocations that look equally good on prose but score differently on benchmark questions. First establish whether archived scores can save enough work to finish within budget. [INFER]

- Type: discriminative.
- Target claim: C-0033 (search seeds select distinct near-ties).
- Question: At each of 5.155 and 5.762 GiB, do three new full-budget searches select materially different allocations with repeatable prose scores and an eight-family benchmark range of at least 1 point? [OBS:knowledge/claims.jsonl]

## Hypotheses under test & predictions

| Explanation | Predicted outcome | Contrary observation |
|---|---|---|
| Seed choice selects consequential near-ties. | Each new pick is within fixed-input prose repeatability and more than 0.3 standardized allocation units from the archived pick. New picks differ and span at least 1 macro point. | Convergence to one allocation or a range below 0.4 points defeats the registered signature at that target. [OBS:knowledge/claims.jsonl] |
| Search converges. | All three new seeds select the same effective allocation, possibly different from the historical pick. | Distinct canonical picks show that convergence failed for these seeds. [INFER] |
| Full-budget searches reach different objective levels. | Distinct picks have a reproducible log-J gap outside the repeatability band. | Gaps inside the band leave unequal objective levels unresolved at the measured precision. [INFER] |
| Distinct near-ties perform similarly. | Distinct picks tie on prose score and span less than 0.4 points on the panel. | A range of at least 1 point, robust to paired query resampling, counts against equivalent panel performance. [INFER] |

## Design

- Manipulate only the stage-2 search seed. Use the first three nonnegative integer seeds other than the archived seed, in ascending order. Replay the archived seed as the baseline. [INFER]
- Hold fixed Qwen3-8B, 16K context, stage-1 component sets, calibration draw, memory accounting, 16 government reports and their token weights, search implementation, candidate order rules, tie rule, and 50 candidates × 200 rounds. One completed trajectory supplies picks at both targets. [OBS:CHARTER.md] [INFER]
- Before GPU launch, replay the first two archived rounds and then the recorded sequence wherever available. Require matching candidate identities and both final picks and scores at stored precision. Repeat the initial replay to detect nondeterministic proposal generation. If replay needs GPU work, charge it to the cap. [OBS:candidates/A.md] [OBS:candidates/B.md] [INFER]
- Verify canonical identity using two serializations of one allocation. Their distance must be zero. Identical benchmark outputs under two seed IDs must yield zero range. Plant a one-point increase across all family scores of one fictitious pick and require a one-point range. [INFER]
- Use complete allocation identity and scoring provenance as the cache key. Every hit consumes one logical evaluation. Evaluate every miss before making the next adaptive proposal. Freeze the picks, identities, actual GiB, and scores for both targets before inspecting benchmark outcomes. [OBS:candidates/B.md] [INFER]

## Metrics

- For each target, freeze the reference set of unique archived allocations eligible under the original target rule. Encode layerwise effective weight, key and value bit widths, group sizes and pruning keep fractions in original numeric units and canonical order. Drop coordinates constant in the reference and flag any new value on a dropped coordinate. For the remaining coordinates, divide each paired difference by its archived population standard deviation and report the root mean square. Report coordinate changes and canonical equality alongside distances to the archived pick and among all new picks. This specifies the operational interpretation of the ledger’s allocation standard deviation. [INFER]
- Before comparing new picks, score each archived target winner twice independently under the fixed original conditions. Freeze the log-J repeatability band as the larger absolute within-pair discrepancy across the two targets, with a floor of one stored rounding unit on the comparison scale. Report both discrepancies and precision. This is an operational tolerance based on two pairs. Confirm an apparent out-of-band gap by repeating the affected pick before interpreting it. The historical document-resampling band is reported separately. [INFER]
- For each distinct locked pick, use the original HELMET-200 and LongBench-16K panel, scoring weights and matched GPU type. Check prompt, scoring and output alignment before reusing outputs. Retain per-task scores, tokens and logits. Compute the eight-family macro range among the three **new** picks and paired differences from the archived baseline if aligned outputs exist. [OBS:candidates/B.md] [INFER]
- Report a 95% percentile interval from 2,000 paired query-cluster bootstrap draws for the range and paired gaps. Draw a shared query once per replicate and carry it across picks and tasks with original weights. This quantifies item-panel uncertainty conditional on the registered seeds. Flag threshold crossings and the upward selection effect of taking a maximum minus a minimum. [INFER]

## Decision rule (outcome → next action)

| Outcome at one memory target | Interpretation and action after audit |
|---|---|
| All three new picks coincide. | Record convergence among these seeds. Reuse identical outputs. The registered distinct-allocation signature fails here. Proceed to S8 interpretation. [INFER] |
| Each pick passes the prose and distance thresholds, new allocations differ, and their range is at least 1 point. | Record that the conjunction holds on this panel. Qualify support if the interval crosses the threshold or execution discrepancies could explain the gap. Proceed to S8. [INFER] |
| Distinct near-ties span less than 0.4 points. | Record failure of the registered spread on this panel. If the interval includes 1 point, leave generalization unresolved. Proceed to S8. [INFER] |
| A confirmed prose gap exceeds repeatability. | Record which seed missed the near-tie condition. Route the question of objective convergence at fixed budget to S3 hypothesis development after audit. [INFER] |
| Intermediate range, insufficient distance, ambiguous repeatability, failed checks or incomplete runs. | Report each measured clause and leave the untested or ambiguous clauses open. Keep C-0033 hypothesized for mixed or incomplete evidence. Return to S1 if an additional diagnostic is needed. [INFER] |

Report the two budgets separately. A result at one target cannot settle the other or establish reachability of the knapsack allocation. [INFER]

## Budget

- Max GPU-hours: 64 total across searches, repeats, replay and benchmarks. Three uncached historical-rate searches imply 93–144 GPU-hours. Saving 31–56% of search work would be necessary for search alone. [OBS:context/LEDGER.md] [INFER]
- Price observed exact hits and misses from trace timings. Explicitly reserve time for uncached LongBench and HELMET outputs for up to six distinct new picks, fixed-input checks, and confirmation of prose gaps. Report sensitivity to future adaptive misses. If the available records cannot justify a completion estimate within 64 GPU-hours, finish with the feasibility result and keep the seed question open. During execution, stop before the remaining allowance is insufficient for the next operation and reserved measurements. [INFER]
- Max wall-clock: 72 active elapsed hours, excluding scheduler queue time, as a design limit. CPU-only replay requires compatible deterministic search code and complete cached scores. S7 covers execution and audit. [INFER]

## Pseudocode

```
verify_archived_replay_and_known_answers()
price_adaptive_misses_checks_and_full_benchmarks()
if completion_estimate_within_cap:
    freeze_distance_reference_and_measure_prose_repeatability()
    for seed in registered_seeds:
        replay_full_search(seed, exact_cache, charge_every_query, enforce_cap)
    if all_three_trajectories_complete:
        lock_picks_for_both_targets()
        confirm_apparent_out_of_band_prose_gaps()
        score_distinct_picks_on_aligned_panel()
        report_each_target_with_paired_cluster_intervals()
report_costs_checks_and_any_unfinished_clauses()
```
~~~

~~~brief
**What changed.** We identified the missing observation for C-0033 (search seeds select distinct near-ties): whether changing only the seed changes the final compression allocation.

**Question.** At memory targets of 5.155 and 5.762 GiB, do three new Qwen3-8B searches choose different allocations with nearly equal prose-fidelity scores and different benchmark performance?

**Result.** The proposed experiment repeats the original 200-round search with fixed documents and reuses archived scores for exact matches. It locks all picks before comparing performance on the existing eight-family benchmark panel.

**Why we think so.** Historical logs from one search report an average gap of 1.10 macro points for prose-tied configuration pairs versus 1.08 for random pairs. Those figures show that archived allocations can differ. The prediction about new search seeds rests on reasoning only. We do not know yet whether the prediction holds.

**What would prove it wrong.** At either target, three seeds choosing the same allocation, or a benchmark range below 0.4 macro points, would defeat the prediction there. Reproducibly different prose scores would also defeat the near-tie explanation.

**Disagreements.** One model prioritized resampling archived documents and running one new seed. The other prioritized the registered three-seed comparison. Resampling measures document sensitivity, and one new seed gives only a pairwise comparison.

**Next.** Check archived replay, exact score reuse and benchmark costs first. A fully cached CPU check uses zero GPU-hours. Three uncached searches would require roughly 93–144 GPU-hours before benchmarking, above the 64 GPU-hour limit.
~~~