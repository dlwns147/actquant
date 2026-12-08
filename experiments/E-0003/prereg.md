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
