# Preregistration — Shuffle agreement versus verdict across a uniform configuration pool

**In plain words:** The knapsack-versus-s0le comparison is one pair. This tests whether shuffle agreement ranks many uniformly sampled configurations the way the fresh benchmark does, and whether it does so better than the project's existing score J. Only a positive result here would make shuffle agreement a candidate search metric.

- Type: discriminative
- Target claims: C-0052 (generalization; disposition separate from C-0042's four-budget pair test)
- Depends on: E-0012, E-0013
  - E-0012 supplies the probe protocol, the knapsack and s0le agreement values, and the decision gate.
  - E-0013 (T07's uniform sample of memory-feasible configurations) supplies the configurations and their fresh six-task verdict scores.
- Gate: cancelled unrun if E-0012's locked rule falsifies C-0042 (B's condition).
- Question: Does agreement rank-correlate positively with fresh verdict score across the pool at 5.155 and 5.762 GiB, and more strongly than negative J?

## Machine-readable predictions
```predictions
- claim: C-0052
  metric: mean_spearman_agree_verdict
  group: pool_mean_over_5155_5762
  direction: above
  threshold: 0.0
  why: "A positive mean rank correlation between agreement and fresh six-task score means agreement ranks configurations the way the benchmark does."
- claim: C-0052
  metric: mean_spearman_agree_minus_negJ
  group: pool_mean_over_5155_5762
  direction: above
  threshold: 0.0
  why: "A positive excess over the negative-J correlation means agreement ranks the pool better than the existing FP16-divergence score."
```

## Hypotheses under test & predictions
| Hypothesis | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0052 (agreement generalizes) | Mean ρ_agree lower bound > 0, both within-budget ρ_agree > 0, mean(ρ_agree − ρ_−J) lower bound > 0 | Upper bound of either at or below 0 |
| H-fid (agreement is only fidelity) | ρ_agree ≈ ρ_−J | — |
| H-ceil (insensitive) | Saturated agreement, so ρ is undefined or about 0 | — |

## Design
- **Configurations:** E-0013's uniform pool at 5.155 and 5.762 GiB. If more than 15 per budget, draw 15 uniformly with seed 0, so that the run fits the 64 GPU-h cap.
- **Probe:** E-0012's generators, parser and shuffle scheme, read from its locked prereg, with fresh item seeds and half its items per generator. The knapsack and s0le are not part of the pool and are not ranked.
- **Verdict score:** each configuration's equal-weighted six-task mean on E-0013's frozen fresh panel. Verdict data only judge the metric; nothing is fitted to them.
- **J:** read from E-0013 or the archive if recorded. Otherwise compute it with the existing J script. J is a comparator only and is not proposed as a metric.
- **Statistics:**
  - Within each budget b: ρ_A,b = Spearman(agreement, verdict) and ρ_J,b = Spearman(−J, verdict). Negative J is used because lower J is better.
  - Combined: mean over the two budgets with equal weight.
  - Bootstrap 2000 resamples jointly over configurations (within budget) and synthetic items; 95% percentile intervals.
- **Saturation rule:** if any budget has fewer than 3 distinct agreement values, or every configuration is above 0.98, the correlation is undefined and the outcome is S (saturated).
- **Known-answer tests:**
  - A planted score equal to the verdict must give ρ = 1.
  - A planted score equal to negative verdict must give ρ = −1 and fail the test.
  - A one-configuration smoke test with timing comes first. If projected cost exceeds 60 GPU-h, items per generator are reduced (shuffles are not), and the reduction is locked before any verdict is read.
- **Seeds:** item seeds disjoint from E-0012's; bootstrap seed 0.
- **Power caveat:** with 15 configurations per budget, only correlations around 0.5 or larger are resolvable. A null result bounds the effect and is not a proof of none.

## Metrics
- **Primary:** mean ρ_agree, and mean (ρ_agree − ρ_−J).
- **Secondary:**
  - within-budget correlations;
  - per-task correlations;
  - the SC, SW, D and INV decomposition per configuration;
  - correlation of agreement with negative J.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Mean ρ_agree lower bound > 0, both within-budget ρ_agree > 0, excess over ρ_−J lower bound > 0 | Agreement ranks the pool, beyond J | C-0052 proposed supported (needs audit) | S3: derive the metric, then a prospective locked-pick trial |
| Mean ρ_agree upper bound ≤ 0, or excess upper bound ≤ 0 | It does not rank, or adds nothing over J | C-0052 proposed refuted | S8; graveyard candidate |
| S (saturated) | The probe cannot separate configurations | C-0052 proposed refuted as uninformative | S8 |
| Otherwise | Imprecise | Unchanged | S8 |

## Budget
- Max GPU-hours: 64 (estimate: about 1.9 GPU-h per configuration at 960 passes × 7 s, unmeasured, × 30 configurations ≈ 56, plus J if needed).
- Max wall-clock: 72 h including queueing.

## Pseudocode
```
assert E0012 decision != falsified and E0013 verdict exists
pool = {b: sample(E0013.configs[b], 15, seed=0) for b in [5.155, 5.762]}
smoke_time(pool[5.155][0]); lock_item_count_if_needed()
for b, c in pool: agree[c] = probe(c, E0012.protocol, fresh_seeds, half_items); J[c] = lookup_or_compute(c)
if saturated(agree): outcome S
ρA_b = spearman(agree, verdict); ρJ_b = spearman(-J, verdict)
boot over configs×items → CI(mean ρA), CI(mean ρA - mean ρJ); apply table
```
