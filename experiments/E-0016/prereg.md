# Preregistration — Shuffle stability on archived discordant verdict items

**In plain words:** We rerun archived ICL and retrieval items under answer-preserving shuffles for the knapsack, s0le and the 16-bit model at the two target budgets. If the knapsack's wins come from being more stable, it should be more stable than s0le on the same items even when we compare only items both got wrong, or only items both got right. This runs only if E-0012 does not already falsify the stability hypothesis.

- Type: discriminative
- Target claims: C-0053 (C-0042's mechanism link on verdict items; C-0041 is reported on the same items)
- Depends on: E-0012
- Gate: if E-0012's locked rule falsifies C-0042, this experiment is cancelled unrun (B's condition: a failed ranking test makes this mechanism check moot).
- Question: Within the same items and the same original-correctness stratum, is the knapsack more shuffle-stable than s0le at 5.155 and 5.762 GiB?

## Machine-readable predictions
```predictions
- claim: C-0053
  metric: delta_agree_both_wrong_5762
  group: knapsack_minus_s0le_5762
  direction: above
  threshold: 0.0
  why: "At 5.762 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct."
- claim: C-0053
  metric: delta_agree_both_wrong_5155
  group: knapsack_minus_s0le_5155
  direction: above
  threshold: 0.0
  why: "At 5.155 GiB, higher knapsack agreement on items both arms got wrong means its stability is not a by-product of being correct."
- claim: C-0053
  metric: delta_agree_both_correct_5762
  group: knapsack_minus_s0le_5762
  direction: above
  threshold: 0.0
  why: "At 5.762 GiB, higher knapsack agreement on items both arms got right means greater stability at equal original correctness."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0053 (intrinsic stability) | Δagree > 0 (interval above 0) in both the both-wrong and both-correct strata at both targets | Δagree interval at or below 0 in some stratum at either target |
| C-0041 (compression corrects FP16 errors) | Knapsack-only wins are enriched for FP16-wrong items | No enrichment; reported, not decided here |

## Design
- **Manipulated variable:** answer-preserving shuffle of demonstration order (ICL) or document order (RAG). 6 shuffles per item, plus the original order.
- **Items, per task and per target budget,** from the archived HELMET-200 ICL and KILT RAG outputs:
  - all knapsack-only-correct and all s0le-only-correct items (the two discordant groups);
  - all both-wrong items, capped at 60 per task by a seeded uniform draw (seed 0);
  - a seeded uniform draw (seed 1) of both-correct items, equal in number to that task's discordant count.
- **Arms:** knapsack (unchanged comparator), s0le, FP16. The configurations come from the existing archs.csv files.
- **Primary estimand:** paired knapsack-minus-s0le agreement on identical items within the both-wrong stratum and, separately, within the both-correct stratum. The agreement statistic and the invalid-output convention are the same as in the E-0012 analysis.
- **The two discordant groups are reported separately and descriptively.** Within them, original correctness differs by construction, so they cannot show intrinsic stability.
- **Reported on the same items:** FP16 correctness on the original order, so FP16-error correction (C-0041) and instability are both visible. Also generated tokens and the first-divergent-token logit gap.
- **Hardware:** A100-80GB, to match the stored outputs (charter: same GPU type within a comparison).
- **Known-answer test:** each arm's original-order answer must reproduce the archived answer on at least 98% of items before any shuffle is read. Otherwise the outcome is I (inconclusive). A one-item smoke test runs first.

## Metrics
- **Primary:** Δagree in the both-wrong stratum and in the both-correct stratum, at 5.155 and 5.762 GiB. Intervals from a 2000-resample item bootstrap.
- **Secondary:**
  - SC, SW, D and INV decomposition per stratum;
  - per-task tables;
  - FP16-wrong share among each discordant group;
  - tokens and logit gaps.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Both strata Δagree > 0 (interval above 0) at both targets | The archived winner is more stable at equal correctness | C-0053 proposed supported (needs audit) | S8, then S3 if C-0052 is also positive |
| Some stratum at either target has an interval at or below 0 | Stability does not track the wins on verdict items | C-0053 proposed refuted | S8 |
| Intervals cross 0 in a stratum without excluding it, or a stratum has fewer than 15 items | Imprecise | Unchanged | S8 |
| Reproduction below 98% | Pipeline mismatch | Unchanged, outcome I | Fix and resubmit as a new experiment |

## Budget
- Max GPU-hours: 30 (estimate about 14, from B's figure of roughly 200 items × 6 shuffles × 3 arms × 2 budgets; per-pass time unmeasured; projected after the smoke test, stop if above 30).
- Max wall-clock: 48 h including queueing.

## Pseudocode
```
assert E0012 decision != falsified
for b in [5.155, 5.762]:
  items = discordant(b) ∪ sample(both_wrong(b), cap=60, seed=0) ∪ sample(both_correct(b), n=len(discordant), seed=1)
  for arm in [knapsack, s0le, fp16]: outs[arm,b] = run(items, shuffles=6+original, A100)
  assert reproduce_rate(original order) >= 0.98
  for stratum in [both_wrong, both_correct]: Δ = item_bootstrap(agree(knap) - agree(s0le) on stratum)
  describe(discordant groups separately); fp16_correctness_table(); tokens; logit_gap()
```
