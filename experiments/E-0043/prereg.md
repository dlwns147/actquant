# Preregistration — E-B: Matched-memory disagreement between independent-head and joint value screens

**In plain words:** Two ways of scoring a value-cache setting can disagree: one adds up each query head's error separately, the other adds the heads' errors first and then measures the total. We find two pairs of equal-memory configurations where the two scorers pick opposite members, then check on fresh lookup questions which member answers better. If the joint scorer's pick does not answer better, the independent-head screen loses nothing and the idea is retired.

- Type: poc
- Target claims: C-0141, C-0136
- Code change: new
- Depends on: E-A (promote) — run only if E-A found at least one per-head screen or could not verify the premise (the engine cancels this run otherwise)
- Size: 2 frozen pairs, 400 fresh items each. With an assumed discordance rate of about 15 percent between the two members, the standard error of the paired difference is about 0.019, so the 95 percent interval half-width is about 0.037. That separates the 0.05 win margin from the 0.03 kill margin only marginally; a HOLD is the likely outcome if the true gap is 0.03 to 0.05, and that is acceptable. The discordance rate is an assumption to be re-measured on the first 50 items, and the item count is raised to 600 per pair if it is above 20 percent.
- Inputs: /login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats (the s0le search archive, 10,520 configs; exists per CHARTER, not re-listed from this session); Qwen3-8B checkpoint and AWQ tables as used by `tests/*.py`; 16 non-verdict calibration documents (not the gov_report documents behind J), built by the run from a public corpus at a fixed seed.
- Start from: tests probe scripts under /login2-data/leesangjun/SJ/actquant/search/tests (the executor picks the one that scores a full config with logits); add hooks that record A_h, the value error and W_O^h per layer.
- One-item command: `python3 -u tests/<probe>.py --config <one archive config> --n 1 --out /tmp/x.json`, to be named by the executor after E-A.
- Expected fields: per item and config: `exact_match`, `gold_minus_rival_logit_margin` before the first divergent token, `split` (calibration | judge); per config: `S_indep`, `S_joint`, `memory_bytes`.
- Rival mechanism: the independent-head screen is sufficient. It predicts the independent-head choice answers as well or better, and that changing alignment at fixed per-head norms adds no margin effect. The joint mechanism predicts the opposite sign on the same items.
- Threshold basis: 0.05 is the smallest gain that would justify an external allocator switching to a joint screen; the kill margin 0.03 sits below that and above half the interval width, so a precise null is distinguishable from noise.
- Question: At equal memory, does the member that a joint-head value screen prefers answer fresh lookup questions better than the member an independent-head screen prefers?

## Machine-readable predictions
```predictions
- claim: C-0141
  role: win
  metric: em_diff_ci_lower_min_over_pairs
  group: joint_choice
  direction: above
  threshold: 0.0
  why: "In both pairs the joint-screen choice beats the independent-head choice with the 95 percent interval above zero."
- claim: C-0141
  role: win
  metric: em_diff_min_over_pairs
  group: joint_choice
  direction: above
  threshold: 0.05
  why: "The smaller of the two paired gains is at least 5 points, the least that would make an allocator switch screens."
- claim: C-0141
  role: kill
  metric: em_diff_ci_upper_max_over_pairs
  group: joint_choice
  direction: below
  threshold: 0.03
  why: "Both pairs exclude a gain of 3 points, a precise null, so the independent-head screen loses nothing."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0141 (joint screen beats independent-head screen) | Joint choice has higher paired exact match, at least 0.05, in both pairs; logit margin favours it; the aligned control raises the margin more than the equal-norm unaligned control | Differences within about 0.03 of zero or negative; no alignment effect |

## Design
- Manipulated variable: which member of a frozen byte-matched pair is run (the one chosen by the joint screen or the one chosen by the independent-head screen). Secondary: alignment of the injected value error at fixed per-head norms.
- Controlled variables: memory (byte-matched to within 0.1 percent), calibration inputs, candidate pool and evaluation count for both screens, the fresh items, decoding settings, GPU type (A100-80GB).
- Strongest simple baseline: the independent-head choice, which costs the same. Rival readout on the same prefixes: the attended-token value-error readout (reconstruction error of the gold token's value row).
- Model / data: Qwen3-8B at 16K. Pool of 400 archive configs within 1 percent of the 5.155 and 5.762 GiB caps. The knapsack is not used. Judge items: 400 synthetic key-to-value lookup prompts per pair, generated by a fixed seed and not drawn from HELMET or LongBench.
- Seeds / independent items: 400 items per pair (see Size). Calibration is run with two independent draws, and a pair counts only if both screens keep the same call on both draws.
- Known-answer / sanity test: plant a pair with value bits 2 versus 8 in the layers that carry the answer; the 8-bit member must beat the 2-bit member by at least 0.20 exact match. Tolerance: 0.05.
- Verification gate: before scoring, check that the layers where the two members differ in value bits are read on the common answer prefix; otherwise the pair is ineligible.
- Secondary arm: on the first 100 items, add a norm-matched error whose per-head projected contributions are aligned versus orthogonalised, and report the margin difference.

## Metrics
- Primary: paired exact-match difference, joint choice minus independent choice, per pair, with a 95 percent bootstrap interval clustered by item.
- Secondary: signed gold-versus-rival logit margin before the first divergent token; the attended-token readout; the alignment-control margin difference.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Win rows met in both pairs | Joint screening preserves better answers; design a prospective equal-cost selection trial | C-0141 promoted | P (solution proposal) |
| Kill row met | Independent-head screen is sufficient in this pool | C-0141 killed | S2 re-scan |
| Neither | Effect between 0.03 and 0.05 or too noisy | C-0141 held; one redesign allowed | D |
| No eligible pair exists | Two screens are decision-equivalent in the pool | C-0141 parked | P for other targets |

## Budget
- Max GPU-hours: 12 (about 3 on L40S for the screens, about 8 on A100 for the answer runs)
- Max wall-clock: 24 h including queue waits

## Pseudocode
```
screens: for each of 2 calibration draws, record A_h, dV, W_O^h on 16 calibration docs;
         S_indep = sum_g sum_h ||W_O^h A_h dV||^2 ; S_joint = sum_g ||sum_h W_O^h A_h dV||^2
pairs:   from the 400-config pool pick 2 pairs, byte-matched, whose screens disagree on both draws
verify:  value layers that differ are read on the answer prefix; else drop the pair
freeze:  write pair ids to disk before any judge item is scored
judge:   for each pair and fresh item, run both members, store exact_match and margin
stats:   paired difference and clustered bootstrap CI per pair; write metrics.json
```
