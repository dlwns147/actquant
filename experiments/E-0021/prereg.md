# Preregistration — Replay the grid and lock hard-cap comparators

**In plain words.** Reproduce the archived Qwen3-8B grid selections, then choose the lowest stored calibration score among the original grid rows that fit each hard cap. Publish eligible architectures and identify caps the original grid cannot serve.

- Type: diagnostic
- Target claims: C-0073 (archived grid comparator exceeds the memory cap)
- Code change: small
- Depends on: none
- Inputs: Verified in this session. Relative paths start at `/login2-data/leesangjun/SJ/actquant/search`.
  - `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats` contains the 520 ordered architectures and stored calibration scores.
  - `save/awq_table/2611030000_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_p2sel_moo4_keep/archs.csv` supplies the first ten historical budget strings.
  - `save/awq_table/2611230600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_grid/archs.csv` supplies the archived identities, scores and band counts.
  - `tests/analysis/rashomon_select.py` supplies the historical filter and tie rule.
  - `config/qwen3.json`, `utils/__init__.py` and `utils/func.py` supply the model dimensions and memory calculation.
  - `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py` supplies the independent recount definitions and constants.
- Start from: Extract the grid branch into a new `tests/rloop/grid_cap_replay.py` runner and reuse the recount definitions without executing either historical script’s top-level workflow.
- One-item command: `python3 -B tests/rloop/grid_cap_replay.py --budget 5.155 --out /tmp/grid_cap_smoke_5155` after implementing the wrapper. One item is one real budget enumerated over all 520 rows.
- Expected fields: `budget_string`, `cap_bytes`, `rule`, `eligible_count`, `source_row`, `arch_sha256`, `stored_J`, `repo_bytes`, `recount_bytes_by_convention`, `slack_bytes`, `arch_matches_archive`, `score_matches_archive`, `band_count_matches_archive`.
- Question: Which archived identities does the saved historical rule reproduce, and which original grid architectures are eligible at the charter caps?

## Machine-readable predictions

```predictions
- claim: C-0073
  metric: archived_identity_matches
  group: historical_box
  direction: above
  threshold: 9.5
  why: "Ten architecture matches are expected if the saved picker and inputs reproduce the historical selection."
- claim: C-0073
  role: win
  metric: feasible_target_count
  group: hard_cap_grid
  vs: archived_grid
  direction: above
  threshold: 1.5
  why: "A gain of two feasible targets means the replay supplies replacements at both primary caps where the archived selections overspend."
```

This is a baseline diagnostic. Partial coverage and provenance uncertainty are handled by the decision table.

## Hypotheses under test & predictions

| Explanation | Predicted observation |
|---|---|
| The saved picker accounts for the historical choices. | All ten canonical identities reproduce on the exact historical labels. Scores and band counts are reported separately. |
| Memory conventions change the eligibility decision. | Holding a target architecture fixed, at least one independent recount moves it across its cap. |
| The inputs or picker revision differ from those used for selection. | A mismatch remains after checking archive row identity, exact budget string and tie order. Record the source hash and available revision provenance before interpreting the mismatch. |

## Design

- Manipulated variable: Compare the source filter `float(b) <= repo_bytes / 2**30 <= 1.005 * float(b)` with `repo_bytes <= floor(Decimal(b) * 2**30)`. Preserve the formula’s unrounded output and flag fractional byte values.
- Controlled variables: Freeze candidate rows, their original order, stored calibration scores and first-minimum tie behavior. Use Qwen3-8B at 16,384 tokens, group sizes of 128, residual length 128 and eight sink tokens. The verdict data are outside the replay.
- Strongest simple baseline: The actual archived grid architecture at each exact matching label. Compare feasibility at the two primary caps, 5.155 and 5.762 GiB.
- Model / data: Enumerate all 520 rows for the ten historical labels and the ten charter caps. Preserve historical labels 5.559 and 6.165 GiB and the distinct charter caps 5.560 and 6.166 GiB.
- Seeds / independent items: One deterministic enumeration, zero random seeds and ten historical budget decisions sharing one archive. There is no sampling interval. One architecture mismatch changes the historical match count, and a difference of one byte can change eligibility.
- Known-answer / sanity test: At a cap of 10,000 bytes, use rows costing 9,999, 10,000, 10,001 and 10,051 bytes with respective scores 2, 3, 1 and 0. Expect the historical rule to pick 10,001 bytes and the hard-cap rule to pick 9,999 bytes. Also test a score tie, an exact-cap winner and an empty feasible set.

## Metrics

- Primary: Ten-budget historical architecture match count and number of feasible primary targets under the archived and hard-cap rules.
- Secondary: At every budget report selected and archived identities, stored score, row count, unique architecture count, repository bytes, signed slack (`cap_bytes - repo_bytes`) and independent recounts. Report each label, score or band-count discrepancy separately. Archive provenance and candidate eligibility are separate fields.

## Decision rule

| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| All ten historical identities match. | The verified inputs reproduce the archived selections. | Record the reproduction after audit. | A |
| A historical identity differs. | Attribution depends on resolving the archive or picker revision. | Keep the problem open and report the mismatch with source and input provenance. | A, or D if provenance prevents a valid replay |
| A cap has an eligible row. | That cap has a locked grid comparator under repository accounting. | Record coverage after audit and flag any recount-dependent crossing. | A, then design verdict scoring for the locked comparator |
| A cap has no eligible row. | The frozen grid cannot serve that cap. | Keep that comparison open and report the minimum grid cost and byte shortfall. | A, with the grid comparison unavailable at that cap |
| Fixtures or input integrity fail. | The selection cannot be audited. | Keep the problem open and withhold the machine verdict. | D |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 30 minutes on one CPU worker after scheduling, including smoke test and manifest verification.

## Pseudocode

```text
validate fixtures, input schemas, exact budget labels and finite scores
hash source files and input archives
compute repository memory for all ordered grid rows
for each historical budget:
    replay the saved filter and choose the first minimum score
    compare canonical identity, score and band count with the archived row
    record mismatches and recount the archived architecture
for each charter cap and distinct historical cap:
    choose the first minimum score among rows that fit
    record minimum grid cost and byte shortfall if no row fits
    otherwise record the full canonical architecture, hash, source row,
    score, memory recounts and signed byte slack
write results/grid_cap_manifest.json with source provenance
verify the manifest against the source rows and emit results/metrics.json
```
