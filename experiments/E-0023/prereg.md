# Preregistration — Paired scoring of hard-cap grid and knapsack

**In plain words.** Score the corrected grid and intact knapsack on the same questions at each primary memory cap. A clear lead sets the planning margin for the prospective trial at that budget. A close result leaves both planning scenarios active and supplies paired variability for sizing that trial.

- Type: diagnostic
- Target claims: C-0073 (historical grid comparators exceeded the repository cap and their replacements’ benchmark performance is unknown).
- Code change: small
- Depends on: none
- Size: One deterministic decoding run per configuration. Use 100 distinct question clusters per task across six tasks, paired across both arms and both budgets. For paired scores in [−1,1] and independent clusters, the worst-case macro standard error is approximately 4.1 percentage points. Under a normal approximation, a 97.5% marginal interval can exclude zero for an observed 3-point gap only if its standard error is below about 1.34 points. This corresponds to a root-mean-square within-task paired standard deviation below about 0.33 on the unit score scale at this sample size. Actual paired variability is unknown and will be reported. The panel measures exact finite-panel differences and has no guaranteed precision for a one-point population difference.
- Inputs: Paths are relative to `/login2-data/leesangjun/SJ/actquant/search` unless absolute. The primary paths were checked from that root.
  - `../rloop/experiments/E-0021/results/selections.csv` and `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats` provide the locked grid identities and complete architectures.
  - `save/awq_table/2611101700_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_finals/archs.csv` supplies intact knapsack rows 7 and 13. Its sibling directories `m_helmet200_a100` and `m_lb16k_a100` supply the optional CPU inventory of historical output availability.
  - `../rloop/experiments/E-0013/results/panel/{panel_items.jsonl,split.json}` supplies the 600 diagnostic questions, cluster order and reserved split. `../rloop/experiments/E-0013/results/pilot/{knap7.jsonl,knap13.jsonl,timing_x.json}` supplies candidate reusable outputs and pilot timings.
  - `tests/rloop/{e0013_score2.py,e0013_frame.py}`, the imported evaluator, model and utility code in the search repository, `config/qwen3.json`, `save/awq_cache/` and `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/` supply the inference environment. Model and tokenizer files are under `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, mounted at `/SSD/huggingface/Qwen/Qwen3-8B/`. HELMET data and templates are under `/login2-data/leesangjun/SJ/HELMET/`, mounted at `/NAS/SJ/HELMET/`.
- Start from: `tests/rloop/e0013_score2.py` in panel mode. Use online activation-aware weight quantization (`--w_method awq`), native scoring and greedy decoding. Add CPU preparation and analysis for locked configuration inputs, provenance checks, paired intervals and timing. Use a private job directory for generated files.
- One-item command: After preparation writes a JSON list with the single named grid row 344 and its architecture to `/tmp/t12_grid_smoke.json` inside the allocated job, run from the search root: `python3 -u tests/rloop/e0013_score2.py --w_method awq --seed 0 --cfgs /tmp/t12_grid_smoke.json --panel ../rloop/experiments/E-0013/results/panel/panel_items.jsonl --tasks json_kv --m 1 --out /tmp/t12_grid_smoke_out`
- Expected fields: One output row with configuration, task, cluster, score, parsed output, text, generated token IDs and count, prompt hash, first-step top-20 token IDs and logits, and repository memory of 5,533,326,336 bytes.
- Question: At each primary cap, which comparator leads on the six-task diagnostic panel and how precisely is the lead estimated?

## Machine-readable predictions

Emit these directional readouts only for complete, valid budget comparisons. A bound below or above zero determines the planning action independently for each budget.

```predictions
- claim: C-0073
  metric: grid_minus_knapsack_lower_97_5_pp
  group: budget_5_155
  direction: above
  threshold: 0
  why: "A positive lower bound makes the corrected grid the leading planning comparator at 5.155 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_upper_97_5_pp
  group: budget_5_155
  direction: below
  threshold: 0
  why: "A negative upper bound makes the knapsack the leading planning comparator at 5.155 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_lower_97_5_pp
  group: budget_5_762
  direction: above
  threshold: 0
  why: "A positive lower bound makes the corrected grid the leading planning comparator at 5.762 GiB."
- claim: C-0073
  metric: grid_minus_knapsack_upper_97_5_pp
  group: budget_5_762
  direction: below
  threshold: 0
  why: "A negative upper bound makes the knapsack the leading planning comparator at 5.762 GiB."
```

## Hypotheses under test and predictions

| Explanation | Diagnostic outcome |
|---|---|
| The corrected grid leads on this diagnostic population. | The simultaneous interval lies above zero at the affected budget. |
| The intact knapsack leads on this diagnostic population. | The simultaneous interval lies below zero at the affected budget. |
| The comparison has insufficient precision to rank the rivals. | The interval includes zero. |
| An apparent difference comes from mismatched inference or scoring. | The architecture, prompt, decoding, scoring, or output provenance check fails. |

## Design

- Change only the intact architecture within each budget. Hold Qwen3-8B, 16,384-token context, A100-80GB hardware type, seed 0, templates, decoding and scoring fixed. Use the locked grid choices and unchanged knapsack as the measured rival. Freeze configuration hashes before reading scores.
- Use the 100 registered clusters per task for `json_kv`, `kilt_nq`, `kilt_triviaqa`, `kilt_hotpotqa`, `icl_banking77` and `icl_clinic150`. Verify uniqueness and exclusion of reserved clusters before inference.
- Reuse pilot rows only when architecture, quantization, hardware, decoding, prompt, cluster, scorer and genuine logits match. Run missing arms in parallel after the smoke check. Inventory historical output coverage and provenance on the CPU. Keep historical scoring outside this allocation.
- Known-answer checks: Identical arms yield zero in every bootstrap draw. Raising one of 100 synthetic zero scores to one in one task raises the six-task macro by exactly one-sixth of a percentage point. A changed prompt hash rejects its pair.

## Metrics

The primary metric is grid minus knapsack in percentage points, calculated as an equal-weight mean of six task differences at each cap. Report exact panel values and two-sided 97.5% marginal intervals for simultaneous coverage across the two budgets. Use 10,000 paired question-cluster bootstrap draws with seed 0, carrying both arms and budgets together and preserving any shared underlying query across tasks.

Report every task at both budgets with native and paired scores, output types, generated text and token IDs, truncation counts, and first-step logits. Investigate placeholder or nonfinite logits and unexplained disagreement between the generated first token and greedy scores. A failed provenance or logit check excludes the row until resolved. Report taskwise paired variance and cross-budget covariance as diagnostic planning inputs. Label the eight other budgets and the historical eight-family verdict as unscored here.

## Decision rule

| Outcome | Interpretation and action | Claim status and next stage |
|---|---|---|
| Lower bound exceeds zero at a budget. | Use grid as the leading comparator in prospective power scenarios for that budget. Apply the same paired variability reporting to either direction of lead. | Analyze in A. C-0073 remains supported. |
| Upper bound is below zero at a budget. | Use knapsack as the leading comparator in prospective power scenarios for that budget. | Analyze in A. C-0073 remains supported. |
| Valid interval includes zero. | Carry both rival orderings into planning. Request a separate historical redesign only if the inventory establishes feasible pairs and a precision calculation shows that collecting them could change an identified decision. | Analyze in A. C-0073 remains supported and ordering stays unresolved. |
| A budget fails the integrity or resource gate. | Report the failure and redesign the affected comparison if it can be recovered. | Use D for the affected comparison. |

The prospective charter verdict retains both baselines. Any stricter memory comparison first requires an agreed accounting convention and eligible intact comparators under that convention.

## Budget

- Max GPU-hours: 8 on A100-80GB, including the smoke check, loads and retries. Four configurations at roughly 445–463 seconds to load and 150–157 seconds per 60 questions imply about 2.2 GPU-hours for four full 600-question runs before setup and retries. Re-estimate after the first completed task.
- Max wall-clock: 8 hours of allocated execution excluding queue wait.

## Pseudocode

```text
Verify locked architecture hashes and recompute the common caps.
Freeze four configurations and the common question manifest.
Check synthetic controls and run one real grid question.
Validate reusable pilot rows and score missing pairs in parallel.
Check completeness, output provenance and paired prompt hashes.
Write task tables, tokens, logits, paired intervals and covariance.
Inventory historical artifacts separately and record whether a paired replay is feasible.
```
