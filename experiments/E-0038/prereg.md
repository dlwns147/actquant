# Preregistration — Dependency-guided placements versus matched placements

A weight-setting change can alter what a later attention layer reads or writes. Test whether measuring that dependency improves which joint precision allocation a fixed-cost search selects.

- Type: poc
- Target claims: C-0134 (dependency-guided placement at fixed precision counts)
- Code change: new
- Depends on: none
- Size: One paired search seed, one incumbent, and eight distinct endpoint evaluations per arm, plus the shared incumbent. Eight gives a one-batch screen with a bounded tracing cost. Test the locked picks on 221 independent question clusters per task across six tasks, paired across arms. E-0024 (audited comparator variance planning) implies approximately 0.51 percentage points of macro standard error at this size, or 0.73 points with twice the paired variance. This is a planning proxy from one grid–knapsack pair, and inference is conditional on the locked picks.
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/search`, verified paths are `tests/test_unit.py`, `config/qwen3.json`, `evaluator.py`, `model/`, `quant/`, `utils/`, `save/awq_cache/`, `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, and `data_local/ultrachat/test_sft.parquet`. Under `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results`, use `step0/fresh/fresh_keys.json`, `panel/panel_items.jsonl` and `panel2/panel_items.jsonl` for eligibility and prior-use exclusion. Also use `/login2-data/leesangjun/SJ/HELMET/` for verdict tasks, `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/` for model and tokenizer, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, `/login2-data/leesangjun/script/stage.sh`, `/login2-data/leesangjun/script/cleanup.sh`, `/data-store1/leesangjun/images/actquant_260518.tar`, and the verified `huggingface_hub-0.30.2-py3-none-any.whl` and `transformers-4.51.3-py3-none-any.whl` in `/login2-data/leesangjun/SJ/wheels/`.
- Start from: Reuse `e0013_frame.py` for bytes, `e0013_prep.py` and `e0013_score2.py` for item preparation and judgment, and `t14_redund.py` for native forwards. Implement the intervention and matched proposal runner as `tests/rloop/t13_dependency_poc.py`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t13_dependency_poc.py --smoke --cap 5.762 --seed 118"`
- Expected fields: One real calibration window and matched move pair, exact bytes, role counts, edit signature, source and receiver, unchanged-patch and plant tests, intervention margin, complete-window objective, elapsed seconds and peak device memory. Smoke builds its inputs from the listed sources.
- Question: Do measured dependencies improve fresh six-task accuracy over matched placements at fixed bytes and evaluation count?
- Rival mechanism: Depth and role account for the useful placement structure. Preserving the actual intervention scores on their own edges then produces a fresh advantage below two percentage points over scores permuted among edges with the same depth and role signature.
- Threshold basis: Use the two-point effect from the existing prospective sizing exercise as the minimum gain that justifies tracing before a larger trial. The variance proxy gives a one-sided 95% margin of roughly 0.85 points, or 1.20 points at twice the variance. At the proxy variance the screen can separate observed differences below about 1.15 points or above about 2.85 points from the two-point boundary.

## Machine-readable predictions

```predictions
- claim: C-0134
  role: win
  metric: macro_delta_lower_pp
  group: dependency_vs_matched
  direction: above
  threshold: 2
  why: "The paired lower bound exceeds the minimum gain that merits a larger evaluation."
- claim: C-0134
  role: kill
  metric: macro_delta_upper_pp
  group: dependency_vs_matched
  direction: below
  threshold: 2
  why: "The paired upper bound excludes the planned material accuracy gain."
```

## Hypotheses under test & predictions

| Claim | Prediction | Rival prediction |
|---|---|---|
| C-0134 | The graph-guided locked pick clears the material-advantage boundary. | Conditioning on the depth and role signatures removes the material advantage. |

## Design

- Manipulated variable: Association of a measured intervention score with its source–receiver edge. From the incumbent, build paired within-role swaps of an upstream weight setting and a later cache setting, preserving each role’s option counts. Measure absolute change in the full-model top-two logit margin when the upstream projection’s full-precision residual contribution is restored only at the downstream key or value projection input. Fix the token pair before patching. Rank the same feasible move menu using these measured scores and a seeded permutation within strata matching source and receiver roles, layer separation, depth bands and swap option signatures. Use canonical architecture hash for ties.
- Controlled variables: Starting architecture, actual integer bytes, role-wise option counts, edit distances, model, context length, calibration objective, number of complete evaluations and verdict pipeline. First run a CPU-only archive support and move feasibility check. Report exact hits by endpoint and panel identity. If eight matched endpoints per arm cannot be locked, return HOLD. Trace a single real edge first and run the rest only if its timing supports the budget. Interventions are a proposal cost and are charged to the method.
- Strongest simple baseline: The same count-preserving operator with intervention scores reassigned within the matched strata.
- Model / data: Qwen3-8B at 16,384 tokens. Use 17 disjoint 16,384-token windows formed by concatenating complete conversations in deterministic parquet order with a fixed separator and splitting the resulting token stream without overlap. Use the first window for graph measurement and the remaining 16 for the existing token-mean Jensen–Shannon objective against full precision, applied identically to every endpoint. This common offline corpus is a design choice for the screen. It measures the difference between operators under the same objective and corpus. Select the lowest-scoring configuration in each arm, including the common incumbent, and lock both architecture hashes before accessing verdict labels. Freeze a distinct fresh panel using the eligible pool, excluding normalized clusters and prompt hashes from prior panels. Use the existing seeded synthetic lookup generator for lookup shortfalls. If any other task has insufficient eligible clusters, return HOLD.
- Seeds / independent items: Search seed 118. Independent inference units are fresh question clusters, with one deterministic greedy decode per locked configuration. Windows used to measure the graph and select picks are disjoint by source conversation. Record `split` and exclude any cross-split source overlap.
- Known-answer / sanity test: An identity patch changes the measured margin by zero within the repeat-forward error measured by the smoke. On a two-path synthetic model with a known nonzero contribution on one edge, restoring only that edge changes a signed margin by the injected contribution. Verify exact byte equality, count equality, planted ranking, and disjoint verdict keys before emitting bounds.

## Metrics

- Primary: Equal-weight six-task macro score difference in percentage points, graph-guided minus matched, with paired one-sided 95% bounds from task-stratified cluster resampling. Valid identical picks give an exact zero contrast.
- Secondary: Per-task scores and uncertainty, raw generated tokens, first divergent token and the two competing logits under the shared prefix, evaluation counts and compute by phase.

## Decision rule

| Outcome | Interpretation | Claim status change after audit | Next stage |
|---|---|---|---|
| Lower bound above 2 points | Material gain over matched placement | Eligible for supported at this cap | A |
| Upper bound below 2 points | Material gain excluded for the locked picks | Eligible for refuted at this cap | A |
| Boundary covered, insufficient matching or invalid run | Screen unresolved | Retain hypothesized | A for valid results, D for a repairable execution failure |

## Budget

- Max GPU-hours: 12, including tracing on L40S and paired verdict scoring on A100-80GB. Measure time in the smoke and stop as HOLD if projected work exceeds the ceiling.
- Max wall-clock: One CPU-hour for feasibility and 18 hours of active execution after scheduling.

## Pseudocode

```text
enumerate matched move support on CPU and record exact archive hits
smoke a real patch and check timing, legality and byte invariants
measure edge interventions and freeze matched score permutation
score both locked menus on the same 16 complete windows
lock picks before loading verdict labels
score the same fresh clusters and emit paired bounds and token evidence
```
