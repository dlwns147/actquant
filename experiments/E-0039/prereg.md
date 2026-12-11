# Preregistration — Compound exchanges versus greedy cap-fill

Several cache option changes may jointly fund a weight upgrade while keeping deployed bytes exact. Compare a proposal operator that solves the byte balance directly with ordinary proposals followed by greedy repair.

- Type: poc
- Target claims: C-0135 (compound byte-balanced compression exchanges)
- Code change: new
- Depends on: none
- Size: One paired search seed and one incumbent, with up to eight matched distinct endpoint evaluations per arm plus the shared incumbent. Use the same effective count in both arms, with a minimum of one distinct pair. Use 221 fresh question clusters per task for six paired tasks. E-0024 (audited comparator variance planning) implies about 0.51 percentage points of macro standard error or 0.73 points at twice the paired variance. The CPU support certificate and comparison of identical locked schedules are exact for this finite design.
- Inputs: Under `/login2-data/leesangjun/SJ/actquant/search`, verified paths are `tests/test_unit.py`, `config/qwen3.json`, `evaluator.py`, `model/`, `quant/`, `utils/`, `save/awq_cache/`, `save/awq_table/Qwen3-8B_w234_g128_pileval128x512_asym_bf16/`, `save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats`, `save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, and `data_local/ultrachat/test_sft.parquet`. Under `/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/results`, use `step0/fresh/fresh_keys.json`, `panel/panel_items.jsonl` and `panel2/panel_items.jsonl` for eligibility and exclusion. Also use `/login2-data/leesangjun/SJ/HELMET/`, `/data-store1/leesangjun/SSD/huggingface/Qwen/Qwen3-8B/`, `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`, `/login2-data/leesangjun/script/stage.sh`, `/login2-data/leesangjun/script/cleanup.sh`, `/data-store1/leesangjun/images/actquant_260518.tar`, and the verified `huggingface_hub-0.30.2-py3-none-any.whl` and `transformers-4.51.3-py3-none-any.whl` in `/login2-data/leesangjun/SJ/wheels/`.
- Start from: Reuse `e0013_frame.py` for legal choices and byte counts, and `e0013_prep.py`, `e0013_score2.py` and `t14_redund.py` for panel preparation and model scoring. Implement the new operator and repair in `tests/rloop/t13_exchange_poc.py`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "pip install -q --no-deps /NAS/SJ/wheels/huggingface_hub-0.30.2-py3-none-any.whl /NAS/SJ/wheels/transformers-4.51.3-py3-none-any.whl && python3 -u tests/rloop/t13_exchange_poc.py --smoke --cap 5.762 --seed 119"`
- Expected fields: Incumbent and endpoint hashes, legal option changes, signed byte increments, final slack, repair steps, archive match status, fixture result and one complete-window calibration score with elapsed seconds and peak device memory when a matched pair exists.
- Question: Do bounded exact compound moves improve a locked pick over ordinary proposals plus cap-fill at the same deployed bytes?
- Rival mechanism: Cap proximity and the score rank of existing proposals explain the apparent benefit of coordinated changes. Once repair fills ordinary proposals to the same byte target, the compound pick’s fresh advantage stays below two percentage points. Identical finite schedules imply identical locked picks.
- Threshold basis: The two-point threshold comes from the prospective sizing exercise and is the minimum gain that licenses a larger trial. Comparator variance gives an approximate one-sided margin of 0.85 points at the planned size, or 1.20 points at twice the variance. A certified absence of feasible compound moves excludes any improvement by this bounded operator from its registered start, with zero sampling noise.

## Machine-readable predictions

```predictions
- claim: C-0135
  role: win
  metric: macro_delta_lower_pp
  group: compound_vs_repaired
  direction: above
  threshold: 2
  why: "The paired lower bound exceeds the gain needed to justify implementing a broader compound search."
- claim: C-0135
  role: kill
  metric: macro_delta_upper_pp
  group: compound_vs_repaired
  direction: below
  threshold: 2
  why: "The valid comparison excludes a material gain, including exact zero for provably identical picks."
```

## Hypotheses under test & predictions

| Claim | Prediction | Rival prediction |
|---|---|---|
| C-0135 | Exact multi-setting exchanges change the chosen configuration and clear the material fresh-accuracy boundary. | Cap-fill repair recovers the same choices or excludes a material gain by the compound pick. |

## Design

- Manipulated variable: Proposal construction. Start both arms from the unique archived `s0le` pick at 5.762 GiB, targeting its recounted byte total. For each possible one-bit weight upgrade, enumerate legal sums of up to four byte-decreasing key or value cache changes on distinct role-layer slots, using a meet-in-the-middle join on byte deltas. Keep exact balances. Compare with a seeded schedule of ordinary weight upgrades and cache edits filtered for feasibility, followed by greedy positive-byte repair. Repair repeatedly selects the largest legal increase that fits, preserves the shared weight upgrade, stays within the total edit-count limit and breaks ties by canonical slot and option order.
- Controlled variables: Pair endpoint menus by upgraded slot, final key and value edit counts, actual bytes and number of distinct full-configuration evaluations. Lock hash-sorted schedules before calibration. Run the CPU check before model scoring. Compare scheduled endpoint identities and record archived scores only on exact architecture and panel matches. If schedules are identical, or certified compound support is empty, the common incumbent or identical menus imply an exact zero efficacy contrast. If there are distinct compound endpoints but the repaired arm cannot be matched, return HOLD.
- Strongest simple baseline: Ordinary local mixed-precision proposals with greedy cap-fill repair and a common incumbent.
- Model / data: Qwen3-8B at 16,384 tokens. Score every configuration on the same 16 complete non-verdict UltraChat windows, built by concatenating conversations in deterministic parquet order with a fixed separator and packing nonoverlapping 16,384-token windows. Hold the full-precision-referenced token-mean Jensen–Shannon objective fixed across arms. Lock the minimum-score pick per arm before accessing verdict labels. Use a six-task panel disjoint from the dependency-guided screen, the E-0022 panels and historical scored clusters and prompt hashes. Use the existing seeded synthetic lookup generator for lookup shortfalls. Missing clusters on another task give HOLD.
- Seeds / independent items: Search seed 119. One deterministic decoding run per pick on paired fresh clusters. Freeze selection and evaluation IDs and record `split`. Uncertainty covers questions conditional on these picks.
- Known-answer / sanity test: On a synthetic menu with weight upgrade \(+5\) bytes and available cache changes of \(-1\), \(-1\), and \(-3\) on separate slots, recover an exact three-change compensation and certify that no one- or two-change compensation exists. Cross-check the join against exhaustive search on the fixture, then recount all real endpoint bytes from configurations.

## Metrics

- Primary: Paired equal-weight six-task macro advantage in percentage points, with one-sided 95% task-stratified cluster bounds. On the pre-specified identity or empty-support paths, record both bounds as exactly zero and persist the certificate.
- Secondary: Per-task scores and intervals, generated token IDs, shared-prefix competing logits, endpoint overlap, byte slack, edit count, archive coverage and compute.

## Decision rule

| Outcome | Interpretation | Claim status change after audit | Next stage |
|---|---|---|---|
| Lower bound above 2 points | Compound construction beats cap-fill repair by a material amount | Eligible for supported at this cap | A |
| Upper bound below 2 points or exact-zero certificate | Material gain excluded for the finite matched screen | Eligible for refuted at this cap | A |
| Boundary covered, insufficient matching or invalid run | Screen unresolved | Retain hypothesized | A for valid results, D for a repairable execution failure |

## Budget

- Max GPU-hours: 10, including complete calibration scoring and verdict on A100-80GB. Charge zero GPU-hours for a CPU certificate. Time a real endpoint during the smoke and stop as HOLD if the complete run would exceed the ceiling.
- Max wall-clock: Two CPU-hours for the support check and 16 hours of active execution after scheduling.

## Pseudocode

```text
load independent incumbent and enumerate exact local byte balances
build greedy-repaired ordinary proposals and match actual bytes and edit counts
check full locked schedules and exact archive support
emit a certificate for empty compound support or identical schedules
otherwise score complete calibration windows and lock the winners
judge the locked pair on fresh clusters and compute paired bounds
```
