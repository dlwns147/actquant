The original Qwen3-8B grid picker used each nominal memory budget as the **lower** edge of its eligibility interval. It selected the lowest-scoring configuration between 100% and 100.5% of that budget, excluding every strictly under-budget candidate. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py] This gives a specific explanation for the archived overspends and a cheap test: replay the picker against the saved configurations, then change only the eligibility rule. Whether the original grid supplies a valid replacement at every budget remains unverified. [INFER]

## Analysis

### C-0073 — Grid comparator exceeds the memory cap

At 16,384 tokens, the archived grid selections reportedly use 5.179679 and 5.786124 GiB at caps of 5.155 and 5.762 GiB, respectively. These are deterministic model-accounting values for one configuration per target, with excesses of 0.024679 and 0.024124 GiB. The ledger reports overspends at all ten budgets. [OBS:knowledge/claims.jsonl]

The grid picker computes memory from the architecture, filters on `b <= memory_GiB <= 1.005*b`, and minimizes the stored calibration score `J` among survivors. I located its original scored archive, which contains 520 rows, and the ten emitted grid architectures. The candidate file’s name includes `grid512`, so assuming 512 rows would silently omit inputs. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats]

**C-0080 (the lower-edge rule explains the archived grid picks)** is the one new hypothesis. The following alternatives are controls in the same replay. A changed architecture or a different byte count can distinguish them without measuring a single benchmark item. [INFER]

| Explanation and prior plausibility | Replay the historical rule | Recount the same archived architectures | Apply the hard cap to the original grid |
|---|---|---|---|
| **Lower-edge selection, high.** The actual picker contains the inequality. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py] | Predicts all ten saved architectures, including both target rows, match the replay. A single verified mismatch refutes the all-ten attribution. [INFER] | Both archived targets should exceed their caps under the selection formula. Independent accounting tests whether their eligibility is convention-sensitive. [INFER] | Predicts changed, eligible picks at both targets if feasible candidates exist. [INFER] |
| **Accounting convention, plausible as a contributor.** E-0010 (audited integer-byte recount of knapsack and the existing search pick) distinguished packing and rotary-cache conventions, but its recount did not cover grid. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py] | Historical identities can still match. [INFER] | A target crossing back under its cap solely on recount is the distinguishing observation. Agreement on eligibility at both targets rules out this explanation for their classification under the tested conventions. [INFER] | A project-formula winner can remain sensitive to the accounting convention. [INFER] |
| **Archive or budget-label mismatch, lower but material.** Two intermediate archive labels differ from the charter by 0.001 GiB. The two primary target labels agree. [OBS:CHARTER.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py] | A missing architecture, a mismatched winner, or reproduction only under a different budget label exposes the issue. [INFER] | Recounting a wrongly joined row can give a perfectly repeatable answer. [INFER] | Replaying by exact budget string and canonical architecture tests this explanation before any replacement is accepted. [INFER] |

The highest-value measurement is **the identity of the selected architecture and its signed byte slack under each rule**, using all original candidates. It tests provenance and produces usable baseline configurations in the same CPU pass. The closest previous attempt is E-0010. Its implementation enumerates `s0le` and knapsack for the byte recount, so extending the recount to the original grid answers a distinct question. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py]

### C-0055 — Payload copy corrupted after correct record

E-0013 (the uniform-allocation timing pilot) recorded 13 failures across 20 configuration–item evaluations on key-value retrieval. Nine failed answers reproduced 9–19 initial characters of the gold value, and three were complete values of another record. Those observations favor a suffix-copy explanation for some failures of the two sampled allocations. They do not establish where the historical `s0le` configuration failed. [OBS:knowledge/claims.jsonl]

The archived 4.548 GiB generations and logit summaries exist for both intact comparators. The generation records contain the parsed answer and prompt hash. The logit records contain first-token correctness, margin, and answer-span log probability. The checked generation records omit the full prompt dictionary, and the configured `/NAS/SJ/HELMET` data root was unavailable in this session. Classifying a wrong answer as a rival record requires that dictionary. I would first recover the exact 4.548 GiB prompt records by hash, then classify each paired failure as an exact rival value, a uniquely gold-identifying prefix followed by corruption, or unresolved. [OBS:/login2-data/leesangjun/SJ/actquant/search/utils/helmet.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/logit/Qwen3-8B_a.jsonl] [INFER]

### C-0043 — Compressed keys collide in retrieval

A complete rival value is compatible with a collision. It is also compatible with selecting an irrelevant record for another reason. The existing hypothesis makes a stronger prediction: when the two payloads are exchanged and their positions counterbalanced, the error follows the same physical record. The archived lookup prompts with repeated values cannot identify that record from the emitted value alone. The same prompt-recovery step serves both retrieval targets, so neither warrants an independent inference run yet. [OBS:knowledge/claims.jsonl] [INFER]

Two verified papers delimit the inference. *KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference* analyzes sensitivity to key and value quantization. *Lost in the Middle: How Language Models Use Long Contexts* documents positional effects in retrieval. Neither establishes that two keys collided in these archived outputs. [KVTuner](https://arxiv.org/abs/2502.04420) [FACT:arXiv:2502.04420] · [Lost in the Middle](https://arxiv.org/abs/2307.03172) [FACT:arXiv:2307.03172]

## Open questions

- **Can the historical picker reproduce every saved grid row, and are there eligible replacements at both targets?** The source code resolves the direction of the inequality. Only replay against the saved rows resolves provenance and coverage. [INFER]
- **Does a replacement improve downstream quality?** Unknown. Historical scores belong to the architecture that generated them. Once replacement identities are locked, the fresh six-task comparison can use those identities and report paired per-task scores, generations, and logits. [OBS:process/directives.md] [INFER]
- **Can existing retrieval outputs distinguish selecting the wrong record from corrupting its suffix?** Only on items with identifiable records. Recovering prompt dictionaries and joining by hash is cheaper than generating new outputs. [INFER]

## Ranked shortlist

1. **Replay and repair grid eligibility.** The source archive and historical picker are available, both target comparisons depend on a valid grid, and the test costs zero GPU-hours. [INFER]
2. **Recover record identities for the paired retrieval audit.** One join would inform both copy corruption and key collision. The verified inputs currently support a partial output audit only. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"add","id":"C-0080","kind":"hypothesis","title":"Lower-edge rule explains archived grid picks","statement":"At all ten historical Qwen3-8B 16K budgets, selecting the first minimum stored calibration score in the original grid archive among configurations using between 100% and 100.5% of the nominal budget reproduces the archived grid architecture, and at both primary targets the reproduced architecture exceeds the hard cap under the selection-time formula.","status":"hypothesized","evidence":[{"type":"log","ref":"/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py"}],"parents":["C-0073"],"predictions":["A deterministic replay matches the canonical archived architecture at ten of ten historical budget labels and finds positive excess bytes at both 5.155 and 5.762 GiB."],"falsified_by":"With complete validated inputs, one or more historical architecture mismatches or one archived primary target within its original hard cap refutes the claimed attribution.","if_true":"Researchers comparing compression searches under a hard deployment cap would replay the grid eligibility predicate and lock feasible comparator architectures before interpreting downstream score differences.","source":"A"}
```

```refs-jsonl
{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"}
{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2502.04420","where":"arXiv","purpose":"Verify the scope of the key-quantization sensitivity precedent.","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"partial","note":"The study analyzes key and value sensitivity and searches layerwise cache precisions."}],"conclusion":"Layerwise sensitivity alone cannot identify a physical record collision in a generated answer."}
{"query":"https://arxiv.org/abs/2307.03172","where":"arXiv","purpose":"Verify position as a rival explanation in key-value lookup.","found":[{"id":"arXiv:2307.03172","title":"Lost in the Middle: How Language Models Use Long Contexts","relevance":"partial","note":"The study tests retrieval as the position of relevant information varies."}],"conclusion":"Position must be controlled when attributing a rival-record answer to a key collision."}
```

~~~prereg
# Preregistration — Reproduce the grid picker and lock cap-feasible comparators

**In plain words.** Replay the original grid selection and compare its outputs with the ten saved architectures. Then keep the candidates, scores and tie rule fixed while enforcing the deployment cap. Return the selected architectures, exact byte slack and any budgets the original grid cannot serve.

- Type: discriminative
- Target claims: C-0080 (historical lower-edge selection), C-0073 (grid comparator exceeds the cap)
- Code change: small
- Depends on: none
- Inputs: All paths below were located in the search repository rooted at `/login2-data/leesangjun/SJ/actquant/search`. They are relative to that root.
  - `save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats` — ordered grid architectures and measured scores.
  - `save/awq_table/2611030000_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_p2sel_moo4_keep/archs.csv` — original picker’s first ten budget strings.
  - `save/awq_table/2611230600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_grid/archs.csv` — archived winners, scores and historical candidate counts.
  - `tests/analysis/rashomon_select.py` — historical grid branch and tie convention.
  - `config/qwen3.json`, `utils/__init__.py`, `utils/func.py` — model dimensions and repository memory formula.
  - `tests/rloop/e0010_panel_memory.py` — audited independent integer-recount definitions and packing conventions.
- Start from: Extract the grid branch from `tests/analysis/rashomon_select.py` into a new CPU runner, `tests/rloop/grid_cap_replay.py`. Reuse the recount functions and constants from `tests/rloop/e0010_panel_memory.py` without running either script’s top-level workflow. The historical picker writes to existing output directories if executed directly.
- One-item command: `python3 -B tests/rloop/grid_cap_replay.py --budget 5.155 --out /tmp/grid_cap_smoke_5155` from the search root, after implementing the wrapper. One item is one actual budget evaluated against its entire candidate set.
- Expected fields: `budget_string`, `cap_bytes`, `rule`, `eligible_count`, `source_row`, `arch_sha256`, `stored_J`, `repo_bytes`, `recount_bytes_by_convention`, `slack_bytes`, `arch_matches_archive`, `score_matches_archive`, `band_count_matches_archive`.
- Question: Does the original lower-edge rule explain the archived grid identities, and which original grid architectures qualify under the exact deployment caps?

## Machine-readable predictions

```predictions
- claim: C-0080
  role: win
  metric: historical_checks_passed
  group: original_box
  direction: above
  threshold: 11.5
  why: "All ten historical architecture identities must match and both primary target picks must exceed their caps under the original formula."
- claim: C-0080
  role: kill
  metric: historical_checks_passed
  group: original_box
  direction: below
  threshold: 11.5
  why: "A valid replay failing any one of the twelve exact historical checks refutes the all-budget attribution."
```

## Hypotheses under test and predictions

| Explanation | Decisive observation |
|---|---|
| The original box accounts for the archived rows. | The ten identities reproduce and both target rows overspend under the formula used by the picker. |
| Accounting changes eligibility. | At least one primary target changes eligibility when its architecture is held fixed and only the recount convention changes. This can coexist with successful historical replay. |
| Archive provenance or budget semantics differ. | The archive lacks a saved architecture, or the historical rule selects a different architecture on the exact saved label. Report the first differing row, both scores and both byte counts. |

## Design

- **Manipulated variable.** Historical eligibility is `float(b) <= repo_bytes / 2**30 <= 1.005 * float(b)`, reproducing the source arithmetic. Prospective eligibility is `repo_bytes <= floor(Decimal(b) * 2**30)`. Preserve full precision from the repository formula for comparisons and flag fractional byte outputs explicitly.
- **Controls and strongest measured rival.** Use the same 520 archive rows, stored scores, row order and first-minimum tie behavior for both rules. The measured rival is the original saved grid at each budget. Retain duplicate rows in historical order. Match architecture identity using canonical sorted-key JSON and also verify score and historical candidate count.
- **Model and budgets.** Use Qwen3-8B, 16,384 tokens, group-size settings of 128, residual length 128 and eight sink tokens. Replay all ten original budget strings. For prospective picks use the ten charter caps `4.548, 4.750, 4.953, 5.155, 5.357, 5.560, 5.762, 5.964, 6.166, 6.368` GiB. Also emit hard-cap results for the two differing historical labels, 5.559 and 6.165 GiB. Never join those pairs by rounding.
- **Seeds, items and precision.** One deterministic enumeration, zero random seeds. All ten budget decisions are needed for the all-ten claim. The budgets share candidates and are not statistical replicates. One identity mismatch or one byte above an integer cap can change the decision. No bootstrap interval applies.
- **Known-answer test.** At a cap of 10,000 bytes, use candidates costing 9,999, 10,000, 10,001 and 10,051 bytes with scores 2, 3, 1 and 0 respectively. The historical box must pick 10,001 and the hard cap must pick 9,999. Add a score tie to verify original row order, an exact-cap-only case to verify inclusion, and an empty feasible set to verify explicit missingness.
- **Failure handling.** Invalid schemas, nonfinite scores, failed fixtures, duplicate budget keys or unexplained score/count discrepancies invalidate the run. Save diagnostics and withhold the machine verdict until the provenance issue is resolved. A valid, reproducible architecture mismatch is a scientific outcome.

## Metrics

Primary historical metric is the number of the ten exact identity matches plus the two primary target excess-byte checks. The range is 0–12. The primary practical comparison is the number of the two target caps with an available feasible grid winner under each rule, accompanied by the individual architectures and signed slack.

At every budget report feasible row count, distinct architecture count, archived and selected hashes, score, byte count and slack. For each winner report the independent rotary-cache/dense, deployed-constant/dense and word-packed recounts as sensitivity checks. The charter’s repository formula governs the main selection. A convention-dependent crossing must be visible in the manifest. Tokens, logits and task scores belong to a later benchmark of the locked configurations. No benchmark outcome enters this replay.

## Decision rule

| Outcome | Interpretation | Claim status and next stage |
|---|---|---|
| Valid replay passes all 12 historical checks. | The lower-edge rule accounts for the archived identities and both target overspends. | At A, propose support for C-0080 subject to audit. |
| Valid replay passes 0–11 checks. | The all-ten attribution fails. Report the precise mismatches and whether either target remains infeasible. | At A, propose refutation of C-0080. Keep C-0073 open wherever eligibility remains unresolved. |
| A hard-cap candidate exists at each charter budget. | The original grid supplies a complete prospective comparator manifest. | Freeze the winners and their accounting labels. Close the baseline repair after audit. |
| Any hard-cap candidate set is empty. | The original grid cannot supply a comparator at that cap. | Report the missing budget and minimum achievable grid cost. Keep the affected comparison open. |
| Fixtures or input integrity fail. | The replay cannot adjudicate the claim. | Hold both claims and redesign at D. |

Historical attribution and availability of replacements are separate decisions. A reproduced defect can coexist with an empty feasible set.

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 30 minutes on one CPU worker after scheduling, including smoke test and manifest verification.

## Pseudocode

```text
validate fixtures, schemas, archive order, architecture fields and finite scores
compute repository memory once per grid architecture at the frozen settings
for each original budget string:
    replay the original box and stable minimum score
    compare canonical architecture, score and candidate count with saved row
    recount the saved architecture and report signed slack
for each charter cap and each distinct historical cap:
    select the first minimum score among all rows at or below the exact cap
    if empty, record minimum grid cost and no winner
    otherwise save complete architecture, digest, source row, score and recounts
verify saved manifest by re-reading each selected source row
emit historical metrics only for a valid run
```
~~~

~~~brief
**What changed.** We found the original grid code and identified why an ostensibly equal-memory comparison could favor configurations above the limit.

**Question.** Can the original grid supply fair comparators for Qwen3-8B at 16,384 tokens?

**Result.** The historical picker treated each budget as the bottom of a band extending 0.5% upward. The recorded winners use 5.179679 GiB against a 5.155 GiB cap and 5.786124 GiB against a 5.762 GiB cap. We located the 520 scored grid rows needed to reproduce the choices and select replacements.

**Why we think so.** The inequality is visible in the original source. The excesses come from the project record. The proposed replay has not yet been run or audited.

**What would prove it wrong.** One verified mismatch among the ten historical architecture identities would refute the claim that this rule explains every archived pick. A target with no eligible candidate would show that the original grid cannot supply its replacement.

**Disagreements.** None recorded in this solo proposal.

**Next.** Replay both rules, verify byte counts and lock feasible grid architectures. Allow 30 minutes of CPU time and zero GPU-hours. We do not yet know how replacement architectures score on fresh tasks.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (archived grid configurations exceed their stated budgets) affects the comparison every proposed compression search must pass. At a fixed context length, each method chooses how much memory to spend on model weights and the attention key and value cache. A grid configuration that exceeds the cap cannot serve as the equal-budget comparator, even when the excess is small.

## What is established

E-0010 (audited historical memory-accounting experiment) independently recounted the existing search pick and knapsack configurations. It distinguished the repository memory formula from alternative choices for packing and model constants. Its recount did not cover grid. No audited experiment yet establishes which original grid architectures should replace the archived ones.

## Current hypotheses

C-0080 (the historical lower-edge rule explains the grid picks) is proposed as hypothesized. Direct source inspection found that the original picker minimized its stored calibration score among configurations from 100% to 100.5% of the nominal budget. In the source archive, all 520 candidates already have scores. The proposed CPU experiment will replay one selection per historical budget and compare all ten selected architectures to the ten saved winners. It will then apply the hard cap to the same candidates. Even a successful replay leaves downstream quality unknown.

Two retrieval explanations remain open. C-0055 (corruption while copying the correct value) predicts answers that begin with a record-identifying prefix and then diverge. C-0043 (different keys retrieve the same physical record) predicts complete rival values that follow a record when payloads are exchanged and positions counterbalanced. E-0013 (uniform-allocation timing pilot) reported nine gold-prefix failures and three complete wrong-record values among 13 failures in 20 configuration–item evaluations. These pilot counts are descriptive and concern different configurations from the historical search pick.

## Tried and dropped

The grid replay reuses the original stored scores and changes only eligibility. It introduces no search metric. The earlier integer recount remains relevant as an accounting control. No graveyard method needs revival.

## Open questions and next step

First determine whether the historical rule reproduces all ten picks and whether the original grid contains an eligible winner at each target. Use exact budget strings because two intermediate archive labels differ from the charter by 0.001 GiB. Publish the full selected architectures so later runs can score precisely those configurations.

For retrieval, we do not yet know which incorrect answers came from other records on the historical 4.548 GiB prompts. The cheapest next step is to recover the prompt dictionaries and match them to saved answers and logits by input hash. A shared early token alone cannot identify a record.
~~~

```threads
threads:
  - problem: C-0073
    key_hypothesis: C-0080
    key_solution: null
    why: "Replaying the original grid picker can explain the historical overspends and identify eligible comparators for fresh evaluations."
```

The CPU replay is ready for gate review. Its result determines which grid architectures can enter the fresh comparison at the two target budgets. [INFER]

```vote
next: A
focus: [C-0073, C-0080]
reason: "Analyze the deterministic grid replay to establish whether the historical picker explains all ten saved choices and whether the original grid supplies feasible comparators at 5.155 and 5.762 GiB."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: high
escalate: false
escalate_reason: ""
```