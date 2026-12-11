The saved Qwen3-8B grid picker admits configurations between 100% and 100.5% of each nominal memory budget. I verified that the source, the 520 scored candidates, and all ten archived selections are available. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/analysis/rashomon_select.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/rescored/Qwen3-8B_seed_grid512_gjsdlogkeep_reg/iter_0.stats] I propose one zero-GPU replay to check historical provenance and independently lock grid picks under the hard cap. Which budgets have eligible replacements and how those replacements score remain unknown. [INFER]

## Gate response

```response
- id: I1
  issue: "The lower-edge explanation duplicates an existing ledger note and serves a baseline repair."
  decision: accept
  reason: "Remove the proposed hypothesis and preregister the replay as supporting work on the existing open grid-comparator problem."
- id: I2
  issue: "The replay leaves the repaired grid's verdict scores unmeasured."
  decision: alternative
  reason: "Prepare scoring as a follow-up once the replay has an assigned experiment ID and supplies eligible architecture hashes. The scoring run should estimate the grid comparison against intact baselines, since grid beating knapsack is neither required for baseline validity nor sufficient for charter success."
- id: I3
  issue: "A composite count turns accounting and provenance discrepancies into refutations."
  decision: accept
  reason: "Report the ten architecture identities separately from byte counts and budget-label discrepancies. On a mismatch, record the picker revision and input hashes and leave attribution unresolved if the selection-time revision cannot be established."
- id: I4
  issue: "The original grid may contain no eligible row at a budget."
  decision: accept
  reason: "Report the minimum grid cost and its shortfall from the cap, mark the comparison unavailable at that budget, and preserve the archived candidate set."
- id: I5
  issue: "The retrieval hypotheses lack prompt dictionaries and a decisive experiment."
  decision: alternative
  reason: "Keep both existing hypotheses at their current status and treat exact prompt recovery as one shared supporting task. Try one archived item by hash when the original data are accessible, since successful recovery enables classification but cannot establish either mechanism."
- id: I6
  issue: "Later scoring needs a stable record of the locked configurations."
  decision: accept
  reason: "Publish the full architectures, hashes, signed byte slack, and source provenance in results/grid_cap_manifest.json."
```

## Analysis

### C-0073 — Grid comparator exceeds the memory cap

The ledger reports that the single archived grid pick at 5.155 GiB uses 5.179679 GiB, and the single pick at 5.762 GiB uses 5.786124 GiB, under repository accounting at 16,384 tokens. The overspends are 0.024679 and 0.024124 GiB, respectively. These are recorded accounting values, pending a replay of the archive. [OBS:knowledge/claims.jsonl]

Both the draft and review support replaying the historical rule and changing only eligibility for the repaired comparator. E-0010 (the audited memory recount of the knapsack baseline and the existing search pick, `s0le`) is the nearest prior attempt. Its recount conventions are useful controls for checking whether a fixed architecture changes eligibility under different packing and cache accounting. [OBS:draft.md] [OBS:review.md] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0010/code/e0010_panel_memory.py]

The review favors queuing scoring immediately. The queue requires an assigned experiment ID for a dependency, and the current queue contains no replay ticket. The replay must also establish target availability before an executor can budget scoring. Once the manifest exists, use locked grid, knapsack and `s0le` configurations on identical prompts and hardware. Report paired grid-minus-knapsack and grid-minus-`s0le` estimates, per-task results, generations and logits, with fresh six-task and historical-panel results labeled separately. The grid-minus-knapsack sign measures relative quality. A future method must still clear both baselines. [OBS:PROMPT.md] [OBS:process/PROCESS.md] [OBS:process/directives.md] [INFER]

### C-0055 — Payload copy corrupted after correct record

E-0013 (the uniform-allocation timing pilot) recorded 13 failures over 20 configuration–item evaluations across two sampled configurations. Nine failures shared the first 9–19 characters of the gold value. The cheapest next check is to reconstruct one archived 4.548 GiB retrieval prompt and match its hash before comparing a generated prefix against every record value. The configured HELMET data path was unavailable in this session, so the hypothesis remains untested on the historical search pick. [OBS:knowledge/claims.jsonl] [OBS:draft.md] [INFER]

### C-0043 — Compressed keys collide in retrieval

The same pilot included three complete wrong-record values among its 13 failures. A complete rival value can result from several addressing errors. The registered collision prediction is stronger: after exchanging payloads and counterbalancing positions, the error follows the same physical record. Prompt recovery would establish which archived outputs identify a unique record and which are ambiguous. [OBS:knowledge/claims.jsonl] [INFER]

## Open questions

- Which of the ten archived choices reproduce under the verified historical inputs, and at which charter caps does the frozen grid supply a replacement? The same CPU enumeration answers both questions. [INFER]
- What is the verdict difference after grid repair? GPU cost and paired sample size remain unknown until the eligible arms and verdict inputs are verified. [INFER]

## Dropped

The draft’s proposed C-0080 (the lower-edge rule explains the grid picks) is omitted as a new claim. The ledger already records the tolerance as a likely cause, and testing the archived implementation is supporting work. The draft’s literature citations are omitted because the gate decision rests on source and archive inspection. [OBS:knowledge/claims.jsonl] [OBS:review.md] [INFER]

## Ranked shortlist

1. **Replay and lock the original grid.** One deterministic CPU pass establishes provenance and produces any feasible comparator configurations. [INFER]
2. **Score the locked grid against intact baselines.** Register the dependent run after confirming target coverage, verdict inputs and benchmark cost. [INFER]
3. **Recover one retrieval prompt by hash.** One CPU check serves both retrieval hypotheses once the source records are accessible. [INFER]

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0073","status":"open","notes":"The historical Qwen3-8B grid picker admits configurations from 100% to 100.5% of each nominal memory budget. The original 520 scored rows and ten archived picks are available for a deterministic replay. Historical identity reproduction and availability of hard-cap replacements will be reported separately."}
```

~~~prereg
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
~~~

~~~brief
**What changed.** We narrowed the work to repairing the grid comparator and separated historical reproduction from the search for eligible replacements.

**Question.** Can the original Qwen3-8B grid supply comparators that fit the memory caps at 16,384 tokens?

**Result.** C-0073 (archived grid picks exceed their memory caps) remains open. The recorded picks use 5.179679 GiB at a 5.155 GiB cap and 5.786124 GiB at a 5.762 GiB cap. Each value describes one archived configuration. The saved picker admitted configurations up to 0.5% above the cap, and all 520 scored candidates are available for replay.

**Why we think so.** The eligibility rule is visible in the source. The overspends come from the project record. The replay has yet to be run and audited.

**What would prove it wrong.** Recomputing both archived target picks within their caps would overturn the reported target overspends. An empty candidate set would show that the original grid cannot supply a replacement at that cap.

**Disagreements.** Both models favor the replay. One favors queuing verdict scoring now. The final plan registers scoring after the replay identifies which configurations can be evaluated.

**Next.** Replay the picker and publish the eligible architecture hashes. Allow up to 30 minutes on one central processing unit worker and zero graphics processing unit hours. We do not know yet how the replacements score.
~~~

~~~research-md
# Fair grid comparisons under a hard memory cap

## Problem

C-0073 (archived grid picks exceed their memory caps) affects the benchmark comparison for new mixed-precision search methods. The methods allocate memory across model weights, the attention key and value cache, and pruning. The project record lists one grid configuration at each primary target. At 16,384 tokens, it records 5.179679 GiB at a 5.155 GiB cap and 5.786124 GiB at a 5.762 GiB cap.

## What is established

E-0010 (audited historical memory recount) independently checked the knapsack baseline and the existing search pick, called `s0le`, under several memory-accounting conventions. The grid remains to be checked under those conventions.

## Current hypotheses

The grid thread has no new research hypothesis. Direct inspection shows that the saved picker takes the best stored calibration score from a band starting at the budget and extending 0.5% above it. The open baseline question is whether that implementation reproduces the saved choices and whether the original 520 scored rows contain eligible replacements.

Two related retrieval hypotheses remain untested on the archived search pick. C-0055 (copy corruption after selecting the correct record) predicts a uniquely identifying gold prefix followed by a wrong suffix. C-0043 (different keys address the same physical record) predicts that an error follows the record after payload exchange and position counterbalancing. A one-item prompt reconstruction matched by hash is the cheapest prerequisite for checking record identity in saved outputs.

## Tried and dropped

The draft proposed a separate claim for the historical selection rule. The review identified it as a baseline repair already covered by the open grid problem. The replay preserves the original candidate archive and calibration scores.

## Open questions and next step

Replay the historical picker and independently enumerate the candidates under each charter cap. Publish the full architectures, hashes and byte slack. If a cap has no eligible row, report the minimum grid cost and the shortfall and leave its grid comparison unavailable. We do not know yet how eligible picks score. The follow-up will evaluate locked architectures against the intact baselines and report per-task scores, generated tokens and logits.
~~~

```threads
threads:
  - problem: C-0073
    key_hypothesis: null
    key_solution: null
    why: "The replay determines which original grid configurations can serve as eligible comparators and which memory caps the grid cannot cover."
```

The replay is the lowest-cost next experiment because a single CPU enumeration can settle historical reproducibility and determine which target comparisons can proceed. [INFER]

```vote
next: A
focus: [C-0073]
reason: "Analyze the grid-cap replay for C-0073 (archived grid picks exceed their memory caps) to verify historical selections and identify eligible comparators at 5.155 and 5.762 GiB."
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