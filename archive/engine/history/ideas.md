# Ideas

One graph per problem: live ideas by title; dropped or refuted ones folded into one node. [← research status](../HISTORY.md)

## Hypothesis board

| Proposed | Testing | Supported | Refuted | Dropped |
|---|---|---|---|---|
| **C-0012** R16-H1 answer-name preference: s0le's extra ICL errors follow the label STRING rather than the class. Prediction: s0le - knapsack same-string incidence > 0 at 5.762. Falsified by: errors follow the class (same-class persistence) with no same-string excess. (Interim R17 evidence points to falsification.) | **C-0023** Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25. (in E-0001) | **C-0142** Current search has no per-head value screen | **C-0031** Repeated queries narrow archived intervals | **C-0022** Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or LongBench-16K task has zero eligible fresh clusters after deduplication by normalized query and source-text hash across all prior verdict, diagnostic and calibration manifests (including LongBench-E). |
| **C-0027** At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under blinded entity-level adjudication including scorer ties. | **C-0025** Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16. (in E-0008) |  |  | **C-0024** A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 under each fixed label map. |
| **C-0028** Alias handling or incidental substring matches produced the archived knapsack RAG advantage. | **C-0026** The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neither a pure offset nor improved discrimination). (in E-0008) |  |  | **C-0038** Small pool plus noise hides winners |
| **C-0029** Inferred demonstrations hide fresh clusters | **C-0032** Calibration draw changes paired advantage (in E-0006) |  |  | **C-0039** Error projected onto answer-discriminating directions |
| **C-0030** Independent candidates share item failures | **C-0034** Key precision predicts retrieval loss (in E-0005) |  |  | **C-0041** Compression corrects FP16 reference errors |
| **C-0033** Search seeds select distinct near-ties | **C-0042** Answer stability under shuffling explains wins (in E-0017) |  |  | **C-0044** Compressed model returns obsolete value |
| **C-0037** Memory miscounting inflates knapsack advantage | **C-0071** Competitor projection merely tracks total error (in E-0019) |  |  | **C-0045** Early stopping after a correct prefix |
| **C-0040** Module precision thresholds cause benchmark damage | **C-0122** Skipped positions improve length-transfer ranking (in E-0035) |  |  | **C-0046** Knapsack sits in the far tail |
| **C-0043** Compressed keys collide in retrieval | **C-0134** Dependency-guided placement at fixed precision counts (in E-0038) |  |  | **C-0047** Knapsack wins by preserving FP16-correct answers |
| **C-0054** Position-dependent access captures retrieval queries |  |  |  | **C-0048** Compression flips close FP16 decisions symmetrically |
| **C-0055** Payload copy corrupted after correct record |  |  |  | **C-0049** Shuffle agreement gap re-reads FP16 fidelity |
| **C-0056** Retrieval contributes little at target budgets |  |  |  | **C-0050** Repeated wrong answers carry agreement excess |
| **C-0103** Low-bit weight base floors UUID retrieval |  |  |  | **C-0051** Agreement gap concentrated by gold-document position |
| **C-0113** Key packing reverses allocation order |  |  |  | **C-0052** Shuffle agreement ranks a uniform configuration pool |
| **C-0120** Feasible allocation coverage improves batch yield |  |  |  | **C-0053** Archived winner more shuffle-stable on same items |
| **C-0121** Passage-order evidence predicts allocation rank |  |  |  | **C-0057** Current competitors receive extra protection |
| **C-0123** Pruning deletes rotated K-quantization noise |  |  |  | **C-0058** Protection follows the leading token |
| **C-0125** No pruning-quantization coupling at tested settings |  |  |  | **C-0059** Protection spans shared plausible tokens |
| **C-0126** Pooled allocation coverage improves gain recovery |  |  |  | **C-0060** Confidence strata explain pooled projection |
| **C-0139** Batch gain at deployment caps |  |  |  | **C-0061** Document sampling obscures energy orderings |
| **C-0140** One-edit repair from larger cap |  |  |  | **C-0062** Extreme observations determine total error |
|  |  |  |  | **C-0063** Knapsack error grows more slowly with context |
|  |  |  |  | **C-0072** Energy orderings disagree across spaces |
|  |  |  |  | **C-0096** Task-specific allocation gains transfer |
|  |  |  |  | **C-0099** Second copy reverses allocation ranking |
|  |  |  |  | **C-0100** Redundancy rescues all allocations equally |
|  |  |  |  | **C-0101** Apparent redundancy gain is nearest-copy recency |
|  |  |  |  | **C-0124** Transferred query moments beat prompt-tail mask |
|  |  |  |  | **C-0135** Compound byte-balanced compression exchanges |
|  |  |  |  | **C-0141** Joint value screen beats independent-head screen |

## C-0089 — Inventory upgrade-compatible allocation pairs

From: C-0003 (On the five knapsack-independent arms with verdicts (s0le, rjsd, sgap, genome, cpf), even a benchmark oracle finishes -1.01 / -0.92 macro behind the knapsack at 5.155 / 5.762: no selector over the existing pool can beat the knapsack there.)

```mermaid
flowchart LR
  C0089["C-0089<br/>Inventory upgrade-compatible allocation pairs"]
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0089 — Inventory upgrade-compatible allocation pairs** · open: The downstream score archive needs a coverage inventory of independent Qwen3-8B configurations that do and do not form componentwise upgrade-compatible pairs between 5.155 and 5.762 GiB at 16,384 tokens. _(iter 69)_

</details>

## C-0094 — What limits fixed-cost joint compression search

From: C-0003 (On the five knapsack-independent arms with verdicts (s0le, rjsd, sgap, genome, cpf), even a benchmark oracle finishes -1.01 / -0.92 macro behind the knapsack at 5.155 / 5.762: no selector over the existing pool can beat the knapsack there.)

```mermaid
flowchart LR
  C0094["C-0094<br/>What limits fixed-cost joint compression search"]
  E0024C0094[/"E-0024 pass"/]
  E0025C0094[/"E-0025 pass"/]
  E0030C0094[/"E-0030 pass"/]
  C0095["C-0095<br/>Archived variance sets conditional trial size"]
  E0024C0095[/"E-0024 pass"/]
  C0128["C-0128<br/>Uniform placements seldom reach incumbent profiles"]
  E0030C0128[/"E-0030 pass"/]
  C0134["C-0134<br/>Dependency-guided placement at fixed precision counts"]
  E0038C0134[/"E-0038 not run"/]
  E0030C0134[/"E-0030 pass"/]
  C0094dead["✗ 2 dropped<br/>Task-specific allocation gains transfer  Compound byte-balanced compression exchanges"]
  C0094 -.- E0024C0094
  C0094 -.- E0025C0094
  C0094 -.- E0030C0094
  C0094 --> C0095
  C0095 -.- E0024C0095
  C0094 --> C0128
  C0128 -.- E0030C0128
  C0094 --> C0134
  C0134 -.- E0038C0134
  C0134 -.- E0030C0134
  C0094 -.-> C0094dead
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0024C0094,E0025C0094,E0030C0094,E0024C0095,E0030C0128,E0038C0134,E0030C0134 experiment
  classDef killed fill:#eeeeee,stroke:#999,color:#666
  class C0094dead killed
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0094 — What limits fixed-cost joint compression search** · open: At a fixed full-document evaluation budget and hard memory cap, it is open whether joint weight, cache and channel-pruning search loses downstream quality through limited candidate proposal coverage, unstable calibration comparisons or a stable calibration objective that misorders candidates on fresh tasks. _(iter 69)_
  - experiment **E-0024** diagnostic — Size a locked comparison at the two target caps · audit ✓ pass
  - experiment **E-0025** discriminative — Do task-specific allocation gains transfer? · audit ✓ pass
  - experiment **E-0030** diagnostic — Are incumbent precision profiles rare under placement sampling? · audit ✓ pass
  - **C-0095 — Archived variance sets conditional trial size** · observed: For a locked Qwen3-8B comparison at 16,384 tokens using six equally weighted tasks, archived grid-versus-knapsack paired variances imply minimum equal counts of 423 and 221 independent question clusters per task at 5.155 and 5.762 GiB, respectively, or 846 and 442 at twice those variances, for the preregistered four-contrast test of a true two-percentage-point lead. _(iter 72)_
    - experiment **E-0024** diagnostic — Size a locked comparison at the two target caps · audit ✓ pass
  - **C-0096 — Task-specific allocation gains transfer** · ✗ killed: At 5.762 GiB on Qwen3-8B at 16,384 tokens, selecting one of 20 frozen band-uniform allocations separately for each of six tasks on 50 question clusters per task yields at least two equally weighted six-task percentage points of expected held-out advantage over selecting the best common allocation on the same question clusters. _(iter 73)_
    - experiment **E-0025** discriminative — Do task-specific allocation gains transfer? · audit ✓ pass
    - ✗ graveyard **G-0155**: The audited held-out six-task advantage was −3.00 percentage points, and its approximate 95% upper bound of +0.26 fell below the registered +2-point threshold. · revive if: Reopen the conclusion about the original locked choices only if an audited correction to scoring, alignment, or decoding removes the valid upper bound below +2 points. A separately preregistered claim about a different pool requires independent held-out evidence.
    - ✗ graveyard **G-0156**: killed at iter 85 by both voters: C-0094 (what limits fixed-cost joint compression search) should next test candidate coverage because the locked per-task choices failed their practical transfer prediction and neither common choice demonstrated a lead over knapsack. · revive if: –
    - **C-0112 — Selection gains shrink on held-out questions** · observed: For one frozen Qwen3-8B pool of 20 allocations per cap at 16,384 tokens, the equally weighted six-task advantage of separate task winners over a common winner fell from +4.00 selection points to −3.00 held-out points at 5.762 GiB and from +8.00 to +0.33 points at 5.155 GiB. _(iter 85)_
      - experiment **E-0025** discriminative — Do task-specific allocation gains transfer? · audit ✓ pass
  - **C-0128 — Uniform placements seldom reach incumbent profiles** · observed: For Qwen3-8B at 16,384 tokens, zero of 4,096 uniform placements per cap in the 0.05 GiB bands below 5.155 and 5.762 GiB had a precision-count profile with multiplicity at or below either corrected grid or the existing benchmark-free search pick s0le, giving a pointwise 95% Wilson upper bound of 0.0937% for each reference. _(iter 113)_
    - experiment **E-0030** diagnostic — Are incumbent precision profiles rare under placement sampling? · audit ✓ pass
  - **C-0134 — Dependency-guided placement at fixed precision counts** · hypothesized: For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, ranking count-preserving joint compression moves by measured producer–consumer dependence yields a locked pick at least two fresh six-task percentage points better than a depth- and role-matched operator with the same actual bytes and full-document evaluation count. _(iter 118)_
    - experiment **E-0038** poc — Dependency-guided placements versus matched placements · not run yet
    - experiment **E-0030** diagnostic — Are incumbent precision profiles rare under placement sampling? · audit ✓ pass
  - **C-0135 — Compound byte-balanced compression exchanges** · ✗ killed: For Qwen3-8B at 16,384 tokens and a 5.762 GiB hard cap, proposing compound exchanges that fund a one-bit weight upgrade with up to four cache-option changes yields a locked pick at least two fresh six-task percentage points better than ordinary weight and cache edits followed by greedy cap-fill at the same deployed bytes and evaluation count. _(iter 118)_
    - experiment **E-0039** poc — Compound exchanges versus greedy cap-fill · audit ✓ pass
    - ✗ graveyard **G-0163**: engine KILL verdict of E-0039: kill condition met: macro_delta_upper_pp compound_vs_repaired = 0 (< 2.0: met) · revive if: the analysis shows the kill row misread the result

</details>

## C-0090 — Classify stored answer failures

From: C-0006 (At 4.548 the macro hides a task trade: knapsack minus s0le json_kv +19.0, qasper -10.1, code family -5.0, RAG -6.5; json_kv losses of s0le are suffix copy errors (69 of 178 first-token-correct items fail generation; gold-span lp AUROC .952 vs first-token margin .675).)

```mermaid
flowchart LR
  C0090["C-0090<br/>Classify stored answer failures"]
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0090 — Classify stored answer failures** · open: Existing key-value lookup and in-context classification outputs need task- and cap-specific counts of wrong answers that begin with a correct payload prefix and wrong answers that fail before such a prefix. _(iter 69)_

</details>

## C-0091 — Verify verdict cache commit boundary

From: C-0010 (Length: historical 16K picks minus knapsack on the four-family HELMET macro, Llama +1.29 / +2.77 / +3.17 at 16 / 32 / 64K (recall +22 -> +44 at one budget); Qwen3 -0.82 / -1.84 at 16 / 32K (recall +4 -> -32 at one budget). Every historical 128K box pick overspent its budget.)

```mermaid
flowchart LR
  C0091["C-0091<br/>Verify verdict cache commit boundary"]
  C0109["C-0109<br/>Trace weight-dependent ThinK mask turnover"]
  C0091 --> C0109
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0091 — Verify verdict cache commit boundary** · open: The one-shot long-context verdict backend needs a trace identifying whether it packs the initial compressed cache before all request tokens have been processed. _(iter 69)_
  - **C-0109 — Trace weight-dependent ThinK mask turnover** · open: The verdict-backend trace needs to establish whether an irrelevant edit changes ThinK key-channel retention differently across weight allocations with matched cache settings and pruning counts. _(iter 83)_

</details>

## C-0073 — Grid comparator exceeds memory cap

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0037 (Memory miscounting inflates knapsack advantage)

```mermaid
flowchart LR
  C0073["C-0073 ✓<br/>Grid comparator exceeds memory cap"]
  E0021C0073[/"E-0021 pass"/]
  E0023C0073[/"E-0023 pass"/]
  C0086["C-0086<br/>Primary grid feasibility depends on recount"]
  E0021C0086[/"E-0021 pass"/]
  C0087["C-0087<br/>Hard-cap grid scores improve at two labels"]
  E0021C0087[/"E-0021 pass"/]
  C0088["C-0088<br/>Hard-cap baselines have unresolved ordering"]
  E0023C0088[/"E-0023 pass"/]
  C0073 -.- E0021C0073
  C0073 -.- E0023C0073
  C0073 --> C0086
  C0086 -.- E0021C0086
  C0073 --> C0087
  C0087 -.- E0021C0087
  C0073 --> C0088
  C0088 -.- E0023C0088
  classDef supported fill:#d9f2d9,stroke:#008300
  class C0073 supported
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0021C0073,E0023C0073,E0021C0086,E0021C0087,E0023C0088 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0073 — Grid comparator exceeds memory cap** · ✓ supported: Under the repository's memory formula at 16K context (group size 128, residual length 128, 8-token sink), every archived Qwen3-8B grid configuration uses more memory than its nominal budget, including 5.179679 and 5.786124 GiB at the 5.155 and 5.762 GiB targets (0.024679 and 0.024124 GiB over, about 0.48% and 0.42% of the caps), so the charter's equal-memory comparison against grid is not cap-feasible as archived. _(iter 48)_
  - experiment **E-0021** diagnostic — Replay the grid and lock hard-cap comparators · audit ✓ pass
  - experiment **E-0023** diagnostic — Paired scoring of hard-cap grid and knapsack · audit ✓ pass
  - **C-0086 — Primary grid feasibility depends on recount** · observed: For Qwen3-8B at 16,384 tokens, grid row 344 fits the 5.155 GiB repository cap by 1,812,766 bytes and exceeds it under rotary-cache and packed-word accounting, whereas row 89 fits the 5.762 GiB cap under all four tested conventions. _(iter 61)_
    - experiment **E-0021** diagnostic — Replay the grid and lock hard-cap comparators · audit ✓ pass
  - **C-0087 — Hard-cap grid scores improve at two labels** · observed: Across the ten exact historical Qwen3-8B budget labels, selecting the lowest stored calibration divergence under a hard cap lowered the score relative to the historical band at 4.548 and 6.165 GiB and raised it at the other eight labels. _(iter 61)_
    - experiment **E-0021** diagnostic — Replay the grid and lock hard-cap comparators · audit ✓ pass
  - **C-0088 — Hard-cap baselines have unresolved ordering** · observed: For Qwen3-8B at 16,384 tokens on the locked six-task diagnostic panel of 100 paired clusters per task, the hard-cap grid minus intact knapsack equal-weight score difference was −0.33 percentage points at 5.155 GiB and +0.50 percentage points at 5.762 GiB, with both paired 97.5% marginal intervals spanning zero. _(iter 67)_
    - experiment **E-0023** diagnostic — Paired scoring of hard-cap grid and knapsack · audit ✓ pass

</details>

## C-0108 — Shared key scales and allocation ranking

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0038 (Small pool plus noise hides winners); C-0104 (Band-uniform draws lose broadly to knapsack)

```mermaid
flowchart LR
  C0108["C-0108<br/>Shared key scales and allocation ranking"]
  E0028C0108[/"E-0028 pass"/]
  C0113["C-0113<br/>Key packing reverses allocation order"]
  E0028C0113[/"E-0028 pass"/]
  C0137["C-0137<br/>Verify simulated and packed operand parity"]
  C0108 -.- E0028C0108
  C0108 --> C0113
  C0113 -.- E0028C0113
  C0113 --> C0137
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0028C0108,E0028C0113 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0108 — Shared key scales and allocation ranking** · open: It is open whether an irrelevant span sharing a key-cache quantization scale with fixed evidence can repeatedly reverse complete-answer ordering between memory-matched, intact long-context allocations of weight precision, cache settings, and key-channel pruning. _(iter 83)_
  - experiment **E-0028** poc — E-T15a: Packing-swap reversal screen for one allocation pair · audit ✓ pass
  - **C-0113 — Key packing reverses allocation order** · hypothesized: On Qwen3-8B at 16K tokens and 5.762 GiB, with the tokenized prompt held fixed, moving an extreme-key-range span into the same key quantization block as a lookup record's answer reverses the complete-answer exact-match ordering of a byte-matched 2-bit-key allocation and a 4-bit-key allocation by at least 10 percentage points on each side, because the shared per-channel range coarsens the evidence keys. _(iter 84)_
    - experiment **E-0028** poc — E-T15a: Packing-swap reversal screen for one allocation pair · audit ✓ pass
    - **C-0137 — Verify simulated and packed operand parity** · open: The byte-matched two-bit versus four-bit key-layout comparison needs an operand parity check before a scored ordering can be attributed to the shared key quantization range. _(iter 117)_

</details>

## C-0111 — Check answer completion before cap hits

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0038 (Small pool plus noise hides winners); C-0107 (Random draws ramble to token limit on KILT)

```mermaid
flowchart LR
  C0111["C-0111<br/>Check answer completion before cap hits"]
  E0029C0111[/"E-0029 pass"/]
  E0022C0111[/"E-0022 pass"/]
  C0119["C-0119<br/>No correct answers before cap hits"]
  E0029C0119[/"E-0029 pass"/]
  C0111 -.- E0029C0111
  C0111 -.- E0022C0111
  C0111 --> C0119
  C0119 -.- E0029C0119
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0029C0111,E0022C0111,E0029C0119 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0111 — Check answer completion before cap hits** · ⏸ parked: The archived retrieval outputs need a frozen-parser recount to establish whether any wrong draw-only cap hits had already produced a scorable correct answer at an earlier response boundary. _(iter 83)_
  - experiment **E-0029** diagnostic — E-T15b: Archive census of lookup splices and early-correct cap hits · audit ✓ pass
  - experiment **E-0022** discriminative — Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013) · audit ✓ pass
  - ✗ graveyard **G-0157**: E-0029 found 0 of 3178 eligible wrong cap hits scoring correct at the first newline, first sentence end or first 32 tokens, with scorer replay matching on every row. · revive if: A different frozen boundary set, or a new run with longer response caps, gives a plausible route for correct-then-overlong output.
  - **C-0119 — No correct answers before cap hits** · observed: Among 3178 eligible wrong response-cap hits across four tasks and two budgets, none scored correct at the first newline, first sentence end or first 32 tokens, although the task scorers are not monotone under shortening. _(iter 98)_
    - experiment **E-0029** diagnostic — E-T15b: Archive census of lookup splices and early-correct cap hits · audit ✓ pass

</details>

## C-0136 — Shared value errors and allocation ranking

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0039 (Error projected onto answer-discriminating directions); C-0085 (Knapsack concentrates more error on competitor directions)

```mermaid
flowchart LR
  C0136["C-0136<br/>Shared value errors and allocation ranking"]
  E0042C0136[/"E-0042 pass"/]
  E0043C0136[/"E-0043 FAIL"/]
  C0142["C-0142 ✓<br/>Current search has no per-head value screen"]
  E0042C0142[/"E-0042 pass"/]
  C0143["C-0143<br/>Per-head value bits exist but unused"]
  E0042C0143[/"E-0042 pass"/]
  C0136dead["✗ 1 dropped<br/>Joint value screen beats independent-head screen"]
  C0136 -.- E0042C0136
  C0136 -.- E0043C0136
  C0136 --> C0142
  C0142 -.- E0042C0142
  C0142 --> C0143
  C0143 -.- E0042C0143
  C0136 -.-> C0136dead
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0042C0136,E0043C0136,E0042C0142,E0042C0143 experiment
  classDef supported fill:#d9f2d9,stroke:#008300
  class C0142 supported
  classDef killed fill:#eeeeee,stroke:#999,color:#666
  class C0136dead killed
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0136 — Shared value errors and allocation ranking** · ⏸ parked: It is open whether a quantization error in a value shared by several query heads makes independent-head sensitivity assessments discard the better complete-answer configuration among equally feasible joint weight, cache and channel-pruning allocations. _(iter 117)_
  - experiment **E-0042** diagnostic — E-A: Is any per-head value screen active in the non-knapsack search? · audit ✓ pass
  - experiment **E-0043** poc — E-B: Matched-memory disagreement between independent-head and joint value screens · audit ✗ fail
  - ✗ graveyard **G-0162**: Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no per-head field. · revive if: A new or planned search method adds per-head value-cache options (for example the evaluator.py per-KV-head bits field becomes a search variable), or someone shows an existing search path that ranks value options per head.
  - **C-0141 — Joint value screen beats independent-head screen** · ⏸ parked: Among byte-matched pairs of intact joint weight, cache and pruning allocations on which an independent-head value-error screen and a joint-head value-error screen choose opposite members, the member the joint screen prefers gives higher complete-answer exact match on fresh lookup prompts, with a signed gold-versus-rival logit margin that moves in the same direction. _(iter 122)_
    - experiment **E-0043** poc — E-B: Matched-memory disagreement between independent-head and joint value screens · audit ✗ fail
    - ✗ graveyard **G-0162**: Zero active per-head value screens in the traced paths: the s0le lineage, the stage-1 and bo3 archives, second_search_new.py and baseline_search.py are all per-layer or whole-model. Archives carry no per-head field. · revive if: A new or planned search method adds per-head value-cache options (for example the evaluator.py per-KV-head bits field becomes a search variable), or someone shows an existing search path that ranks value options per head.
  - **C-0142 — Current search has no per-head value screen** · ✓ supported: No non-knapsack search run in this project applies a per-head value-error screen that excludes an admissible value-cache setting, so independent-head pricing cannot have changed any past allocation choice. _(iter 122)_
    - experiment **E-0042** diagnostic — E-A: Is any per-head value screen active in the non-knapsack search? · audit ✓ pass
    - **C-0143 — Per-head value bits exist but unused** · observed: The evaluator has code for per-KV-head value bits (added 11-30), but none of the 25483 stored bo3, rescored-pool and stage-1 archive entries uses it, and the per-head Fisher routing term is disabled in every recorded search. _(iter 127)_
      - experiment **E-0042** diagnostic — E-A: Is any per-head value screen active in the non-knapsack search? · audit ✓ pass

</details>

## C-0098 — Redundant evidence and allocation ranking

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0042 (Answer stability under shuffling explains wins); C-0068 (Synthetic code-word lookup scores a preamble token); C-0074 (Complete-answer readout of lookup edge); C-0076 (Lookup answers lack identifiable records)

```mermaid
flowchart LR
  C0098["C-0098<br/>Redundant evidence and allocation ranking"]
  E0026C0098[/"E-0026 FAIL"/]
  E0027C0098[/"E-0027 FAIL"/]
  C0102["C-0102<br/>3-bit weight base exceeds 5.155 GiB cap"]
  C0103["C-0103<br/>Low-bit weight base floors UUID retrieval"]
  E0027C0103[/"E-0027 FAIL"/]
  C0127["C-0127<br/>UUID exact-match scorer rejects fp16"]
  C0098dead["✗ 3 dropped<br/>Second copy reverses allocation ranking  Redundancy rescues all allocations equally  Apparent redundancy gain is nearest-copy recency"]
  C0098 -.- E0026C0098
  C0098 -.- E0027C0098
  C0098 --> C0102
  C0098 --> C0103
  C0103 -.- E0027C0103
  C0098 --> C0127
  C0098 -.-> C0098dead
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0026C0098,E0027C0098,E0027C0103 experiment
  classDef killed fill:#eeeeee,stroke:#999,color:#666
  class C0098dead killed
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0098 — Redundant evidence and allocation ranking** · ⏸ parked: It is open whether a second independently sufficient passage reverses the relative complete-answer accuracy of memory-matched long-context allocations across weight precision, key-value cache precision and key-channel pruning. _(iter 75)_
  - experiment **E-0026** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB? · audit ✗ fail
  - experiment **E-0027** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) · audit ✗ fail
  - **C-0099 — Second copy reverses allocation ranking** · ⏸ parked: On Qwen3-8B at 16K tokens and a 5.155 GiB cap, a cache-lean and a weight-lean allocation have opposite signs of complete-answer exact-match gap when the gold record appears once versus twice, so single-source retrieval can misrank memory-matched allocations for workloads with redundant evidence. _(iter 76)_
    - experiment **E-0026** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB? · audit ✗ fail
    - experiment **E-0027** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) · audit ✗ fail
  - **C-0100 — Redundancy rescues all allocations equally** · ⏸ parked: On Qwen3-8B at 16K tokens and 5.155 GiB, a second identical copy of the gold record shrinks the FP16-referenced gold-answer log-probability damage of the weight-lean and cache-lean allocations by the same fraction, so any exact-match ranking change under redundancy is a ceiling artifact. _(iter 76)_
    - experiment **E-0026** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB? · audit ✗ fail
    - experiment **E-0027** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) · audit ✗ fail
  - **C-0101 — Apparent redundancy gain is nearest-copy recency** · ⏸ parked: On Qwen3-8B at 16K tokens and 5.155 GiB, the exact-match accuracy of each allocation with two gold copies equals its accuracy with the gold record at the better single placement, so redundancy gains are positional recency effects rather than evidence aggregation. _(iter 76)_
    - experiment **E-0026** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking at 5.155 GiB? · audit ✗ fail
    - experiment **E-0027** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) · audit ✗ fail
  - **C-0102 — 3-bit weight base exceeds 5.155 GiB cap** · observed: For Qwen3-8B at 16,384 tokens with K and V cache at group 128 and no pruning, an all-3-bit weight configuration needs 5.289 GiB with 2-bit K/V and 5.568 GiB with 4-bit K/V, both above the 5.155 GiB cap, so at that cap the lean arms must start from 2-bit weights and raise some layers to 3-bit. _(iter 78)_
  - **C-0103 — Low-bit weight base floors UUID retrieval** · hypothesized: On Qwen3-8B at 16K tokens, memory-matched allocations that keep most weight layers at 2 bits at the 5.155 GiB cap answer fewer than 15 percent or more than 85 percent of UUID key-value lookups correctly with one gold copy, so exact-match accuracy cannot resolve a ranking interaction there. _(iter 79)_
    - experiment **E-0027** discriminative — Does a second gold copy reverse a cache-lean vs weight-lean ranking? (E-0026 redesign) · audit ✗ fail
  - **C-0127 — UUID exact-match scorer rejects fp16** · observed: In the E-0027 pilot the exact-match parser scored full-precision Qwen3-8B only 0.31 to 0.37 on 16K UUID retrieval because its verbose answers defeat the parser, and the 2-bit K/V cache-lean arm scored 0.0 in all three conditions at the 5.155 GiB cap. _(iter 116)_

</details>

## C-0093 — Reconcile shuffle experiment audit status

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0042 (Answer stability under shuffling explains wins); C-0068 (Synthetic code-word lookup scores a preamble token); C-0074 (Complete-answer readout of lookup edge)

```mermaid
flowchart LR
  C0093["C-0093<br/>Reconcile shuffle experiment audit status"]
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0093 — Reconcile shuffle experiment audit status** · open: The E-0012 shuffle-agreement experiment has a passing narrative verdict and a failing machine audit record, requiring verification of the authoritative disposition before the experiment receives formal evidentiary credit. _(iter 69)_

</details>

## C-0110 — Trace wrong-record suffixes in lookup outputs

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0055 (Payload copy corrupted after correct record); C-0106 (Random-draw json_kv failures are mostly near-miss copies)

```mermaid
flowchart LR
  C0110["C-0110<br/>Trace wrong-record suffixes in lookup outputs"]
  E0029C0110[/"E-0029 pass"/]
  E0022C0110[/"E-0022 pass"/]
  C0118["C-0118<br/>Splices make up 9% of lookup failures"]
  E0029C0118[/"E-0029 pass"/]
  C0110 -.- E0029C0110
  C0110 -.- E0022C0110
  C0110 --> C0118
  C0118 -.- E0029C0118
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0029C0110,E0022C0110,E0029C0118 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0110 — Trace wrong-record suffixes in lookup outputs** · open: Archived key-value lookup failures need an output-provenance count that identifies whether near-miss copies join a marker unique to the target record to an ending unique to an incorrect record. _(iter 83)_
  - experiment **E-0029** diagnostic — E-T15b: Archive census of lookup splices and early-correct cap hits · audit ✓ pass
  - experiment **E-0022** discriminative — Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013) · audit ✓ pass
  - **C-0118 — Splices make up 9% of lookup failures** · observed: Among 1586 eligible json_kv failures from 40 random full-budget allocations on Qwen3-8B at 16K, 143 (9.0%) combine the target record's first 8 characters with an ending unique to a different record, while the knapsack allocation had 0 such cases in its single eligible failure. _(iter 98)_
    - experiment **E-0029** diagnostic — E-T15b: Archive census of lookup splices and early-correct cap hits · audit ✓ pass

</details>

## C-0138 — Trace decisive value-cache migration

From: C-0011 (Does a knapsack-independent candidate pool contain a feasible config that beats both knapsack and grid at 5.155 / 5.762 (generator vs selector problem)?); C-0055 (Payload copy corrupted after correct record); C-0106 (Random-draw json_kv failures are mostly near-miss copies)

```mermaid
flowchart LR
  C0138["C-0138<br/>Trace decisive value-cache migration"]
  E0022C0138[/"E-0022 pass"/]
  C0138 -.- E0022C0138
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0022C0138 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0138 — Trace decisive value-cache migration** · open: A cache trace is needed to determine whether the value behind an archived near-miss lookup copy enters low-bit storage during the scored answer suffix. _(iter 117)_
  - experiment **E-0022** discriminative — Band-uniform random allocations versus the knapsack on two self-built fresh panels (redesign of E-0020, itself a redesign of E-0013) · audit ✓ pass

</details>

## C-0114 — Search-METHOD gap (efficiency): 162/200 stage-2 batches impr

```mermaid
flowchart LR
  C0114["C-0114<br/>Search-METHOD gap  efficiency : 162/200 stage-2 batches impr"]
  E0031C0114[/"E-0031 FAIL"/]
  C0120["C-0120<br/>Feasible allocation coverage improves batch yield"]
  E0031C0120[/"E-0031 FAIL"/]
  C0126["C-0126<br/>Pooled allocation coverage improves gain recovery"]
  E0034C0126[/"E-0034 FAIL"/]
  C0132["C-0132<br/>Historical score rank beats allocation coverage"]
  E0034C0132[/"E-0034 FAIL"/]
  C0133["C-0133<br/>Cap proximity recovers all archived gain"]
  E0034C0133[/"E-0034 FAIL"/]
  C0139["C-0139<br/>Batch gain at deployment caps"]
  E0040C0139[/"E-0040 pass"/]
  C0140["C-0140<br/>One-edit repair from larger cap"]
  E0041C0140[/"E-0041 pass"/]
  C0114 -.- E0031C0114
  C0114 --> C0120
  C0120 -.- E0031C0120
  C0114 --> C0126
  C0126 -.- E0034C0126
  C0126 --> C0132
  C0132 -.- E0034C0132
  C0126 --> C0133
  C0133 -.- E0034C0133
  C0114 --> C0139
  C0139 -.- E0040C0139
  C0114 --> C0140
  C0140 -.- E0041C0140
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0031C0114,E0031C0120,E0034C0126,E0034C0132,E0034C0133,E0040C0139,E0041C0140 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0114 — Search-METHOD gap (efficiency): 162/200 stage-2 batches impr** · open: Search-METHOD gap (efficiency): 162/200 stage-2 batches improved no budget and target picks came late (rounds 149-174). Find, in the literature and in the archive traces, why the current multi-budget search wastes evaluations in the joint W/KV/pruning space, and derive a search method with a stated theoretical property (e.g. convergence or regret under the hard memory constraint) that reaches the same or better metric per evaluation. Not a knapsack derivative; test against the archive search at equal evaluations. _(iter 89)_
  - experiment **E-0031** discriminative — Recovering feasible batch improvements at half cost · audit ✗ fail
  - **C-0120 — Feasible allocation coverage improves batch yield** · hypothesized: In one logged Qwen3-8B joint weight, key/value cache and pruning search, evaluating 25 proposals chosen by cap-feasible allocation coverage recovers more of the full 50-proposal batch's available calibration-score gain than the best equal-count ordering policy, including a historical nearest-neighbor score ranker. _(iter 94)_
    - experiment **E-0031** discriminative — Recovering feasible batch improvements at half cost · audit ✗ fail
  - **C-0126 — Pooled allocation coverage improves gain recovery** · hypothesized: On the logged Qwen3-8B joint compression search, evaluating 25 of each 50 proposals selected by cap-feasible allocation coverage recovers at least 10 percentage points more available calibration gain than the strongest equal-count rival across ten memory caps, both overall and in rounds 100–200, including after any single-round deletion. _(iter 100)_
    - experiment **E-0034** discriminative — Pooled recovery from half-batch compression search · audit ✗ fail
    - **C-0132 — Historical score rank beats allocation coverage** · observed: In the unaudited Qwen3-8B half-batch replay, historical nearest-neighbor score rank recovered 70.34% of full-batch calibration gain overall and 85.96% in rounds 100–200, versus 34.95% and 9.15% for allocation coverage on the same trajectory at 25 of 50 evaluations per round. _(iter 114)_
      - experiment **E-0034** discriminative — Pooled recovery from half-batch compression search · audit ✗ fail
    - **C-0133 — Cap proximity recovers all archived gain** · observed: An exploratory calculation on the unaudited Qwen3-8B half-batch replay recovered 100% of full-batch calibration gain in all 39 productive cap-round cells by choosing the 25 proposals with the least unused memory below any feasible fixed cap. _(iter 114)_
      - experiment **E-0034** discriminative — Pooled recovery from half-batch compression search · audit ✗ fail
  - **C-0139 — Batch gain at deployment caps** · hypothesized: Greedy selection by joint forecast improvement at hard deployment caps recovers late feasible calibration targets with fewer complete evaluations than equal-count singleton, byte-only, or resource-axis selection on fixed joint compression proposal streams. _(iter 119)_
    - experiment **E-0040** poc — Batch gain at deployment caps · audit ✓ pass
  - **C-0140 — One-edit repair from larger cap** · hypothesized: A one-setting feasible repair of the previously measured incumbent at the next larger memory cap produces more tight-cap calibration improvements than an exact-byte-matched one-setting mutation of the tight-cap incumbent. _(iter 119)_
    - experiment **E-0041** poc — One-edit repair from the next larger cap · audit ✓ pass

</details>

## C-0115 — Search-METRIC gap (decision level): every fidelity-to-FP16 r

```mermaid
flowchart LR
  C0115["C-0115<br/>Search-METRIC gap  decision level : every fidelity-to-FP16 r"]
  C0121["C-0121<br/>Passage-order evidence predicts allocation rank"]
  E0032C0121[/"E-0032 pass"/]
  C0115 --> C0121
  C0121 -.- E0032C0121
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0032C0121 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0115 — Search-METRIC gap (decision level): every fidelity-to-FP16 r** · open: Search-METRIC gap (decision level): every fidelity-to-FP16 reading on prose ranks the knapsack below s0le although the knapsack wins, and errors are decision errors in answer identity (R17, ICL 38 vs 5). Find whether a benchmark-free metric derived from a theory of how quantization error changes discrete decisions (not J, not a graveyard item) ranks intact configurations as the verdict does; calibration only on non-verdict data. _(iter 89)_
  - **C-0121 — Passage-order evidence predicts allocation rank** · hypothesized: Among intact memory-feasible Qwen3-8B allocations in the historical four-budget panel, a counterbalanced passage-order score under long-context cache use ranks benchmark decisions better than prose Jensen–Shannon divergence from FP16 and improves ranking on copying and question-answering tasks. _(iter 95)_
    - experiment **E-0032** discriminative — Long-context passage-order ranking against measured prose divergence · audit ✓ pass

</details>

## C-0116 — Pruning-axis coupling gap: ThinK channel pruning and K/V qua

```mermaid
flowchart LR
  C0116["C-0116<br/>Pruning-axis coupling gap: ThinK channel pruning and K/V qua"]
  C0123["C-0123<br/>Pruning deletes rotated K-quantization noise"]
  E0036C0123[/"E-0036 pass"/]
  C0125["C-0125<br/>No pruning-quantization coupling at tested settings"]
  E0037C0125[/"E-0037 pass"/]
  C0116dead["✗ 1 dropped<br/>Transferred query moments beat prompt-tail mask"]
  C0116 --> C0123
  C0123 -.- E0036C0123
  C0116 --> C0125
  C0125 -.- E0037C0125
  C0116 -.-> C0116dead
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0036C0123,E0037C0125 experiment
  classDef killed fill:#eeeeee,stroke:#999,color:#666
  class C0116dead killed
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0116 — Pruning-axis coupling gap: ThinK channel pruning and K/V qua** · open: Pruning-axis coupling gap: ThinK channel pruning and K/V quantization both perturb attention logits; find (literature + measurement) a theory of how they compound per layer and whether a search metric or search move that respects this coupling changes which configurations win at equal memory (no loss additivity or decomposition analysis, charter §3). The axis is in the charter but no thread studies it. _(iter 89)_
  - **C-0123 — Pruning deletes rotated K-quantization noise** · hypothesized: In the deployed ThinK+KIVI fake-quant path (mask, Hadamard-rotate, per-channel quantize, un-rotate, mask), the second mask deletes the rotated quantization noise on pruned key channels, so at 2-bit keys a frozen moderate prune depth lowers decode-time attention-output error, while at 4-bit keys it does not and with the final mask disabled the 2-bit gain disappears. _(iter 96)_
    - experiment **E-0036** discriminative — Final-mask noise deletion as an allocation choice (C-0123) · audit ✓ pass
  - **C-0124 — Transferred query moments beat prompt-tail mask** · ✗ killed: A ThinK channel mask built from per-layer query second moments pooled on other documents (combined with the new document's key moments) gives lower held-out decode-time attention-output error than the mask fitted on the last 32 prompt queries at the same prune depth, so prompt-tail pricing used by J and the knapsack's sensitivities hides a pruning cost. _(iter 96)_
    - experiment **E-0037** discriminative — Transferred query moments versus the same document's full-prompt mask (C-0124) · audit ✓ pass
    - ✗ graveyard **G-0158**: E-0037 (audited) found the same-document full-prompt mask error over transferred-mask error at 64 pruned channels and 2-bit keys to be 0.998 (95% CI 0.983-1.015) on 8 held-out gov_report documents at 8K context with 64 continuation queries, below the 1.03 kill threshold, and no layer changed its chosen option under the common byte cap. · revive if: A measurement at long decode horizons (queries at least 1,000 tokens past the prompt), at 32K-128K context, or with cross-task donor prompts shows the full-prompt-over-transferred error ratio at least 1.08 on held-out documents.
    - ✗ graveyard **G-0159**: killed at iter 115 by both voters: E-0037 refuted the transferred-query-mask idea (C-0124); wait for the running E-0036 probe of whether ThinK pruning deletes 2-bit key quantization noise (C-0123), then close this pruning-coupling thread if it also misses. · revive if: –
    - **C-0129 — Full-prompt and transferred ThinK masks equally accurate** · observed: In the ThinK plus rotated KIVI key cache of Qwen3-8B (s0le 5.155 weights, 8K gov_report prompts, 64 continuation queries), key-channel masks built from the same document's full-prompt queries and from other documents' pooled queries overlap in only 75-90 percent of pruned channels (median Jaccard) yet give continuation attention-output errors within about 2 percent of each other (median-over-layers ratios 0.986-1.017 at 2-4 bit keys and 16-64 pruned channels). _(iter 115)_
      - experiment **E-0037** discriminative — Transferred query moments versus the same document's full-prompt mask (C-0124) · audit ✓ pass
    - **C-0130 — 2-bit keys never chosen under 3-bit cap** · observed: When per-layer key bit width (2, 3 or 4) and ThinK prune depth (16-64 channels) are chosen per layer on gov_report documents 0-7 to minimise continuation attention-output error under a cap equal to the bytes of the 3-bit unpruned key cache, Qwen3-8B chooses 3-bit keys with 16 pruned channels in 13 layers and 4-bit keys with 32 pruned channels in 23 layers (all of layers 17-34), and no layer chooses a 2-bit option, for every mask source. _(iter 115)_
      - experiment **E-0037** discriminative — Transferred query moments versus the same document's full-prompt mask (C-0124) · audit ✓ pass
    - **C-0131 — Window ThinK mask worse at shallow depths** · observed: In E-0037 on Qwen3-8B at 8K gov_report context, the ThinK mask fitted on the last 32 prompt queries gives about 4 percent higher continuation attention-output error than masks from the full prompt or from transferred query moments at shallow prune depths (window over full 1.040 at 3-bit keys with 16 pruned channels and 4-bit keys with 16 pruned channels; 4.3 percent higher capped error at the chosen options), but not at 64 pruned channels (0.967-0.989), with the window arm scored in bf16 and the others in fp32. _(iter 115)_
      - experiment **E-0037** discriminative — Transferred query moments versus the same document's full-prompt mask (C-0124) · audit ✓ pass
  - **C-0125 — No pruning-quantization coupling at tested settings** · hypothesized: In the deployed ThinK+KIVI path on Qwen3-8B at 8K context with 2-4 bit keys, key-channel pruning and K quantization contribute independent attention-output error and the prompt-tail mask is near-optimal for later queries, so no coupling-aware search metric or move would change which equal-memory configurations win. _(iter 96)_
    - experiment **E-0037** discriminative — Transferred query moments versus the same document's full-prompt mask (C-0124) · audit ✓ pass

</details>

## C-0117 — Length-transfer gap: the procedure must hold for every lengt

```mermaid
flowchart LR
  C0117["C-0117<br/>Length-transfer gap: the procedure must hold for every lengt"]
  C0122["C-0122<br/>Skipped positions improve length-transfer ranking"]
  E0033C0122[/"E-0033 FAIL"/]
  E0035C0122[/"E-0035 not run"/]
  C0117 --> C0122
  C0122 -.- E0033C0122
  C0122 -.- E0035C0122
  classDef experiment fill:#e3eefc,stroke:#2a78d6
  class E0033C0122,E0035C0122 experiment
```

<details><summary>Full statements, experiments and graveyard</summary>

- **C-0117 — Length-transfer gap: the procedure must hold for every lengt** · open: Length-transfer gap: the procedure must hold for every length (1K-1M); Llama's lead grows 16K->64K, Qwen3 loses recall at 32K and every 128K pick overspent. Find whether a search metric measured at a short length predicts the configuration ranking at longer lengths, and derive from theory what must be measured so one procedure transfers across lengths. _(iter 89)_
  - **C-0122 — Skipped positions improve length-transfer ranking** · hypothesized: For a frozen byte-matched pool of eight Qwen3-8B joint compression allocations at 5.762 GiB, calibrating with skipped rotary positions improves agreement with the dense 24,576-token synthetic retrieval ranking and improves the selected allocation's exact-match accuracy relative to ordinary short calibration. _(iter 97)_
    - experiment **E-0033** poc — Skipped-position calibration versus ordinary short calibration · audit ✗ fail
    - experiment **E-0035** poc — Skipped-position calibration transfer · not run yet

</details>

## Other findings (not under a problem)

- **C-0001 — Enlarged Qwen3-8B 16K verdict, knapsack minus s0le (8-family macro, paired 95% CI): 4.548 -1.31 [-2.62,+0.04]; 5.155 +0.87 [+0.11,+1.60]; 5.357 -0.74 [-1.40,-0.07]; 5.762 +1.06 [+0.38,+1.75].** · observed: Enlarged Qwen3-8B 16K verdict, knapsack minus s0le (8-family macro, paired 95% CI): 4.548 -1.31 [-2.62,+0.04]; 5.155 +0.87 [+0.11,+1.60]; 5.357 -0.74 [-1.40,-0.07]; 5.762 +1.06 [+0.38,+1.75]. _(iter 0)_
  - **C-0014 — What effects can the prospective joint verdict resolve against both baselines given eligible fresh items and contrast-specific paired variance?** · open: What effects can the prospective joint verdict resolve against both baselines given eligible fresh items and contrast-specific paired variance? _(iter 1)_
    - experiment **E-0001** diagnostic — E-TBD: Fresh-item inventory, historical replay audit and joint §7 operating characteristic · not run yet
    - **C-0022 — Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or LongBench-16K task has zero eligible fresh clusters after deduplication by normalized query and source-text hash across all prior verdict, diagnostic and calibration manifests (including LongBench-E).** · ⏸ parked: Fresh-item scarcity limits the prospective joint verdict: at least one required HELMET or LongBench-16K task has zero eligible fresh clusters after deduplication by normalized query and source-text hash across all prior verdict, diagnostic and calibration manifests (including LongBench-E). _(iter 2)_
      - experiment **E-0001** diagnostic — E-TBD: Fresh-item inventory, historical replay audit and joint §7 operating characteristic · not run yet
    - **C-0023 — Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25.** · hypothesized: Paired variance and dependence limit the joint verdict: with full fresh coverage, the margin over the stronger baseline at both targets needed for 80% joint section-7 power (delta80) exceeds 1.3 macro points or is censored above 3.0, or the probability of at least one significant non-target loss when the pick ties the stronger baseline exceeds 0.25. _(iter 2)_
      - experiment **E-0001** diagnostic — E-TBD: Fresh-item inventory, historical replay audit and joint §7 operating characteristic · not run yet
    - **C-0029 — Inferred demonstrations hide fresh clusters** · hypothesized: An inferred demonstration exposure incorrectly excludes at least one genuinely fresh cluster from a provisionally exhausted task. _(iter 3)_
    - **C-0031 — Repeated queries narrow archived intervals** · ✗ refuted: Dependence among repeated queries makes the archived confidence interval for the knapsack advantage over the prose-search pick too narrow at 5.155 GiB. _(iter 3)_
      - experiment **E-0004** Discriminative diagnostic. — Jointly resampling repeated evaluation questions · audit ✓ pass
      - ✗ graveyard **G-0148**: Audited experiment E-0004 resampled all rows of each underlying question together (3 seeds x 10,000 replicates) and the lower 95% bound stayed positive at 5.155 GiB (+0.054 macro points, simulation bounds +0.045 to +0.066) and 5.762 GiB (+0.392), with question clustering changing variance by only about 8% at the target budgets. · revive if: Stored HELMET source identifiers reveal substantial question merges missed by the reconstructed prompt-hash map (enough to raise the 5.155 GiB query/row variance ratio above about 1.3), or a new verdict panel contains many repeated questions or prompt variants per query.
      - **C-0080 — Question clustering barely widens archived intervals** · observed: On the archived Qwen3-8B 16K knapsack-minus-s0le 8-family macro, resampling all rows of an underlying question together changes the bootstrap variance by a factor of only 1.05, 1.08, 1.20 and 0.99 at 4.548, 5.155, 5.357 and 5.762 GiB relative to independent row resampling, because repeated questions exist only in msmarco rerank (41 queries x 3 variants), kilt_popqa (66 of 134 queries duplicated) and 143 TREC / 5 triviaqa questions shared across benchmarks. _(iter 55)_
        - experiment **E-0004** Discriminative diagnostic. — Jointly resampling repeated evaluation questions · audit ✓ pass
      - **C-0081 — 5.155 GiB knapsack edge rests on three families** · observed: In the archived Qwen3-8B 16K verdict, the knapsack-minus-s0le 8-family macro advantage at 5.155 GiB (+0.87 points) loses its positive query-clustered 95% lower bound when any one of the RAG, ICL or single-document-QA families is dropped (lower bounds -0.18, -0.40, -0.30), while dropping any other family leaves it positive. _(iter 55)_
        - experiment **E-0004** Discriminative diagnostic. — Jointly resampling repeated evaluation questions · audit ✓ pass
    - **C-0036 — Six-task subset reproduces eight-family contrasts** · open: On archived Qwen3-8B 16K verdict outputs, does the knapsack-minus-arm difference on a six-task macro (json_kv, kilt_nq, kilt_triviaqa, kilt_hotpotqa, banking77, clinic150) have the same sign as the eight-family macro difference at each of the 10 budgets? _(iter 4)_
      - experiment **E-0010** diagnostic — Historical panel portability and memory eligibility · audit ✓ pass
  - **C-0015 — At fixed target-budget allocations, how much does the AWQ calibration draw change verdicts and how much does it change paired differences between independent intact allocations?** · open: At fixed target-budget allocations, how much does the AWQ calibration draw change verdicts and how much does it change paired differences between independent intact allocations? _(iter 1)_
    - experiment **E-0006** discriminative — E-TBD (engine assigns id): Calibration-draw replication of the knapsack vs s0le gap · not run yet
    - **C-0032 — Calibration draw changes paired advantage** · hypothesized: Changing the activation-aware weight quantization calibration sample for otherwise fixed procedures can reverse the archived knapsack advantage over the prose-search configuration. _(iter 3)_
      - experiment **E-0006** discriminative — E-TBD (engine assigns id): Calibration-draw replication of the knapsack vs s0le gap · not run yet
  - **C-0021 — Does blinded entity-level adjudication preserve a paired RAG advantage when first-listed gold probabilities and alias-substring generation scores disagree?** · open: Does blinded entity-level adjudication preserve a paired RAG advantage when first-listed gold probabilities and alias-substring generation scores disagree? _(iter 1)_
    - **C-0027 — At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under blinded entity-level adjudication including scorer ties.** · hypothesized: At a given target budget, more knapsack generations than s0le generations assert the correct RAG entity under blinded entity-level adjudication including scorer ties. _(iter 2)_
    - **C-0028 — Alias handling or incidental substring matches produced the archived knapsack RAG advantage.** · hypothesized: Alias handling or incidental substring matches produced the archived knapsack RAG advantage. _(iter 2)_
- **C-0002 — J, TR (centred-logit MSE), D (branch-intervention), zero-drift H3 and the retokenization score all rank the knapsack below s0le at 5.155 and 5.762, where the knapsack wins; spectral S favours the knapsack only at 5.155, signed-drift H3 at both (and wrongly at 5.357).** · observed: J, TR (centred-logit MSE), D (branch-intervention), zero-drift H3 and the retokenization score all rank the knapsack below s0le at 5.155 and 5.762, where the knapsack wins; spectral S favours the knapsack only at 5.155, signed-drift H3 at both (and wrongly at 5.357). _(iter 0)_
  - **C-0016 — How do paired wins and losses against FP16 vary across tasks and budgets, and does their balance track measured within-budget fidelity concordance?** · open: How do paired wins and losses against FP16 vary across tasks and budgets, and does their balance track measured within-budget fidelity concordance? _(iter 1)_
    - **C-0034 — Key precision predicts retrieval loss** · hypothesized: Among independent intact configurations at equal memory, lower attention-key precision predicts greater loss in long-context retrieval. _(iter 3)_
      - experiment **E-0005** discriminative (0 GPU-h, CPU only) — Opposing key/weight precision audit and predictor comparison (T06) · not run yet
      - **C-0035 — Opposing key/weight precision rankings exist** · open: At each of the 5.155 and 5.762 GiB budgets, after memory matching, does the 10,520-configuration archive and does the scored knapsack-independent panel each contain at least one pair of configurations in which the configuration with higher mean key-cache bits has lower mean weight bits? _(iter 10)_
        - experiment **E-0005** discriminative (0 GPU-h, CPU only) — Opposing key/weight precision audit and predictor comparison (T06) · not run yet
- **C-0004 — No metric-free uniform sample of feasible configs has ever been verdict-scored; every verdict-scored pool (s0le, rjsd, sgap, genome, cpf, nvbed, dopt, prbf) was selected by J or a J-family / calibration-family score.** · observed: No metric-free uniform sample of feasible configs has ever been verdict-scored; every verdict-scored pool (s0le, rjsd, sgap, genome, cpf, nvbed, dopt, prbf) was selected by J or a J-family / calibration-family score. _(iter 0)_
- **C-0005 — At 5.762 both finalists have gold first-token top-1 = 1.000 on all four HELMET ICL tasks, yet 38 items are correct only for the knapsack vs 5 only for s0le at equal generated length; the knapsack has higher full-span gold log-prob on all four tasks.** · observed: At 5.762 both finalists have gold first-token top-1 = 1.000 on all four HELMET ICL tasks, yet 38 items are correct only for the knapsack vs 5 only for s0le at equal generated length; the knapsack has higher full-span gold log-prob on all four tasks. _(iter 0)_
  - **C-0013 — R17 full: under label renaming every arm's ICL errors persist as the same class (decision errors); at 5.762 s0le has +0.021 [+0.005,+0.037] more same-class persistence than the knapsack; knapsack is at FP16 level on TREC fine / banking / clinic and 11 pts above FP16 on TREC coarse, s0le is below FP16 on TREC fine (-6).** · observed: R17 full: under label renaming every arm's ICL errors persist as the same class (decision errors); at 5.762 s0le has +0.021 [+0.005,+0.037] more same-class persistence than the knapsack; knapsack is at FP16 level on TREC fine / banking / clinic and 11 pts above FP16 on TREC coarse, s0le is below FP16 on TREC fine (-6). _(iter 0)_
- **C-0007 — Label-renaming test (R17, interim, TREC coarse, 175 prompts, identity + 3 counterbalanced fixed-point-free renamings): errors persist as the same CLASS (0.15-0.25) not the same NAME (<= 0.01) for every arm; at 5.762 s0le minus knapsack same-class persistence +0.074 [+0.036,+0.114].** · observed: Label-renaming test (R17, interim, TREC coarse, 175 prompts, identity + 3 counterbalanced fixed-point-free renamings): errors persist as the same CLASS (0.15-0.25) not the same NAME (<= 0.01) for every arm; at 5.762 s0le minus knapsack same-class persistence +0.074 [+0.036,+0.114]. _(iter 0)_
- **C-0008 — TREC coarse accuracy (L40S, identity numbering): FP16 0.680, s0le 5.762 0.680, knapsack 5.762 and 5.155 0.789 -- the knapsack beats FP16 itself on this task; on TREC fine (FP16 0.599, knapsack 0.599, s0le 0.539) and Banking77 (0.910 / 0.915 / 0.900) it only matches FP16.** · observed: TREC coarse accuracy (L40S, identity numbering): FP16 0.680, s0le 5.762 0.680, knapsack 5.762 and 5.155 0.789 -- the knapsack beats FP16 itself on this task; on TREC fine (FP16 0.599, knapsack 0.599, s0le 0.539) and Banking77 (0.910 / 0.915 / 0.900) it only matches FP16. _(iter 0)_
  - **C-0020 — Does the TREC coarse accuracy gain include improved within-map class-pair ordering, or can class preference shifts account for it?** · open: Does the TREC coarse accuracy gain include improved within-map class-pair ordering, or can class preference shifts account for it? _(iter 1)_
    - experiment **E-0008** discriminative — TREC coarse six-class ordering diagnostic (C-0025) · not run yet
    - **C-0024 — A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 under each fixed label map.** · ⏸ parked: A per-pair constant class-preference offset accounts for the knapsack's TREC coarse gain over FP16 under each fixed label map. _(iter 2)_
      - experiment **E-0008** discriminative — TREC coarse six-class ordering diagnostic (C-0025) · not run yet
    - **C-0025 — Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16.** · hypothesized: Compression allocation improves within-pair question ordering (class discrimination) on TREC coarse relative to FP16. _(iter 2)_
      - experiment **E-0008** discriminative — TREC coarse six-class ordering diagnostic (C-0025) · not run yet
    - **C-0026 — The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neither a pure offset nor improved discrimination).** · hypothesized: The TREC coarse gain arises from question-dependent log-odds changes that preserve within-pair ordering (neither a pure offset nor improved discrimination). _(iter 2)_
      - experiment **E-0008** discriminative — TREC coarse six-class ordering diagnostic (C-0025) · not run yet
- **C-0009 — Stage-2 search traces: 162 / 200 (Qwen3) and 175 / 200 (Llama) batches improved no budget incumbent; the target-budget picks arrived in rounds 149-174.** · observed: Stage-2 search traces: 162 / 200 (Qwen3) and 175 / 200 (Llama) batches improved no budget incumbent; the target-budget picks arrived in rounds 149-174. _(iter 0)_
  - **C-0018 — Did late J incumbents move substantially in allocation for sub-noise improvements at the target budgets?** · ⏸ parked: Did late J incumbents move substantially in allocation for sub-noise improvements at the target budgets? _(iter 1)_
- **C-0012 — R16-H1 answer-name preference: s0le's extra ICL errors follow the label STRING rather than the class. Prediction: s0le - knapsack same-string incidence > 0 at 5.762. Falsified by: errors follow the class (same-class persistence) with no same-string excess. (Interim R17 evidence points to falsification.)** · hypothesized: R16-H1 answer-name preference: s0le's extra ICL errors follow the label STRING rather than the class. Prediction: s0le - knapsack same-string incidence > 0 at 5.762. Falsified by: errors follow the class (same-class persistence) with no same-string excess. (Interim R17 evidence points to falsification.) _(iter 0)_

## Dropped before becoming a claim

- **G-0001** CE, KL, TV, soft margin, top-1 flips, erosion powers, tail loss, confident-token restrictions, copied/key/long-range-token weighting — The historical audit counts approximately 70 reweightings. In the Nov 25 Qwen3 screen, J .781, TV and flip .750, KL .688 and excess CE .625 on 32 clear pairs || Closed. Repeat. The Nov 25–26 screens explicitly rediscovered findings 45, 75, 86 and 121b · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0002** Deployment-length loss on PG19 or government prose — Matched length selected the better config on 65% of 20 significant long-context pairs, versus 60% for 4K government prose. Gate required 75% and a 25-point improvement || Closed. Repeat. Reappeared as J16K, long-government-prose and the R6 own-span control · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0003** Corpus or document selection, including WikiText, C4, books, code, general instruction/chat, and document-level pooling — UltraChat got 0/6 swap directions on Nov 15. On the later Qwen3 pool, WikiText2 and C4 agreement minus J were −.298 and −.271. Four-source log-mean was −.144 || Closed. Repeat. Corpus selection had already failed in findings 222, 226, 233, 263 and 266 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0004** Needle, recall and key-token objectives — Historical failures 45, 134, 168 and 186. Margin shift later gained .155/.117 only on synthetic needle specifications while losing on ordinary Llama prose || Closed. Repeat. A positive result on a probe built like its judge did not transfer · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0005** Correct-path copy confidence, answer-token scoring and write/read context response — Correcting the K-cache path changed what the metric measured. Correct-path copy confidence and answer-token scoring still failed the ordering tests || Closed as metrics. The cache-path correction remains required for valid measurements · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0006** On-policy JSD — Passed 2/4 original cells || Closed. Repeat in own-text O, first-divergence tests and the R7–R8 proposals · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0007** Lens JSD, scoring intermediate representations through a readout — Passed 2/4 cells || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0008** Routing A and `ln J + A` — Routing failed both Llama cells. The combination failed on unseen Qwen2.5 || Closed. Repeat in later routing and block-error scores · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0009** Value-side fidelity Vw — Passed 2/4 cells || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0010** Retrieval-read damage D and query-conditioned Rq — Passed 0/4 cells || Closed. Earlier retrieval D differs from R12 branch-intervention D · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0011** Local write prices, value-channel energy, pruner-channel scores B and T — Both local-write formulations failed. T passed its V/K price check but was withdrawn after the broader checks and implementation audit || Closed/withdrawn. A within-attention price check could not validate a joint W/KV objective · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0012** Copy-selectivity R and log-odds Rl — 154/154 rows. Rl detected known damage in both models but failed the finals gate. On finals, J and R agreed in sign on only 20%/31% of Llama/Qwen3 cells || Closed. Disagreement with J alone gave no evidence for which score was right · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0013** Generic onset, first-content/onset confidence and prefill J — Onset explained 4/6 Llama code cells in an interim read. Generic and transfer gates failed || Closed. Repeat. Nov 14 “register departure” was withdrawn as the same idea. JPRE was later tested again as H22–H24 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0014** Prose label NLL to explain above-teacher gains — Llama 11/19 directions correct versus J 10/19, below 75%. Qwen3 5/8 versus J 2/8 || Closed. Improving one model’s count did not meet the common rule · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0015** `J + P` — Weight .3 in all eight held-out-family fits. Mean axis agreement .456 versus J .354, but mixed-config gate failed || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0016** Weight-only `J_W + P` — Axis agreement .433 versus .347. One of the two K contrasts retained the wrong sign || Closed. Repeat of the preceding combination with a restricted J · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0017** Gold-answer NLL G, three-term combinations, `combo3b` — Adding four RULER groups still selected P weight .1 and G .9. Registered three-term candidates failed || Closed. Historical experimental exception for task labels · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0018** Context-information D, code-onset NLL plus precision E, E′/E128, priced vectors PV2/PV3, vector-front selection SV — D failed its mechanism gate. E’s early lead and SV’s feasible front sizes, 360/414 measured box members, were interim or cost evidence. The record did not adopt these as shared objectives || Closed as replacements. Repeat of context-use, onset and pricing families. Preserve the distinction between a cheap front and good selections · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0019** SR copy-reading selection inside a J band — Qwen3 removed one loss, mean change +.06 [−.35,+.45]. Llama −.18 [−.62,+.25], no new win or removed loss || Closed. Repeat of copy selectivity, now tested on actual picks · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0020** C+ confident-token reading — Qwen3 .594 versus J .540, difference CI [−.011,+.115]. Failed held-out rule on both models || Closed. Repeat of confident-token restriction · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0021** JC+, J first with C+ resolving ties — Pair screen passed both models. Actual picks changed Qwen3 macro +.32 [−.11,+.72], Llama −.38 with no common adoption || Closed. Early example of a pairwise pass failing on selected configs · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0022** One-sided erosion E and JE — Correct on 3/6 swap directions at every margin threshold. Qwen3 held-out .666 versus J .552. Both-model adoption failed || Closed. Repeat in margin-shift and R10 H3 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0023** H3 additive single-module price — Pair agreement improved .14 on Qwen3 and fell .13 on Llama || Closed. Additivity is also excluded by rule · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0024** H4/H4b nested choice of J, additive Z, E or C+, then H4b-J using independently measured J marginals — H4b-J gained .096/.018 on Qwen3/Llama in the pool. Actual Qwen3 picks left 5.762 a −1.42 loss and introduced a −1.43 loss at 5.964 || Closed. Repeat. Substituting own marginals did not repair selection · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0025** H5 J at 16K — Pair gains +.038/+ .040, both intervals crossed zero || Closed. Repeat of the October matched-length test · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0026** H6 J16K with C+ tiebreak — Pool passed both models, +.103/+.045. Picks kept a −1.13 loss at 5.762 and created a −1.06 loss at 5.964 || Closed. Repeat of JC+ with longer prose · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0027** H7 local A/T readings — Qwen3 A +.118, Llama −.117. RAG and single-document QA harmed || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0028** H8 propagated attention-output error — Agreement .699/.664 versus .552/.574. Llama RAG fell 1.00→.89 and single-document QA .82→.64 || Closed by family-harm rule. Repeat as AOE · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0029** H9 propagated layer error Ld — Gains +.052/+.067. Llama RAG harm failed the rule || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0030** H10 propagated attention error at 16K — +.141 Qwen3, +.022 Llama with CI [−.049,+.090] and family harm || Closed. Repeat of H8 at length · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0031** H11 attention error first, J inside its tie — +.169/+.067, but Llama single-document QA .90→.70 || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0032** H12 J first, attention error inside its tie — Pool gains +.116/+.071. Actual picks retained the 5.762 loss, introduced a 5.964 loss and removed a Llama win || Closed. Repeat of H11 with order reversed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0033** H13 propagated readings on six Qwen3 directions at 4K — J 0/6, La 1/6, Ld 0/6, additive Z 3/6 || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0034** H14 same directions at 16K — J 0/6, La 1/6, Ld 2/6 || Closed. Repeat of H13 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0035** H15 dispersion of propagated error — Post-hoc 5/6 on swaps. Held-out Llama La difference CI [−.224,−.040], Ld harmed families || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0036** H16 propagated-error dispersion on Llama code — La dispersion alone got 4/4 Llama contrasts. Combined log J and dispersion got 0/6 Qwen3 and 0/4 Llama || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0037** H17 nested per-model choice including propagated readings — Gains +.121 Qwen3, +.018 Llama [−.013,+.045] || Closed. Repeat of H4 with more readings · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0038** H18/H19 fitted prices, followed by A1 calibrated pricing — H19 Qwen3 .552→.568, CI [−.042,+.073]. Llama .574→.650 but RAG 1.00→.78. A1 improved pooled Qwen3 ordering .493→.631 without meeting its full gate || Closed. Repeat of fitted price corrections · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0039** H21 cancellation score using true J and additive Z — Qwen3 .670 versus .552, Llama .417 versus .574 || Closed. Cancellation did not explain the cross-model standing · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0040** H22 JPRE, prefill-only reading — Qwen3 .634 versus .552, Llama .565 versus .574 || Closed. Repeat of Nov 12 prefill/onset · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0041** H23 JPRE on the Qwen3 shortlist — 5.155 reached −.77 [−1.79,+.30] versus knapsack. 5.762 retained a −1.53 loss || Closed. Repeat of H22 on actual picks · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0042** H24 JPRE across all budgets — Llama losses −5.27, −7.19, −7.76 at 4.347, 4.527, 4.706. New Qwen3 loss −1.40 at 5.964 || Closed. Repeat. This series motivated the rule against repeatedly reopening a failed family · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0043** First-answer-token axis price and flip model — Flip-model Spearman .18/.14 versus required .34/.45 for Qwen3/Llama || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0044** SQ, SQ+J, first-content SQ_cd, decision-state v1/v2 on generated QA, summary and code — Llama SQ_cd .717 versus J .574. On Qwen3 PG19 first-token SQ .52–.54 and first-content SQ .48–.59. Frontier and both-model tests failed || Closed. Repeat across token choice, corpus and generated task · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0045** A, continuous answer-span JSD on teacher-written decisions — Held-out Qwen3 basin pairs .692 versus J .727, CI of difference [−.11,+.04] || Closed. Price-map agreement on seen configs did not transfer · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0046** Decisive-row erosion E, lexicographic LEX, standardized `C_E` — Held-out Qwen3 J .327, LEX .269, C_E .404. Llama J .825, C_E .737. On 21 axis-alone cells, J ranked damage better than decisive erosion on both models || Closed. Repeat across five tests including depth prior and per-GiB prediction. The original baseline correlation remains descriptive · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0047** Bayes greedy-action regret R — Llama clear-pair order .958 versus J .949 and flip .949, 118 pairs. Memory-adjusted Spearman −.628 versus J −.678 || Closed. Repeat in subsequent decision-margin proposals · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0048** Margin shift — On 32 clear Qwen3 pairs, .812 versus J .781. Broader equal-memory follow-up gave differences −.079 Qwen3, −.309 Llama || Closed. The pooled correlation was confounded by memory · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0049** Margin crossing C, Bayes risk, estimated noise — Clear-pair order .781/.781/.594 versus J .781. None met the corrected gate || Closed. Repeat of margin/noise family · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0050** Mean root JSD — Held-out Qwen2.5 +.029 [.007,.049]. Full Qwen3 50×200 search produced median −.58 versus knapsack, Wilcoxon .232, HV .935 versus .970, and worse than `s0le` at 6/9 changed budgets || Closed. Pool improvement failed end to end. Excluded as a J variant · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0051** Temporal survival, end-window J, growth slope — Agreement minus J on Qwen2.5/Llama/Qwen3 respectively: survival +.043/−.098/−.150, end −.002/−.211/−.004, slope −.422/−.821/−.266 || Closed. None passed the six-reading screen · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0052** Worst document, geometric document mean, document dispersion — Same model order: −.082/+.048/−.058, .000/−.008/+.002, and −1.127/−.957/−.344 in the logged agreement statistic || Closed. Repeat of findings 75/86 and document-selection studies · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0053** Context-response R from replacing the oldest half of the prompt — Difference from J −.281 Qwen3, −.823 Llama, −.252 Qwen2.5. Cost 49/41/31 seconds per config || Closed. Repeat of earlier context-response work, later revisited as CRF and M · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0054** Sixteen-reading screen including reverse KL, entropy gap, centred-logit cosine, norm ratio, top-10 overlap, tempered JSD, source and length controls — No Bonferroni pass. Reverse KL +.040 [−.014,+.075] on held-out Qwen2.5. Qwen3 cosine −.169. Temperature 2 hurt Llama by .073 || Closed. Reverse KL and root J had small point gains. Repeated source/length arms are identified above · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0055** Learned stack over 15 readings plus memory — Held-out differences from raw J +.019 Qwen2.5, +.132 Qwen3, +.023 Llama, all wide intervals spanning zero || Closed. First cross-validation implementation scored paired configs in different folds and was discarded · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0056** On-policy O on the model’s own greedy text — Initial endpoint 0.50 agreement, equal to J. Pool agreement minus J −.287 Qwen3 RULER, −.380 Qwen3 LBE, −.370 Llama RULER || Closed. Repeat of Nov 8 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0057** FD, first divergence from teacher text — Initial 8/10 endpoint signs. Pool differences −.317/−.237/−.716 on the same three judges. Log FD and argmax-flip controls also failed || Closed. The endpoint-only result did not replicate · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0058** Answer flips, text similarity and J+similarity — 76 Qwen3 configs, 1,200 items each. RULER agreement .221/.422 versus J .428. Fitted combination gain +.027 [−.582,+.612]. About 150× J’s cost || Closed. Repeat via exact disagreement/McNemar in R7, sequence reverse KL and normalized edit distance in R8 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0059** Sample-surprisal gap S, reverse KL plus entropy gap — Re-ranked 354 configs. Final Qwen3 median −.14 versus knapsack, p=.557, HV .951 versus .970, 4 up/5 down/1 same versus `s0le` || Closed. Re-ranking failed, so the prepared full S search did not earn a run · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0060** PRISM feature-geometry bound, shape, scale and trace similarity — Bound minus J −.246 Qwen3 RULER, −.274 Qwen3 LBE, −.032 Llama, −.075 Qwen2.5. Scale-free trace gains had intervals spanning zero || Closed. Repeat when representation geometry was proposed again in R3 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0061** Cross-model learned predictor — Held-out-model difference from J −.054 Qwen3, +.018 Llama, +.129 Qwen2.5. All intervals crossed zero || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0062** Task-average and Group-DRO — Task-average gain +.143 when training and test shared configs, +.022 when both family and configs were held out. Group-DRO −.029 in the first comparison || Closed. Repeat when RAW1 proposed group-max · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0063** Task-state fidelity TSF, last-prompt-state linear CKA — 6/10 significant MAD pairs. Verdict 41/64=.64, late-third .58, J 46/64=.72 || Closed. Repeat of representation fidelity. The initial MAD advantage did not transfer · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0064** Counterfactual-response fidelity CRF — Significant MAD pairs 5/10, needed 8, J 7/10. Interim verdict 33/54=.61 versus J .76. Across configs its correlation with ln J was .98–.99 || Closed. Repeat of context-response R. The score identified the higher-precision side even when the task preferred the other side · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0065** KVR, synthetic key/value retrieval — Verdict macro 37/64=.58 versus J .72. Recall .58 versus J .60, required .70 || Closed. Repeat of synthetic retrieval probes · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0066** J+KVR — Macro 42/64=.66 versus J .72. Recall .76 versus .60, offset by ICL and few-shot losses || Closed. Verdict-informed and a J combination · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0067** CPF, JSD at code line starts — Screen 47/64 versus J 46/64, Code .64 versus .51. Qwen3 search measured 10,520 configs, changed all 10 picks, produced 0 wins/3 losses versus knapsack. Target losses −2.10/−1.24 || Closed. Reclassified as a J variant Nov 30. No Llama search after Qwen3 failed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0068** J+CPF — Macro 49/64=.77. Code .57, below required .61 || Closed. Higher pooled accuracy missed the metric’s purpose · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0069** AOE, MOE and late-third attention error — Macro .66/.62/.64 versus J .72. AOE got the two target directions right || Closed. Repeat of H8–H16. Target-specific success did not generalize · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0070** J+AOE — 43/64=.67 versus J .72, despite correct target directions || Closed. Repeat of J plus propagated attention error · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0071** Empirical-Bayes multi-proxy score — Best reported LOO SSE 158.9 versus zero-model 155.2. Verdict 36/64=.56 versus J .72 || Closed. Repeat of learned proxy combinations · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0072** Minimax over five proxies or J/AOE — MAX5 45/64=.70, Code .40 versus J .51. MAXJA .62 || Closed. Repeat of worst-group aggregation. Registration failed to save before the read · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0073** AFR, top-key routing flips — AFR16K 31/64=.48, AFR4K .58, J .72. Real growth of flip rate with length did not predict which config won || Closed. Repeat of the routing and decisive-row families · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0074** Synthetic many-shot aggregation/margin — FP16 accuracy .680→1.000 from 1K→16K. At 5.155, `s0le` reached .996 versus knapsack .984, opposite the proposed explanation of the real deficit || Closed for the target. Repeat in RAW1’s decision-margin proposal · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0075** Fisher-aligned calibration, transfer within a verdict-like task type — Held-out ICL .52 versus J .59, RAG .52 versus .53, Summ .75 versus .86, Code .73 versus .46. Pooled .56 versus .55, required ≥.70 and ≥J+.10 || Closed before calibration. Permission applied to disjoint datasets, and the prerequisite failed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0076** TAIL95, TAIL99, XT95, XT99 attention distortion — On 71 eligible contrasts, .56/.54/.56/.48 versus AOE .65 and J .70. Tail/mean error ratio 5.64 || Closed. Repeat of tail and block-error metrics. Heavy tails existed but did not order configurations · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0077** ISO/DAT MLP tangent preservation — All 16 variant×seed×budget contrasts had the unfavorable direction. Locally 0/16 documents favored the hybrid. DAT clusters and production-path precision also prevented a positive claim || Closed. Used forbidden hybrid contrasts. Repeat of local internal fidelity · revive if: never (PI rule: knapsack is a baseline only)
- **G-0078** Semantic rule induction and C1 binding sensor — Valid teacher 1.000 versus majority .250. Hybrid score worsened +.053/+.017. Fresh-seed C1 got 5.155 right and 5.762 wrong on both seeds, +.013/+.024 at the latter || Closed. Distinguish instrument validity from transfer. Initial test used forbidden hybrids · revive if: never (PI rule: knapsack is a baseline only)
- **G-0079** C2 symbolic score on queries opposing the demonstration majority — Fresh seeds got both target pairs right. Panel 12/19 versus J 16/19, metric-selected arms 6/10 versus J 10/10, required 17/19 || Closed. Explaining the two knapsack wins failed to identify generally better picks · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0080** S1 exact even-part SwiGLU error — MLP hybrid versus `s0le` .497/.492 and .464/.396. Odd-part control ordered them identically || Closed. Repeat of ISO tangent. Forbidden hybrid judge · revive if: never (PI rule: knapsack is a baseline only)
- **G-0081** S2 RoPE distance-variance of attention-logit error — Attention hybrid versus `s0le` .176/.364 and .110/.125. Required a reversal at 5.762. Uniform-distance control gave the same direction || Closed. Forbidden hybrid judge · revive if: never (PI rule: knapsack is a baseline only)
- **G-0082** R6 crossed-context assignment M, plus Dmean and own-span control — Coverage 40/40, FP16 design gate .797. Equal-budget concordance M .462, Dmean .456, J .561. M fell to .18 at 5.762. Own-span control .617 with losses at two budgets || Closed. Repeat of context response with a different estimator. Quantized models could score above FP16 while own-span log probability deteriorated · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0083** R10 EVR, expected retrieval flips — Cross-review corrected the shared-winner probability, 1/3 versus 1/4 in the three-key check. The claimed 4×/256× scaling was withdrawn. A retrieval coordinate omits value and MLP damage || Theory only, withdrawn in its original form. Repeat of retrieval-flip pricing. Reviewer forecasts are not measurements · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0084** R10 spectral S, repeated centred-logit error direction — Four-budget concordance .52/.62/.65/.68, mean .616. Trace control equaled or exceeded S at both targets || Closed recurrence claim. Spectral structure added no advantage over the registered control · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0085** R10 TR, total centred-logit squared error — .72/.62/.82/.73, mean .722 versus J .561. Missed the no-harm gate at 5.357 by .06. Lowest-TR panel arms were −.48/−1.07 versus knapsack at the two loss budgets || Descriptive. TR correctly reversed J on 14/16 and 8/10 target-budget disagreements, but missed its selection objective. R13 favored prospective testing, while the project closed the claimed mechanism. Its classification under the no-J-variant rule remains unsettled · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0086** R10 H3 margin erosion, with and without fitted drift — Confident-token zero-drift .68/.56/1.00/.45, fitted-drift .56/.49/.53/.95. Neither met the joint target/protected-budget rule || Closed. Repeat of margin, erosion and confidence scores · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0087** H1 margin-quartile controls — Unweighted top-two squared error mean .558 versus full-vocabulary TR .722. J-like weighting reached only .05 at 5.762. Q3 was selected from six post-hoc splits || Descriptive. Repeat of the Nov 15 confidence-bin diagnosis. The registered hybrid test subsequently falsified the proposed explanation · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0088** R12 direct-path error energy DPE + QK noise — Review found double-counted MLP scaling, 64 versus 4 in a scalar check, and unmodeled attention mixtures, correlations and coordinate changes || Withdrawn before running. Forecasts in the review are not empirical outcomes · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0089** R12 branch-intervention D, variance of centred-logit error under attention/MLP gates — Concordance D_zero .92/.33/.41/.27 (mean .484), D_mean .88/.26/.47/.18 (.447) vs J .60/.31/.88/.45; below intact TR (.722) at both targets || Closed (12-02 04:4x). Superseded text follows: No result in the supplied record. The four numerical values in §419 are predictions. The hybrid-based rationale cannot validate it · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0090** R14 NL, self-noise nonlinearity index (Claude) — Review: not 1 for linear maps under per-module-variance noise (2.5 in a one-weight example); amplitude-dependent; KV dither is not an independent copy; its selector prediction infeasible on the existing pool || Closed before running · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0091** R15 attainable-headroom measurement: archive witness test (Codex) / space GPD extrapolation (Claude) — GPD withdrawn (formula + resolution). Archive test valid but forecast ~1 % prevalence, ~300 A100-h || Not run (cost vs. expected null). No metric-free uniform sample was ever verdict-scored · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0092** R14 retokenization next-byte robustness (Codex) — Joint next-byte correctness knapsack - s0le -0.13 / -0.06 pp at 5.155 / 5.762 (predicted >= +1.0 at both); ~3 % of tokens re-split || Closed (falsified) · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0093** Stage 2, surrogate-guided product search over loss, attention bits, MLP bits and effective KV bits — 50×200, approximately 10,000 new evaluations plus seeds. Typical recorded cost 31–48 GPU-h/model. Verified `s0le` is the feasible archive J minimum 10/10 || Default. Re-proposing separate stage-2 part-cost axes repeated the existing 4-D design · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0094** One-time reference-set GP — Approximately 24 reference configs. Llama 16K differences −31.5 at 4.17, −2.3 at 4.71, −1.3 at 5.07, zero improvements || Closed. Range-wide fit extrapolated into the wrong within-budget trade · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0095** Union/pooled selection, inserting MCKP or 4-bit-reference candidates, six- versus thirteen-task choice — Objective ≤ better individual search in 84/94 budgets for the union. Candidate pool included the comparator’s own answer || Withdrawn, forbidden. Repeat of attempts to add knapsack candidates · revive if: never (PI rule: knapsack is a baseline only)
- **G-0096** Transferred GP selector — Qwen 64K improved at 3/9 budgets, below two-thirds gate || Closed. Repeat of reference-set selection with transfer · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0097** Gated switch to transferred GP — Llama 64K improved in 5/10, required 7. Qwen 4/9, required 6 || Closed. Repeat · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0098** Transferred GP as an extra selectable candidate — Real 16K/32K test failed adoption after offline switch failed || Closed. Repeat · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0099** Combining objective and benchmark seed in the decision — At least as good as seed alone in 4/8 cells, needed 6 || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0100** Learned task weights for benchmark-seed choice — Leave-one-cell-out weighting matched or beat seed mean in 3/8 cells, 71 discordant pairs correct only for weighting versus 101 only for plain mean || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0101** Split K/V/K-kept/V-kept into separate stage-1 searches — Original D3 equal-memory tests found no common mispriced exchange. Four searches would cost about four times one KV search. November revisits did not establish the required common benefit || Closed as default. Repeat across Oct 24, Nov 6–7 and later reach discussions · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0102** H2 development-split selector — Qwen3 +.33 [−.04,+.74], Llama −.18 || Closed. Repeat in R7’s development-family tiebreak · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0103** H20 enforcing gate/up bit order — At 5.155/5.762 losses −1.66/−1.62 versus knapsack. At 4.548, −4.17 versus S0 || Closed. A global projection ordering harmed the lowest budget · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0104** Archive nearest-neighbor reach, basin clustering and local memory-neutral moves — 53 basin representatives. Among 46 local moves, Llama 4.347 moves lost 4.5–6.7 points. Similar allocations already existed at Qwen3 5.155 || Descriptive. Targeting knapsack allocation to construct or choose diagnostic configs is now forbidden · revive if: never (PI rule: knapsack is a baseline only)
- **G-0105** Select with a 21-cell axis-alone benchmark damage map — Qwen3 .672 versus J .344. Llama .290 versus .812. Linear severity extrapolation failed catastrophically on Llama || Closed. Repeat of axis-priced selection. Noise-power rescaling was separately registered · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0106** Rashomon R1, use the prior to choose within J’s uncertainty band — Qwen3 1 win/2 losses, median −.09, p=.84. Llama median +.17, p=.375 || Closed. Repeat of tie-band re-ranking · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0107** Rashomon R2, add W/KV split sweep — Identical to R1 on Qwen3. Llama median +.37, p=.375, one loss at 5.783 || Closed. Repeat of split-aware tiebreaking · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0108** `jrsel`, additive benchmark-prior price applied at selection — Qwen3 median +.25 versus knapsack, p=.625. Llama gained at 4.347 but lost at other budgets || Closed as improvement. Repeat of fitted and axis-alone price selectors · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0109** D-optimal calibration design and stationary part-RBF selector — Qwen3 74-config fit improved pair order .733→.900. Eight unseen picks averaged −.23 against a predicted +1.24 on RULER. Final verdict p=.922, median −.09, HV .970 || Closed. Repeat of GP selection. Earlier .928 HV came from an incomplete budget set · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0110** One-stage EvoPress-style genome/MAP-Elites search outside stage-1 product — 10,476 evaluations, 9/10 picks changed. Worse J at 8/10 budgets than product search. Verdict median −.54 versus knapsack, p=.049, HV .913 versus .970. Below `s0le` at 8/9 changed budgets || Closed. Direct equal-cost counterexample to “opening the space fixes the two losses” · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0111** Multifiedelity/partial-document search — Four versus sixteen documents agreed .950/.874/.954 on Qwen2.5/Qwen3/Llama, missing .90 on Qwen3. Two-document probe stopped before running || Forbidden. Repeat as Nov 30 idea 5 and R9 sequential survivor evaluation · revive if: never (PI rule: knapsack is a baseline only)
- **G-0112** MAD/MAD-AL, acquire maximally separated configs with tied J — Qwen3 4/22 significant pairs, needed 11. Learned MAD .60 versus pool-only .63. Mean absolute macro gap 1.10 versus 1.08 random. Llama replication 5/25, needed 12 || Closed. Maximizing part disagreement did not enlarge the measured task difference · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0113** Input-conditioned KV precision — Oracle advantage +.04 on one Qwen3 pair, mean +.11 on 68 Llama pairs || Closed on upper bound · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0114** Head-granular K precision — Implementation v1 failed identity on 9/650 items. Fixed v2 identical itemwise. Random splits spanned .62/.57 macro points, below resolution. Sensitivity 2.9×/2.2× versus 5.7× break-even || Closed. v2 was a required repair, not independent confirmation · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0115** Per-layer KV rotation — Best-per-layer/global output-error ratio .982/.968 at targets, required ≤.90 || Closed · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0116** Proxy dominance and dominance within J ties — All five proxies got 10/10 decisive cases right, as did J on those cases. Without J, only six significant tied cases decided, 5/6 right, below .85 and n≥8 || Closed. Repeat of vector/front selection · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0117** Stop when J improvement reaches document-noise floor — At .02 ln J floor, required round 169 Qwen3 and 158 Llama, 85%/80% of cost || Closed as claimed saving. Does not authorize partial-document racing · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0118** Rate-distortion-guided search RDG — Calibration R²=.992 for ln J and .99998 for memory. There were already 10–43 configs per budget near the predicted split. At 5.762 best measured ln J −3.69 versus `s0le` −4.09 and predicted −4.48 || Closed before search. Repeat of additive pricing. The narrow user exception was for acquisition only · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0119** Benchmark-aware selection BAS — Stage 0 canceled after ~10 minutes. Earlier non-verdict visibility and calibration-transfer tests had answered the prerequisite. FAC had independently found ICL transfer .52 || Closed as redundant. Repeat. Historical permission does not override the current brief · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0120** R1 joint SwiGLU rounding, covariance-priced allocation, decision-focused acquisition and Neyman allocation — Review rejected covariance pricing as a return to additive/FAC assumptions. Up-dominance derivation failed. Neyman allocation was parked as measurement engineering. No prospective winning pick || Proposals, not measured search wins. Capacity-control proposal was withdrawn as a repeat of optimizer’s curse · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0121** R4 medoid tiebreak — Withdrawn as heuristic before a selection trial || Withdrawn · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0122** R5 extreme-value estimate of remaining J headroom — Across 75 Qwen3 arm-versus-knapsack contrasts, correlation between J advantage and verdict advantage was −.08 || Withdrawn. Repeat of optimizing J harder without a demonstrated task reversal · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0123** R7 development-family tiebreak and exact-generation disagreement — Feasible in-band arms could not improve `s0le` at 3/4 budgets. At 4.548, an arm just .001 ln J away lost 2.54 macro || Closed. Repeat of BAS/Rashomon and Nov 27 answer flips respectively · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0124** R11 crossed W×KV skeleton search — Hidden-corner replay recovered feasible winners 98–99% on support of only 72 W×13 KV, 92.5% within .5% of cap || Descriptive replay. Rank-one case repeats log-additive W/KV structure. No task verdict · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0125** R11 vector ε-PAL search — Review corrected dominance to compare upper bound of the competing coordinate with lower bound of the discarded coordinate. Existing block-SE code did not supply the required joint posterior || Proposal only. Repeat of vector-front search. No measured gain · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0126** Per-layer budget inventory, within-box winners, task tokens and failure types — Long-context losses concentrated in specific budgets. Seven Llama cells had measured regret 2.2–11.5. Exact winning config absent did not establish that a comparable allocation was unreachable || Baseline comparison. Repeat of reach diagnosis later corrected in Nov and R11 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0127** Archive-fitted map validated on unseen physical moves — On 66 Llama and 61 Qwen moves, Spearman ranged −.10 to −.02 and .05 to .33. Required ≥.5 and ≥75% directional accuracy on both || Closed causal interpretation · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0128** Length laws, RoPE/YaRN checks, retrieval-head moves, pruning position and context abandonment — Observed different failure mechanisms across lengths. Nov 4 length test got 3/6, below its gate. Nov 5 withdrew the broad reach claim after checking similar-budget allocations || Some arms used knapsack-targeted moves. Repeat in later length and reach diagnoses · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0129** Part swaps, allocation-matched configs, placement swaps and attention-amount checks — Nov 4 whole-part result was classified as interaction. Nov 6 matching did not carry the 64K result. Attention placement carried a particular contrast || Forbidden why-ablations. Direct precedents for December `icswap`, `icctl` and `amatch` · revive if: never (PI rule: knapsack is a baseline only)
- **G-0130** Qwen3 4.953 swaps, Llama K-cache/MLP-depth swaps, Llama code factorial, Qwen3 projection/depth swaps — Llama 4.527 code gap +9.53, MLP main effect +8.51 [6.96,10.15]. Qwen3 5.762 whole MLP +4.05 [1.60,6.68] on ICL/single-doc QA. C4 and UltraChat did not correct J’s direction || Forbidden why-ablations. Repeat. In particular, MLP placement at 5.762 had already been tested before Dec 1 · revive if: never (PI rule: knapsack is a baseline only)
- **G-0131** H1 group-only swaps and H19–H23 reach/split controls — H1 group-size correlations −.21 Qwen3 and +.26 Llama. Group-only swaps nonsignificant. Three configs chosen for proximity to knapsack at 5.155 were individually indistinguishable from it || Forbidden where knapsack determined the intervention or matching target. Repeat · revive if: never (PI rule: knapsack is a baseline only)
- **G-0132** Additivity regime at length — Significant positive J gaps at 16/64/128K occurred in 8/5/6 Qwen3 budgets and 8/4/5 Llama budgets. Registered growth prediction failed. ~180 GPU-h second stage stopped || Closed and forbidden to extend. Subsequent picker audit corrected the claimed high-budget reach failure · revive if: never (PI rule: knapsack is a baseline only)
- **G-0133** Optimizer’s curse on held-out documents — On 16 disjoint government documents Qwen3 median shrink −.004. S0 still had lowest held-out J at 9/10 budgets in the reported comparison || Unchanged-final comparison. Repeat Nov 26, Nov 30, then R1 · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0134** Winner’s curse on unseen sources — Median `100 ln(J_ours/J_knap)` −6.1 in sample, −4.9 WikiText, −6.2 C4, −.6 on 16K government prose. Registered document-overfit criterion failed || Repeat with source and length controls. Length dependence is a distinct observation · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0135** Exact stage-1 membership — Knapsack attention/MLP/KV parts were absent at 0/10 membership on both models, while `s0le` parts were present 10/10. Nearest cheaper Qwen3 components differed in 7–45 attention, 1–36 MLP and 50–76 KV entries || Repeat of Oct 30. Exact-part absence does not prove failure to reach a *similar allocation* · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0136** Proxy overoptimization/Goodhart curvature — Qwen3 ln-J advantage versus verdict correlation −.08, curvature CI [−30,+41]. No supported turning point || Baseline comparison. Repeat as R5 EVT headroom · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0137** Format-failure explanation — Correlation of format failure with early attention bits −.04 Qwen3/−.06 Llama, with verdict +.02/−.16 || Closed. Ordinary wrong answers dominate the target cells · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0138** `icswap`, TREC whole-part swaps and hybrid J — Full MLP donor improved TREC. At 5.155 its ln J increased .183. Later full-verdict check was −.27 [−1.00,+.45] versus `s0le` at 5.155 and +.78 [.14,1.35] at 5.762 || Forbidden why-ablation. Repeat of Nov 4–15 swaps. These numbers cannot support the method · revive if: never (PI rule: knapsack is a baseline only)
- **G-0139** `icctl`, reverse donor, gate/up/down and joint attention/MLP controls — Common unique hashes 175/152. Reverse MLP −2.63 [−5.95,+.64] and −8.87 [−12.45,−5.47]. No single projection established half the effect. Interaction intervals included zero || Forbidden why-ablation and decomposition. Repeat. Joint clustered bootstrap improved the reader, not the admissibility of the experiment · revive if: never (PI rule: knapsack is a baseline only)
- **G-0140** RAW1 and full-verdict comparison — TREC coarse/fine explained ~59%/~70% of HELMET deficits. LongBench deficits were −.72/−.80. Duplicate TREC inputs reduced 200 rows to 175/152 unique hashes || Raw intact-output audit is descriptive. Full hybrid verdict is a forbidden extension · revive if: never (PI rule: knapsack is a baseline only)
- **G-0141** Full task table and family re-score — At 4.548, knapsack gained 19.0 on `json_kv` while losing 10.1 `qasper`, 5.5 `lcc`, 4.5 `repobench`. At 5.155 only `trec_fine` +7.9 survived taskwise Holm. At 5.762 `trec_coarse` +9.7, `samsum` +1.9, `multi_news` +.8 survived || Baseline comparison. The family re-score was descriptive and did not reopen closed metrics · revive if: a NEW mechanism (not a reweighting / variant) with a stated prediction that differs from this row on a named observation, verified against this row's outcome
- **G-0142** R11 approximate allocation reach and `amatch` — Nearest own allocation .176 SD at 5.155 and .330 SD at 5.762. Within .5 SD, 14 and 4 configs. Exact-part reach interpretation withdrawn. Matched-verdict jobs canceled mid-run || Forbidden allocation-matched why-ablation. Repeat of Nov 6 and Nov 18. No matched-verdict outcome · revive if: never (PI rule: knapsack is a baseline only)
- **G-0143** `jkswap`, `json_kv` part swap at 4.548 — Gold-span lp `s0le` −6.06, knapsack −2.23, attention hybrid −1.74, MLP −8.74, K −6.27, V −5.92. Attention hybrid overspent by .020 GiB || Forbidden why-ablation. Repeat of the whole-part protocol · revive if: never (PI rule: knapsack is a baseline only)
- **G-0144** `jkqk`, split attention into q/k and v/o — Gold-span lp −3.25 and −4.30 versus −6.06 for `s0le`. q/k also changed the AWQ scale tuple. Interaction estimate −.25 [−1.52,+1.01] || Forbidden hybrid and decomposition. Repeat at finer granularity · revive if: never (PI rule: knapsack is a baseline only)
- **G-0145** TR/H1 re-read on the same hybrids — At 5.155 TR rose 1.427e5→1.629e5 with donor MLP, and at 5.762 rose 6.657e4→7.175e4. Both violated H1. Attention hybrid improved only .2% || Forbidden why-ablation. Repeat even though it reused existing configs. The independent R13 actual-pick check also found no target-budget win · revive if: never (PI rule: knapsack is a baseline only)
- **G-0146** Proposal to bound the uniform-sample winner prevalence of Qwen3-8B 16K configurations by a normal-tail standardized gap between the knapsack and the five calibration-selected archived arms, estimated with a random-effects variance decomposition of archived verdict outputs. — Calibration selection both raises the mean and shrinks the spread of the archived arms, so the direction of the bias in the implied prevalence is unknown, about five arms per budget give a very wide spread estimate, the normal tail is untested, and the decomposition conflicts with the PI directive against decomposition analyses. · revive if: A verdict-scored uniform sample of feasible configurations exists that can validate the shape of the score distribution and the relation between selected-arm and uniform-sample spread.
- **G-0160** Overlap-weighted value-error search metric: score a configuration by value-path output error restricted to positions where sibling query heads co-attend. — Its retrospective success test repeats the two knapsack-above-s0le directions already obtained by the propagated attention-output error metrics G-0069 and G-0070, so it cannot be distinguished from them. · revive if: A prospective equal-cost selection trial design exists in which the co-attention restriction makes a prediction that those metrics did not.
- **G-0161** Coherence-ratio replay at copy steps versus prose, killed if the ratio is at most 1.3 in every layer. — With identical sibling attention and identical output-projection slices the ratio equals the group size for any attention row, so sharp versus diffuse attention supplies no threshold, and a ratio does not observe an allocation choice. · revive if: A design that fixes per-head output-projection alignment and varies only attention overlap, tied to a choice between allocations, is proposed.
