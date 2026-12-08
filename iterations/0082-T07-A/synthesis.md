I analyzed E-0022 and recommend closing thread T07.

# Stage A (S8) — Analysis of E-0022, thread T07 ("Small pool plus noise hides winners")

## Summary
E-0022 drew 20 random compression allocations per memory budget for Qwen3-8B at 16K context. Each draw was uniform over all allocations that spend between b − 0.05 GiB and b. The draws were scored against the unchanged knapsack on 600 fresh items (100 question clusters × 6 tasks). **None of the 40 draws tied or beat the knapsack.** The closest one lost by 13.8 points at 5.155 GiB and by 3.7 points at 5.762 GiB. Both 95 % bootstrap intervals exclude zero. The zero count held in 99.75 % of 2,000 cluster-bootstrap resamples. [OBS:results_inbox/E-0022/results/analysis/per_config.csv]

The engine's call is **KILL for C-0038** (at least 10 % of such allocations match the knapsack), and I agree with it. C-0046 (at most 1 % match) is consistent with the data but not tested at useful power. I am confident in the direction and size of the gap. I am less sure what it means for the charter: uniform sampling is a weak generator, so the result says little about structured generators that are independent of the knapsack. [INFER]

## Analysis

### 1. Preregistered predictions, decision rule and engine call
- **Kill row for C-0038.** The flag `c0038_refuted_flag` = 1 when the number of apparent winners W = 0 at both budgets and that zero recurs in at least 80 % of item resamples. If at least 10 % of band draws were winners, this outcome would have probability at most 0.9^40 ≈ 1.5 %. Decision-rule outcome: C-0038 → refuted, and the PI is escalated to, because 40 draws cannot prove that no winner exists. [OBS:results_inbox/E-0022/prereg.md]
- **Win row for C-0038.** At least 6 of 20 confirmed winners at each budget. Not met.
- **Kill row for C-0046.** At least 2 confirmed winners (at or above the knapsack on both disjoint panels P1 and P2) at some budget. Not met, so C-0046 is unchanged.
- **Engine verdict** (`verdict.json`): KILL, because `c0038_refuted_flag` = 1. **My reading agrees.** The audit (Codex, 1 round) passed, with non-blocking scope notes. [OBS:results_inbox/E-0022/verdict.json] [OBS:results_inbox/E-0022/audit_codex.md]

### 2. What the raw data shows (one scoring seed, greedy decoding, 100 clusters per task)
Python execution was not permitted in this session, so I could not rerun the bootstrap. I recomputed the key per-task counts from the raw per-item files by counting `score: 1.0` rows, and every check matched `per_config.csv`. [OBS:results_inbox/E-0022/results/p1/]
- **json_kv, knapsack:** 99/100 at 5.155 GiB (row 7) and 100/100 at 5.762 GiB (row 13).
- **json_kv, draws:** the worst draw (`band_5.155_18`) got 4/100 (−95 points). The best at 5.155 (`band_5.155_05`) got 82/100 (−17). At 5.762, `band_5.762_13` got 94/100 (−6) and `band_5.762_15` got 96/100 (−4).
- **kilt_nq:** knapsack 39/100 and 46/100. `band_5.155_19` got 38/100 (−1). `band_5.762_13` got 47/100 (+1).
- **Six-task totals:** from the per-task means, the knapsack scores 435/600 and 456/600. The nearest misses score 352/600 and 434/600. This matches the audit's independent count.

| Quantity (points = score fraction × 100; difference = draw − knapsack, same items) | 5.155 GiB | 5.762 GiB |
|---|---|---|
| Draws at or above the knapsack (of 20) | 0 | 0 |
| Six-task mean difference: min / median / max over draws | −27.3 / −20.0 / −13.8 | −18.0 / −8.6 / −3.7 |
| Nearest miss, 95 % cluster-bootstrap interval | −13.8 [−17.3, −10.3] | −3.7 [−6.0, −1.2] |
| Share of resamples with W = 0 | 1.000 | 0.9975 |
| One-sided 95 % upper bound on winner prevalence | 13.9 % | 13.9 % |
| json_kv difference, median over draws | −66.5 | −17.0 |
| Best single-task difference of any draw | −1 (kilt_nq) | +2 (banking77) |

**Sanity tests all passed** [OBS:results_inbox/E-0022/results/logs/analyze_p1.txt]:
- comparing each knapsack against itself gives exactly 0;
- a planted +2-point shift was recovered (observed +2.0, interval [−1.3, +5.2]);
- the determinism repeat matched all 600 items, token-identical;
- the archived replay of knapsack row 7 matched;
- the panel hashes are deterministic, with zero overlap with historical items and between P1 and P2.

**Derived observation (not preregistered).** Suppose we pick the best of the 20 draws separately for each task. That is an optimistic oracle, biased upward by taking a maximum, and it is not a single allocation.
- At 5.762 GiB the per-task maxima are −4, +1, +1, −6, +2 and −2 points. Their six-task mean is **−1.3 points**.
- At 5.155 GiB the mean is **−7.2 points**.
- So even per-task oracle selection over this pool loses to the knapsack. [INFER from OBS:per_config.csv]

### 3. Decision rule applied as written
The first row of the rule applies: W = 0 at both budgets with 99.75 % reproduction, which exceeds the 80 % threshold. **C-0038 → refuted** (needs the gate reviewer's matching verdict). C-0046 is unchanged. The json_kv typology rows are observational only, so they change no status. I see no reason to call the rule wrong.

**Scope caveat (from the audit, kept).** The 13.9 % bound and the 1.5 % joint probability apply to winners detectable on this fixed panel P1. Item resampling measures how stable the zero is. It does not calibrate how often a true population-level tie would show up as a win on a new panel. Here every draw's interval excludes zero by at least 1.2 points, so this caveat could not reverse the call. [INFER]

### 4. Deviations from the prereg and their impact
1. **P2 not scored**, including the knapsacks on P2. There were no nominees, so no flag depends on P2. However, `analysis.json` reports `p2_complete: true` and `full_replication: true`, which is misleading. It should read "skipped: 0 eligible nominees". No impact on the flags. [OBS:results_inbox/E-0022/results/analysis/analysis.json]
2. **Launcher restarts.** The step-0 build and a CPU wait job have no `jobs.jsonl` rows. Both were CPU-only. No impact.
3. **Analysis ran locally**, outside the job wrapper. A binomial Clopper–Pearson bound replaced the exact finite-population bound. With band sizes around 10^217 to 10^228, the difference is negligible.
4. **Smoke test.** It used 1 item per task from the built panel instead of a separate one-item build. No impact.
5. **Mislabelled logit field.** The field `icl_margin_*` and the "decision-token margin" are the gap between the two highest first-token logits over the whole vocabulary. They are not the chosen-label versus runner-up margin the prereg asked for, so they must not be read as label margins. [OBS:audit_codex.md]

**Places where the reports disagree:**
- GPU-hours: the exec report and audit text say 26.39, but `audit.json` and `poc.md` say 25.80.
- Job count: the exec report says "15 jobs", the audit says "17 measured jobs". The audit count includes the replay and smoke jobs.
- Neither changes the result.

### 5. Alternative explanations
| Explanation | Strength | Reason |
|---|---|---|
| Panel noise / variance | Very weak | Every draw's 95 % interval excludes 0. W = 0 in 99.75 % of resamples. Scoring is deterministic (600/600 identical on repeat). [OBS] |
| Memory-deficit confound: draws spend 0.4–53 MB less than the knapsack, which is within 15 KB of b | Weak | At 5.762 the deficits cluster at 35–53 MB, which is expected: the band lies about 8.5 standard deviations above the frame's mean memory (C-0078), so uniform mass piles up at the lower edge. Within 5.762 there is no visible trend: `_13` has a 49.9 MB deficit and loses by 3.7, while `_02` has 38.1 MB and loses by 6.5. 50 MB is about 0.8 % of budget, against gaps of 4–27 points. [INFER] |
| Scorer bug that hits only the draws | Weak | The same scorer and code path serve both arms. The knapsack replay matched the archive. Draw outputs look like real degradation (near-miss UUID copies), not crashes. Unchecked: no draw was checked against an independent implementation. [INFER] |
| **The uniform measure is a poor generator.** A per-linear {2, 3, 4}-bit choice puts about 1/3 of linears at 2 bits regardless of sensitivity. | **Strong, and the most likely reading** | This is not an artefact. It is what the result means: the knapsack's advantage over uniform draws is large and broad. It shows up on every task, with lower first-token top-2 logit gaps on every task and more generations that hit the token limit on KILT. That is expected when sensitive layers are not protected. The project's J-search pick s0le loses to the knapsack by only about 1 point (CHARTER §4), so a structured, knapsack-independent search already sits far above this pool. [INFER] [SPEC: the 2-bit share has not been measured per draw] |

### 6. Proposed claim status changes
- **C-0038** → refuted (evidence E-0022), within fixed-panel scope. Applied only if the gate reviewer agrees. Graveyard entry below.
- **C-0046** stays hypothesized, and I propose **parking** it. Testing "at most 1 %" at useful power needs about 300 draws, or about 165 A100 GPU-hours at 0.55 GPU-h per draw. That is over the 64 GPU-h per-experiment cap. Even a positive result would not help build a better search metric or method.
- **C-0077** (pilot prediction: median banded-draw deficit above 5 points) — the prediction is met: −20.0 and −8.6 points. Status stays observed; add a note.
- **C-0079** (json_kv failures are mostly corrupted copies) — the prediction is met: 70.3 % of failures share the gold value's first 8 characters. Status stays observed; add a note.
- **C-0055** (correct record found, copy corrupted) — the near-miss majority is consistent with it. The prereg treats this as observational, so the status stays hypothesized.
- **C-0043** (record collision) — only 5.8 % of failures are another record's value, below the prereg's 10 % "speaks against" line. The prereg says no status change, so it stays hypothesized and gets a note.

### 7. New observations
- **C-0104.** The size and breadth of the gap between band-uniform draws and the knapsack.
- **C-0105.** The per-task oracle over the draws still loses. Marked surprising because it changes thread T13's picture. Its C-0096 compares task-specific choice with the best common choice within a 20-draw band-uniform pool. E-0022 shows that, at least for this 20-draw pool, even the per-task oracle loses to the knapsack, so a "proposal coverage" test built on uniform pools cannot reach knapsack level. [INFER]
- **C-0106.** json_kv failure typology over 1,602 failed outputs from the draws.
- **C-0107.** On KILT tasks, draws hit the generation limit (`max_tokens`) about 3–5× as often as the knapsack. For example, at 5.155 GiB on kilt_hotpotqa it is 22.15 per 100 items on average versus 4/100. Answers get longer: 8.3 versus 5.1 generated tokens.

### 8. Most valuable next step
Thread T07's question is answered: uniform full-budget allocations do not contain knapsack-level configurations at detectable prevalence. With C-0038 killed and C-0046 not worth the cost to test, T07 should **STOP**.

**Charter §8.** Its second kill criterion says: a metric-free uniform sample shows no knapsack-beating config at either target, AND no supported mechanism explains the knapsack's win. The first half is now met in fixed-panel form, and no supported mechanism exists. The prereg also requires escalating to the PI. I flag it as a **non-blocking escalation, not a direction kill**. Uniform sampling is a weak generator, and the J-search pick s0le, at about 1 point behind, shows that structured knapsack-independent generators come far closer. The pivot is the PI's decision. The new observations (C-0105, C-0107) should feed the main scout and T13.

## Open questions
- **How much of the KILT loss is generation-limit failure?** Cheapest check: a CPU pass over the stored per-item files counting losses where the draw hit `max_tokens` and the knapsack did not. Minutes, 0 GPU-h.
- **Does the 2-bit linear share explain each draw's deficit?** Cheapest check: a CPU regression of each draw's six-task difference on its 2-bit share and its K/V bits, from `draws_band_*.json`. 40 points, descriptive only. 0 GPU-h.
- **Are the label margins on banking77 and clinic150 different?** Unknown, because the logged margin is the first-token vocabulary top-2 gap, not chosen-label versus runner-up. Settling it needs a rescoring pass over the valid label continuations, under 1 GPU-h.

## Ranked shortlist
1. **Stop T07; record C-0038 as refuted and park C-0046.** The question is answered at affordable power, and the remaining question (≤1 %) costs more than the cap with no method payoff.
2. **Hand C-0105 to T13 / main.** Uniform pools cannot serve as the "broad coverage" arm of a proposal-coverage test; a generator must concentrate on sensitivity-aware regions.
3. **CPU-only follow-ups on the stored outputs** (generation-limit share of KILT losses; 2-bit share versus deficit). They cost no GPU and sharpen the main scout's gap list.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0038","status":"refuted","evidence":[{"type":"experiment","ref":"E-0022"}],"notes":"Iter 82 A: E-0022 (20 band-uniform draws per budget within 0.05 GiB below 5.155 and 5.762 GiB, 600 fresh six-task items, one scoring seed) found zero draws at or above the knapsack at both budgets; nearest misses -13.8 points [95% bootstrap -17.3, -10.3] and -3.7 points [-6.0, -1.2]; zero count reproduced in 99.75% of 2,000 cluster resamples. Scope: winners detectable on the fixed panel P1; one-sided 95% prevalence bound 13.9% per budget. Refuted status needs the gate reviewer's matching verdict."}
{"op":"update","id":"C-0046","status":"hypothesized","notes":"Iter 82 A: E-0022 found 0 of 20 band-uniform draws at or above the knapsack at each of 5.155 and 5.762 GiB, consistent with at most 1% but without power to test it; a 1% test needs about 300 draws (about 165 A100 GPU-hours), above the 64 GPU-hour cap, and would not change any search-method decision. Proposed for parking."}
{"op":"update","id":"C-0077","notes":"Iter 82 A: prediction met in E-0022: median banded-draw six-task deficit to the knapsack was 20.0 points at 5.155 GiB and 8.6 points at 5.762 GiB (20 draws each, 600 fresh items)."}
{"op":"update","id":"C-0079","notes":"Iter 82 A: prediction met in E-0022: 1,126 of 1,602 failed json_kv outputs (70.3%) from 40 band-uniform draws share the correct value's first 8 characters without equalling it."}
{"op":"update","id":"C-0055","notes":"Iter 82 A: E-0022 observational row met: 70.3% of 1,602 failed json_kv outputs of band-uniform draws are near-miss copies of the gold value; no payload-exchange test, so status unchanged."}
{"op":"update","id":"C-0043","notes":"Iter 82 A: E-0022 observational row: only 93 of 1,602 failed json_kv outputs (5.8%) of band-uniform draws equal another record's value, below the preregistered 10% line that speaks against record collision as the main failure mode for these configurations; status unchanged because no payload-exchange test was run."}
{"op":"add","id":"C-0104","kind":"observation","title":"Band-uniform draws lose broadly to knapsack","statement":"In E-0022 on Qwen3-8B at 16K, all 20 uniformly drawn allocations per budget spending within 0.05 GiB below the cap scored below the knapsack on 600 fresh six-task items, with six-task mean differences from -27.3 to -13.8 points (median -20.0) at 5.155 GiB and from -18.0 to -3.7 points (median -8.6) at 5.762 GiB, and every draw's 95% cluster-bootstrap interval excluded zero.","status":"observed","evidence":[{"type":"experiment","ref":"E-0022"}],"parents":["C-0038","C-0046"],"predictions":["A new set of band-uniform draws with different sampling seeds on the reserved fresh panel P2 would again have a median six-task deficit to the knapsack of more than 5 points at both budgets."],"falsified_by":"A median six-task deficit of 5 points or less for 20 new band-uniform draws per budget scored on panel P2 against the same knapsack rows.","source":"A"}
{"op":"add","id":"C-0105","kind":"observation","title":"Per-task oracle over random pool still loses","statement":"In E-0022, choosing the best of 20 band-uniform draws separately for each of six fresh tasks (an upward-biased oracle that is not a single allocation) still trails the Qwen3-8B 16K knapsack by 1.3 six-task points at 5.762 GiB and by 7.2 points at 5.155 GiB, and no draw beats the knapsack by more than 2 points on any single task.","status":"observed","evidence":[{"type":"experiment","ref":"E-0022"}],"parents":["C-0046","C-0096"],"predictions":["For any 20-draw band-uniform pool at 5.762 GiB scored on fresh six-task items, the mean over tasks of the per-task best draw-minus-knapsack difference stays below zero."],"falsified_by":"A 20-draw band-uniform pool at 5.762 GiB whose per-task best differences average at or above zero against the knapsack on a fresh six-task panel.","source":"A","surprising":true}
{"op":"add","id":"C-0106","kind":"observation","title":"Random-draw json_kv failures are mostly near-miss copies","statement":"Across 40 band-uniform E-0022 draws on fresh Qwen3-8B 16K json_kv items, 1,602 of 4,000 outputs failed (1,238 of 2,000 at 5.155 GiB, 364 of 2,000 at 5.762 GiB, against 1 of 100 and 0 of 100 for the knapsack); of the failures 70.3% share the gold value's first 8 characters, 28.0% end in degenerate repetition and only 5.8% equal another record's value.","status":"observed","evidence":[{"type":"experiment","ref":"E-0022"}],"parents":["C-0055","C-0043","C-0079"],"predictions":["Failed json_kv outputs of other low-precision Qwen3-8B 16K allocations at these budgets are again majority near-miss copies with under 10% other-record values."],"falsified_by":"A new set of compressed allocations whose failed json_kv outputs are at least 25% complete values of another record.","source":"A"}
{"op":"add","id":"C-0107","kind":"observation","title":"Random draws ramble to token limit on KILT","statement":"In E-0022 on fresh KILT items, band-uniform draws hit the generation token limit on average 17.4, 14.35 and 22.15 times per 100 items (kilt_nq, kilt_triviaqa, kilt_hotpotqa) at 5.155 GiB and 19.4, 7.6 and 17.45 at 5.762 GiB, against 2 to 6 per 100 for the knapsack, with longer mean answers (8.3 versus 5.1 tokens on kilt_hotpotqa at 5.155 GiB).","status":"observed","evidence":[{"type":"experiment","ref":"E-0022"}],"parents":["C-0038"],"predictions":["In the stored E-0022 outputs, items where a draw hits the token limit and the knapsack does not account for at least half of the draws' net KILT item losses."],"falsified_by":"A CPU count over the stored E-0022 per-item files showing that token-limit items account for less than a quarter of the draws' net KILT losses.","source":"A"}
```

```graveyard-jsonl
{"claim_ids":["C-0038"],"summary":"Hypothesis that at least 10% of uniformly drawn Qwen3-8B 16K allocations spending within 0.05 GiB below 5.155 or 5.762 GiB tie or beat the knapsack on fresh six-task items, so that the archived J-selected arms were simply too few.","reason":"E-0022 scored 20 such draws per budget on 600 fresh items and found none at or above the knapsack (nearest misses -13.8 and -3.7 points, both 95% intervals excluding zero, zero count reproduced in 99.75% of cluster resamples), bounding detectable winner prevalence below 13.9% per budget at 95%.","revive_if":"A different, fully specified knapsack-independent generator (not the uniform per-layer measure) is shown on fresh items to produce allocations within 2 points of the knapsack, making a prevalence question about that generator worth asking."}
```

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0046
    key_solution: null
    why: "Random full-budget allocations lose to the knapsack by 4 to 27 points, so a better search must come from a structured generator, not from a larger random pool."
```

~~~brief
**What changed.** The generator-versus-selector question now has a first answer: random allocations that use the full memory budget lose clearly to the knapsack, so picking from a random pool cannot win.
**Question.** Among compression allocations drawn uniformly at random that spend within 0.05 GiB of the budget, do at least 10% match the knapsack (C-0038)?
**Result.** No. Experiment E-0022 drew 20 allocations at each of 5.155 and 5.762 GiB and scored them on 600 fresh items from six tasks. None matched the knapsack. The closest lost by 13.8 points at 5.155 GiB and 3.7 points at 5.762 GiB. Losses appear on every task, and are largest on json_kv key-value retrieval, where 70% of failures are almost-correct copies of the right value. Even picking the best random allocation separately for each task still loses by 1.3 and 7.2 points.
**Why we think so.** Tested by an audited experiment. All sanity tests passed. The zero count held in 99.75% of item resamples. I rechecked key counts against the raw files.
**What would prove it wrong.** A fresh panel on which several new random draws reach the knapsack's score.
**Disagreements.** None yet. The other model reviews this at the gate.
**Next.** Stop this thread. Do not test the "at most 1%" version (C-0046): it needs about 165 GPU-hours, more than the 64-hour per-experiment cap, and its answer would not change any decision. The charter's §8 pivot condition is now half met, so please decide whether to keep the direction. I recommend keeping it, because structured searches already come within about 1 point. Two CPU-only follow-ups (0 GPU-hours) go to the main scout.
~~~

~~~research-md
# Mixed-precision search for long-context models — random-pool headroom (thread T07)
## Problem
We want a benchmark-free way to choose, under a memory budget, the weight precision, the key/value (KV) cache precision and the ThinK pruning for Qwen3-8B at 16K context. The chosen allocation should beat both a knapsack search and a grid search. The knapsack beats our best prose-fidelity pick, s0le, by 0.87 eight-family macro points at 5.155 GiB and by 1.06 at 5.762 GiB. Perfect selection among the five archived knapsack-independent allocations still loses (C-0003). This thread asked the prior question: does a pool of random allocations that spend the full budget contain knapsack-level allocations at all? In other words, is the bottleneck the generator or the selector?
## What is established
- **Random full-budget allocations lose clearly to the knapsack** (C-0104, tested by audited experiment E-0022). We drew 20 allocations per budget, uniformly from those spending within 0.05 GiB below the cap, and scored them on 600 fresh items (100 question clusters each for json_kv, three KILT question-answering tasks, banking77 and clinic150).
  - **5.155 GiB:** every draw lost. Median −20.0 points; closest −13.8 points (95% interval −17.3 to −10.3).
  - **5.762 GiB:** every draw lost. Median −8.6 points; closest −3.7 points (−6.0 to −1.2).
  - The zero-winner count held in 99.75% of 2,000 item resamples.
  - The hypothesis that at least 10% of such allocations match the knapsack (C-0038) is therefore refuted for winners detectable on this panel, pending the gate review. The one-sided 95% bound on detectable winners is 13.9% per budget.
- **Even an optimistic per-task oracle loses** (C-0105, same experiment). Picking the best random draw separately for each task still loses by 1.3 points at 5.762 GiB and by 7.2 at 5.155 GiB. No draw beats the knapsack by more than 2 points on any single task.
- **How the random draws fail** (C-0106, C-0107, same experiment).
  - On json_kv, 70% of failures are near-copies of the right value, 28% degenerate into repetition and only 6% return another record's value. That favours copy corruption (C-0055) over key collision (C-0043), observationally.
  - On KILT, the draws run to the generation token limit 3 to 5 times as often as the knapsack.
- **The grid baseline overspends its memory cap as archived** (C-0073, audited, other thread).
## Current hypotheses
- **C-0046 (the knapsack lies in the top 1% of random full-budget allocations).** It is consistent with E-0022 but untested at useful power. Testing it needs about 300 draws (about 165 A100 GPU-hours, above the 64 GPU-hour cap), and the answer would not change a search-method decision. Proposed for parking.
- **C-0055 (copy corruption after finding the right record) and C-0043 (record collision).** Both still rest on observations only. A payload-exchange probe would separate them.
## Tried and dropped
- C-0038 (at least 10% of random full-budget allocations match the knapsack): refuted by E-0022. Revive only for a different, specified knapsack-independent generator that first comes within 2 points of the knapsack.
- The unbanded random sample (E-0013 pilot): at 5.762 GiB its draws used about 0.45 GiB less memory than the knapsack.
- Earlier selectors over existing pools (reweighted divergence, margin, spectral, shuffle agreement, decision-subspace error), as recorded in the graveyard.
## Open questions and next step
- **Charter §8.** Its kill condition reads "no knapsack-beating allocation in a metric-free uniform sample, and no supported mechanism for the knapsack's win". It is now half met, so the PI decides whether to pivot. Our reading: uniform sampling is a weak generator, because it puts about a third of linear layers at 2 bits regardless of sensitivity. The J-search pick s0le already comes within about 1 point of the knapsack. So the open question moves to structured, knapsack-independent generators, which is thread T13's ground.
- **Two cheap CPU checks on the stored outputs (0 GPU-hours):**
  - how much of the KILT loss is token-limit rambling;
  - whether each draw's deficit tracks its share of 2-bit layers.
- **This thread stops.**
~~~

## Vote
C-0038 is answered and killed by an audited experiment, and the reading is not borderline. C-0046 is the only open claim. It costs more than the per-experiment cap to test and has no payoff for a search method, so I propose parking it. No experiments of this thread are queued, so nothing needs cancelling. The new observations matter for thread T13 (C-0105: uniform pools cannot reach knapsack level even with per-task oracle selection) and for the main scout (C-0107: KILT failures where answers run to the token limit). They travel through the ledger, so this thread should stop. Charter §8's uniform-sample condition is now half met, and the prereg requires escalating it to the PI. I escalate non-blockingly and do not set kill_direction. Structured generators such as the J search already come within about 1 point of the knapsack, so I read this as evidence against uniform sampling, not against the direction.

```vote
next: STOP
focus: [C-0046]
reason: "Experiment E-0022 refuted C-0038: none of 40 random full-budget allocations matched the knapsack (closest -13.8 and -3.7 points), and testing the at-most-1% version (C-0046) would cost about 165 GPU-hours with no method payoff, so this thread should stop."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: [C-0038]
park: [C-0046]
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: low
escalate: true
escalate_reason: "Charter section 8's pivot condition is now half met: no random full-budget allocation (0 of 40, experiment E-0022) matched the knapsack, and no mechanism for the knapsack's win is supported. I read this as uniform sampling being a weak generator, since the J-search pick s0le is within about 1 point. Please decide whether to keep the direction or pivot to the search space."
```