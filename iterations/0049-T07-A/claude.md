I've analyzed E-0013 directly from the raw pilot files. Python execution wasn't approved, so I extracted per-item scores with Grep and computed the tallies by hand. The full synthesis follows.

---

# S8 / A — Analysis of E-0013 (thread T07: "Small pool plus noise hides winners")

## Summary
E-0013 tests two competing claims. C-0038 says at least 10% of uniformly sampled memory-feasible Qwen3-8B configurations match or beat the knapsack on fresh six-task items. C-0046 says at most 1% do. The experiment is in the inbox, but it **stopped after its timing pilot**: no main sample was drawn, no `lock.json` was written, and there is no audit or `verdict.json`. So the preregistered decision rule cannot be applied, and **no claim status changes**. The pilot is still informative. Two uniform draws were scored on 60 fresh items (one draw per budget, excluded from the counts by the prereg). They lost to the knapsack by 21.7 and 16.7 macro points (on a 0–100 scale), with 13 and 11 item losses against 0 and 1 wins. Most of the loss is json_kv. The pilot also exposed a design problem: at 5.762 GiB the budget barely constrains a uniform sample, so draws use about 5.3 GiB while the knapsack uses 5.762 GiB. I recommend a short redesign (D) that samples uniformly inside a narrow memory band just below each budget, then runs the main sample (about 25–40 A100 GPU-hours). I am confident in the raw tallies. The two-draw evidence about prevalence is weak.

## Analysis

### 1. Preregistered predictions, decision rule, engine call
- **C-0038 prediction:** `panel_winners_max_over_budgets` > 0.5. At least one sampled configuration ties or beats the knapsack at some budget. Zero at both budgets, reproduced in at least 80% of cluster bootstraps, refutes C-0038.
- **C-0046 prediction:** `c0046_exceedance_flag` < 0.5. Fewer than k(n) winners at each budget (k = 2 for n = 15 or 20, k = 3 for n = 30). Reaching k at either budget, reproduced in at least 80% of bootstraps, refutes C-0046.
- **Precedence:** a sanity failure, a cost stop or an incomplete run gives outcome I (inconclusive) for both claims.
- **Engine call:** there is no `results_inbox/E-0013/verdict.json`, `audit.json` or `results/metrics.json`. `poc.md` shows "no data" for both metrics. My reading: the experiment is incomplete, with no PROMOTE, KILL or HOLD possible. This is not a contradiction of an engine call, because there is none.

### 2. What the raw data shows
**Files read:**
- `results/pilot/*.jsonl`: 4 configurations × 60 items, 10 clusters per task.
- `results/pilot/timing_x.json`, `results/frame/frame.json`, `results/draws/*`, `results/jobs.jsonl`, `results/logs/pilot_chain.nohup`. The chain log ends `CHAIN_DONE` after the pilot. Every job finished with rc = 0.

**Configurations:**
- `knap7` is the knapsack at 5.155 GiB (5,535,126,336 B).
- `knap13` is the knapsack at 5.762 GiB (6,186,885,792 B).
- `pilot_5.155_00` is a uniform draw at 5.131 GiB (5,509,878,944 B).
- `pilot_5.762_00` is a uniform draw at **5.305 GiB** (5,696,525,536 B).
- All four use the same input hashes and item order (task and cluster order checked line by line). [OBS:results/pilot]

**Correct items out of 10 per task:**

| Config (GiB used) | json_kv | kilt_nq | kilt_triviaqa | kilt_hotpotqa | banking77 | clinic150 | six-task mean |
|---|---|---|---|---|---|---|---|
| knapsack @5.155 (5.155) | 10 | 3 | 9 | 5 | 9 | 9 | 0.750 |
| uniform draw @5.155 (5.131) | 3 | 3 | 6 | 5 | 7 | 8 | 0.533 |
| knapsack @5.762 (5.762) | 10 | 4 | 9 | 5 | 9 | 10 | 0.783 |
| uniform draw @5.762 (5.305) | 4 | 4 | 8 | 5 | 8 | 8 | 0.617 |

[OBS:results/pilot]

**Paired differences (draw minus knapsack at the same budget), equal-weighted six-task mean:**
- **At 5.155 GiB: −0.217**, i.e. 21.7 points.
  - Per task: json_kv −0.7, triviaqa −0.3, banking77 −0.2, clinic150 −0.1, nq 0, hotpotqa 0.
  - 13 item losses and 0 wins.
  - Normal-approximation 95% interval over items is about [−0.30, −0.13]. A bootstrap was not run because the script needed approval; the interval is my hand calculation.
- **At 5.762 GiB: −0.167**.
  - Per task: json_kv −0.6, clinic150 −0.2, triviaqa −0.1, banking77 −0.1, nq 0, hotpotqa 0.
  - 11 losses and 1 win (triviaqa "Uber Cup", matched by substring after a "[answer]" template line).
  - Approximate interval is about [−0.26, −0.07]. [OBS:results/pilot] [INFER]
- **Memory cross-check:** the 5.762 draw uses 5.305 GiB, more than the 5.155 knapsack (5.155 GiB). It still loses to that knapsack by 8 of 60 items (−13.3 points), with json_kv 4 vs 10. A lack of memory alone does not explain the draw's deficit. [OBS:results/pilot] [INFER]
- **Knapsack 5.762 minus knapsack 5.155:** +2 of 60 items (nq and clinic150), 0 losses. [OBS:results/pilot]
- **Uninformative items:** kilt_nq and kilt_hotpotqa gave identical scores on all 20 items across all four configurations. At m = 10 they carry no discriminating signal. [OBS:results/pilot]

**Sanity tests:**
- Test 1 (sampler uniformity on a toy space) passed in attempt 1: chi-square p = 0.88 and 0.44, and the first-choice shares match the exact counts. [OBS:results/frame/frame.json]
- Test 3 (20-item token-for-token replay of the archived knapsack outputs) passed in attempt 2, according to the exec report. Only the timing file is in this bundle; the per-token comparison table was not re-read by me.
- The byte formula matches the search's own `get_net_info` on 52 configurations, with max difference 0. [OBS:results/frame/frame.json]
- Tests 2 (self-comparison) and 4 (planted effect) were not run.

**Spend so far:** 1.19 (earlier attempts) + 0.18 (smoke test) + 0.775 (pilot) = **2.15 A100 GPU-h**. [OBS:results/jobs.jsonl, prior_attempts_jobs.jsonl]

**Timing (from `timing_x.json`):**
- c_load ≈ 453 s ≈ 0.126 GPU-h per configuration. This covers loading plus the online AWQ build (activation-aware weight quantization run fresh per configuration).
- c_item ≈ 2.56 s ≈ 0.00071 GPU-h per item.
- Each job adds about 330 s of container overhead.
- Projection: T(30, 100) = 2.15 + 62 × (0.126 + 600 × 0.00071) ≈ **36 GPU-h**, or about 42 with one job per run. That is under the 56 GPU-h ladder limit, so the prereg ladder would lock the largest rung (n = 30 draws, m = 100 clusters per task). [INFER]

### 3. The decision rule as written
- The main sample was never drawn, so W_b (the number of panel winners at budget b) is undefined.
- The prereg says "any experiment incomplete at 64 is outcome I". Spend is far below 64, so formally the experiment is unfinished rather than at outcome I.
- Either way: **C-0038 stays hypothesized and C-0046 stays hypothesized.** The pilot draws are excluded from the counts by design, and I do not use them to change status.

### 4. Deviations from the prereg and their impact
1. The sampler is floor-DP with exact-byte rejection, and the canonical map is the identity. The uniform target is the same, and the toy test passed. Impact: none expected.
2. Every arm uses online AWQ instead of the AWQ lookup table. This was needed for the replay to pass and applies to all arms equally. Impact: about 7.5 extra minutes of GPU time per configuration, already included in c_load.
3. The panel was built in six per-task jobs and then merged. The prereg's single-job equivalence was never checked, because the single job never finished. Impact: low. The per-task seed is reset, so the outputs should be identical. Cheapest check: hash one task's output from a single-job rerun on CPU.
4. **Not a deviation, but a defect in the prereg (new).** The token/logit check counts "hitting the max-token limit" as a format failure. The knapsack hits the 100-token limit on **all 10/10 json_kv items at both budgets**: it answers correctly, then keeps writing invented "Key: … Corresponding value: …" lines. Substring scoring still gives 1. As written, every knapsack json_kv output would count as a format failure, and the "format-driven winner" flag would be wrong. For json_kv, the definition should be "the first parsed value is not a well-formed UUID". [OBS:results/pilot/knap7.jsonl, knap13.jsonl]

### 5. A design confound found in the pilot: at 5.762 GiB the budget barely constrains the sample
- `frame.json` gives N_5.762 = 2.555 × 10²³¹ configurations. That equals the whole product space (log10 231.4075 in both). The draws' acceptance rate was 1.0. [OBS:results/frame/frame.json]
- At 5.155 GiB, only about 0.16% of the space is feasible (N = 4.0 × 10²²⁸).
- My estimate (reasoning only):
  - The space's mean memory is about 5.3 GiB. Two test draws in `frame.json` used 5.27 and 5.34 GiB, and the pilot draw used 5.305 GiB.
  - The spread is small, because memory is a sum over 36 layers × 11 independent choices.
  - The largest configuration (all 4-bit, no pruning) is near 6.37 GiB, using about 2.33 GiB of 16-bit embeddings and head plus about 3.44 GiB of 4-bit weights plus about 0.6 GiB of 4-bit KV cache at 16K.
  - So 5.762 GiB lies several standard deviations above the mean. A "uniform feasible" sample there is effectively an unconstrained sample. Its configurations spend about 0.45 GiB less than the knapsack, about 13% of the compressible memory. [INFER]
- **Consequence.** At 5.762 GiB, E-0013 as designed compares the knapsack with configurations that use much less memory. That pushes the 5.762 result toward "no winners" for a reason unrelated to the hypothesis. The charter judges success "at equal memory".
- The 5.155 arm is not affected: its draws sit just under the budget (5.131 GiB).
- **Counter-proposal for the redesign.** Sample uniformly from the band b − δ ≤ memory ≤ b, with δ = 0.05 GiB (about 1% of b), at both budgets. The counting DP already handles a lower bound: count completions with remaining budget in [b − δ − prefix, b − prefix]. Keep the unbanded sample at 5.762 only as a secondary, descriptive arm if budget allows.
- **Cheapest check of the estimate:** compute the maximum-configuration bytes and the mean and standard deviation of memory under uniform per-layer sampling from `frame.json`'s `component_costs`. This takes seconds of CPU and 0 GPU-h.

### 6. Alternative explanations for the pilot deficit
| Explanation | Strength | Reasoning |
|---|---|---|
| Uniform draws are simply far worse than the knapsack. Random allocation puts 2-bit weights on sensitive projections. | **Strongest** | 24 losses and 1 win over two draws. The deficit holds even when the draw has more memory than the knapsack it is compared with (5.305 vs 5.155 GiB, −13.3 points). [INFER] |
| Memory handicap at 5.762 | Partial | Real at 5.762 (section 5), but it does not explain the 5.155 deficit or the cross-budget comparison. [INFER] |
| Item variance or a bad pilot panel | Weak | The interval excludes 0 at both budgets for these single draws. With two draws, however, nothing can be said about prevalence. Under C-0038 (at least 10% winners), two losing draws happen with probability at least 0.81. [INFER] |
| Scorer bug | Weak | The replay passed, input hashes match, and substring scoring behaves sensibly on spot checks. One triviaqa win depended on a "[answer]" template line. [OBS:results/pilot] |

### 7. New observations (token-level)
- **How json_kv fails in the uniform draws (13 failures over the two draws).**
  - 9 of 13 outputs reproduce the correct value's first 9–19 characters, so the correct record was found, and then go wrong inside the copy.
  - 7 of 13 fall into degenerate repetition, such as "…-555555555555", "…-454545454545" and "…-888888888888". 6 of the 7 at 5.155 GiB do.
  - At 5.762 GiB, one output (cluster `4f80e0ee…`) copies the value's correct prefix and then splices in the last two groups of the **query key** ("…-976b-5d3a1b4892bd").
  - 3 of 13 (all from the 5.762 draw) are well-formed UUIDs from the wrong record.
  - The knapsack is 20/20 correct on these items.
  - The first-token logits are uninformative: both arms emit the space token first, with large margins. The decision is made later, inside the multi-token copy. [OBS:results/pilot/pilot_5.155_00.jsonl, pilot_5.762_00.jsonl]
- This supports C-0055 (the worse configuration retrieves the correct record but corrupts the multi-token copy). That idea belongs to another line of work, and I only record the observation here.
- **An allocation fact I report without building on it.** Both knapsack configurations keep `k_proj` and `v_proj` weights at 4-bit in 32–35 of 36 layers. The uniform draws spread 2/3/4 bits across these layers. [OBS:results/draws/cfgs_pilot4.json] The charter forbids using the knapsack's allocations as priors or seeds, and the PI rejected "key precision predicts retrieval loss" (C-0034) as a monotone heuristic. I propose **no** hypothesis from this, and record it only as a diagnostic fact.

### 8. Most valuable next step
- E-0013 is the charter's §8 test, the only knapsack-independent, metric-free check of whether any permitted configuration beats the knapsack. It is cheap relative to the budget (2.15 of 1500 GPU-h used by it so far, 1490.8 GPU-h left overall).
- I vote **D: redesign and then run E-0013's main sample**, with three changes:
  1. Band sampling at both budgets (section 5).
  2. A corrected json_kv format-failure definition (section 4).
  3. Optionally, the (20, 100) rung: 42 runs ≈ 23 GPU-h. Under 10% prevalence, P(zero winners at both budgets) = 0.9⁴⁰ ≈ 1.5%. That is decisive enough and saves about 13 GPU-h compared with the (30, 100) rung the prereg ladder would pick.
- I keep the decision rule itself unchanged.
- There is nothing in the queue to cancel.

## Open questions
1. **Does the frame's 5.762 count reflect a budget that does not bind, or an error in the counting DP?** Cheapest check: compute the maximum-configuration bytes and the memory mean and standard deviation from `frame.json`. CPU only, minutes.
2. **What is the winner prevalence for configurations that spend the budget?** Unknown. The banded main sample answers it at about 23–40 GPU-h.
3. **Is the degenerate-repetition failure in json_kv a general precision effect that a theory-derived metric could predict?** Unknown, and it belongs to other threads (C-0055 near-miss copy). It would be measured as a side product of the main E-0013 runs, which capture tokens for every configuration.

## Ranked shortlist (experiments)
1. **E-0013 redesign: band-uniform sample** (b − 0.05 GiB ≤ memory ≤ b) at 5.155 and 5.762 GiB, n = 20, m = 100, same decision rule. This is the charter §8 test at equal memory. About 23–40 GPU-h.
2. **CPU check of the frame** (maximum bytes, memory distribution, band counts N_b,δ). 0 GPU-h, and it must happen before item 1.
3. **Unbanded 5.762 arm as secondary description** (n = 10). Only if budget allows. It shows how much of any deficit comes from unspent memory.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0038","status":"hypothesized","notes":"Iter 49 A: E-0013 stopped after its timing pilot (no main sample, no lock, no audit), so the decision rule was not applied. Pilot only (excluded by prereg): one uniform draw per budget lost to the knapsack by 21.7 points at 5.155 GiB (13 item losses, 0 wins, 60 fresh items) and 16.7 points at 5.762 GiB (11 losses, 1 win). At 5.762 GiB the budget barely constrains the frame (N_b equals the full product space), so uniform draws use about 5.3 GiB versus the knapsack's 5.762 GiB; a band-uniform redesign is proposed."}
{"op":"update","id":"C-0046","status":"hypothesized","notes":"Iter 49 A: no main-sample result from E-0013 (pilot only). Two pilot draws both lost by 17 to 22 six-task points, which is consistent with C-0046 but carries almost no information about prevalence (probability of at least 0.81 even under 10% prevalence). The status waits for the redesigned band-uniform main sample."}
{"op":"add","id":"C-0077","kind":"observation","title":"Uniform pilot draws lose heavily to knapsack","statement":"In the E-0013 timing pilot on 60 fresh six-task items (10 clusters per task) with Qwen3-8B at 16K, one uniformly sampled memory-feasible configuration per budget scored 0.533 versus the knapsack's 0.750 at 5.155 GiB (13 item losses, 0 wins) and 0.617 versus 0.783 at 5.762 GiB (11 losses, 1 win), with json_kv contributing 7 and 6 of those losses and kilt_nq and kilt_hotpotqa identical across all four configurations.","status":"observed","evidence":[{"type":"experiment","ref":"E-0013"}],"parents":["C-0038","C-0046"],"predictions":["Banded uniform draws at 5.155 and 5.762 GiB on the redesigned E-0013 panel will have a median six-task deficit to the knapsack of more than 5 points."],"falsified_by":"A median banded-draw deficit of 5 points or less on the redesigned E-0013 panel.","source":"A"}
{"op":"add","id":"C-0078","kind":"observation","title":"5.762 GiB budget barely constrains the uniform frame","statement":"In the E-0013 sampling frame for Qwen3-8B at 16K (per-layer 2/3/4-bit weights, seven KV bit-and-group options and five ThinK pruning ratios), the counted feasible set at 5.762 GiB equals the full product space of about 2.56e231 configurations, while only about 0.16 percent of the space fits at 5.155 GiB, so uniform feasible draws at 5.762 GiB use about 5.3 GiB (pilot draw 5.305 GiB) against the knapsack's 5.762 GiB.","status":"observed","evidence":[{"type":"experiment","ref":"E-0013"}],"parents":["C-0038"],"predictions":["The maximum-memory configuration of the E-0013 frame costs more than 5.762 GiB and the frame's mean memory under uniform per-layer sampling is within 0.1 GiB of 5.3 GiB."],"falsified_by":"A CPU computation from the frame's component costs showing a mean memory under uniform per-layer sampling within 0.1 GiB of 5.762 GiB, or a maximum configuration cost below 5.762 GiB together with knapsack allocations below maximum precision, which would indicate a counting error.","source":"A"}
{"op":"add","id":"C-0079","kind":"observation","title":"Random-config json_kv errors are corrupted copies","statement":"Across the two E-0013 pilot uniform draws on Qwen3-8B 16K json_kv (13 failures out of 20 items, knapsack 20 of 20 correct), 9 of 13 failed outputs reproduce the first 9 to 19 characters of the correct value before diverging, 7 of 13 end in degenerate digit repetition such as 555555555555, one splices the query key's last two groups into the value, and 3 of 13 are well-formed values of the wrong record, while first-token logits do not differ in decision.","status":"observed","evidence":[{"type":"experiment","ref":"E-0013"}],"parents":["C-0038","C-0055"],"predictions":["In the redesigned E-0013 main sample, at least half of json_kv failures of sampled configurations will share the correct value's first 8 characters."],"falsified_by":"Fewer than half of json_kv failures in the E-0013 main sample sharing the correct value's first 8 characters.","source":"A"}
```

~~~brief
**What changed.** The uniform-sample test of whether random allocations can match the knapsack produced only its timing pilot, and that pilot exposed a design flaw at the 5.762 GiB budget.
**Question.** How often does a configuration drawn uniformly from all allocations that fit a memory budget score at or above the knapsack on fresh items, at 5.155 and 5.762 gibibytes (GiB)?
**Result.** No main result. The experiment (E-0013) stopped after its pilot, so the preregistered decision could not be applied and no claim changes status. In the pilot, one random draw per budget lost to the knapsack by about 22 points at 5.155 GiB and 17 points at 5.762 GiB (60 fresh items, 0–100 scale). Most of the loss was key-value retrieval: random configurations usually find the right record but corrupt the long copied value, often into repeated digits. At 5.762 GiB almost the whole search space fits under the budget, so random draws there use about 5.3 GiB while the knapsack uses 5.762 GiB. That is an unfair comparison.
**Why we think so.** Raw pilot outputs, not yet audited, with one draw per budget. That says almost nothing about how often winners occur.
**What would prove it wrong.** Draws that spend nearly the full budget and still often tie the knapsack.
**Disagreements.** None yet. The other model has not reviewed this.
**Next.** A small redesign: sample only configurations within 0.05 GiB below each budget, fix the json_kv format-failure definition, check the frame's memory distribution on CPU, then run about 20 draws per budget on 100 items per task (about 23–40 A100 GPU-hours).
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want a benchmark-free way to choose weight precision, key/value cache precision and ThinK pruning under a memory budget that beats both a knapsack search and a grid. On Qwen3-8B at 16K context, the knapsack beat `s0le` (the pick of a search minimizing prose divergence from 16-bit, called J) by 0.87 eight-family macro points at 5.155 gibibytes (GiB), with a paired 95% interval of +0.11 to +1.60. It beat it by 1.06 at 5.762 GiB (+0.38 to +1.75). It lost by 1.31 at 4.548 GiB and by 0.74 at 5.357 GiB. Readings of fidelity to the 16-bit model tried so far rank the knapsack behind at the two target budgets.
## What is established
- Shuffle agreement as a metric (C-0042) is refuted by the audited synthetic probes E-0012 and E-0015.
- On synthetic prompts, E-0011 found that decision-subspace error did not show the predicted pattern at either target budget, and the knapsack had the lower total error (C-0064).
- Perfect retrospective selection among the five archived configurations independent of the knapsack still falls short of the knapsack (C-0003).
## Current hypotheses
- **C-0038 (at least 10% of random memory-feasible configurations tie or beat the knapsack) versus C-0046 (at most 1% do).** Both are still hypothesized. Their test, E-0013, stopped after its pilot.
  - In the pilot, one random configuration per budget lost by about 22 points at 5.155 GiB and 17 points at 5.762 GiB on 60 fresh items (C-0077: unaudited raw data, one draw each).
  - At 5.762 GiB the budget barely limits the search space, so random draws use about 5.3 GiB against the knapsack's 5.762 GiB (C-0078). This is reasoning plus frame counts, and a CPU check is pending.
  - A redesign samples only configurations within 0.05 GiB below each budget.
- **C-0039** (knapsack error avoids answer-separating directions on prose), with controls C-0071 and C-0072, and **C-0041** (compression corrects 16-bit errors) are owned by other threads.
## Tried and dropped
- Reweighted divergence, margin and spectral selectors.
- Total centred-logit error, which failed its no-harm gate.
- Synthetic retrieval selectors.
- Shuffle agreement.
- Parked, not killed: C-0057 to C-0063 (follow-ups of C-0039), because their premise is unmeasured.
## Open questions and next step
- **Does any permitted configuration that spends the budget beat the knapsack?** We don't know yet. The banded E-0013 main sample decides it for about 23–40 A100 GPU-hours. It is also the charter's direction-level check.
- **Random configurations fail key-value retrieval mostly by corrupting a correctly started copy, often into repeated digits (C-0079).** This supports the near-miss copy idea C-0055. It is a raw observation and has not been tested as a metric.
~~~

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0038
    key_solution: null
    why: "Whether any configuration that spends the budget beats the knapsack decides whether the search space or the selector is the bottleneck; the banded uniform sample tests it directly."
```

## Vote

E-0013 has no main result. It stopped after the pilot, with no lock, audit or verdict, so the decision rule cannot be applied. The pilot shows the 5.762 GiB arm compares the knapsack with draws that use about 0.45 GiB less memory, which conflicts with the charter's equal-memory criterion. A redesign is needed before the main runs: banded uniform sampling, a fixed json_kv format-failure definition, a CPU frame check and the (20, 100) rung. The redesign is small and keeps the decision rule. The resulting experiment is the charter §8 test, so this thread stays high priority. No kills or parks.

```vote
next: D
focus: [C-0038, C-0046]
reason: "Redesign E-0013 (random allocations vs knapsack on fresh items) to sample only configurations within 0.05 GiB below each budget, because at 5.762 GiB random draws used about 5.3 GiB versus the knapsack's 5.762 GiB; then run about 20 draws per budget."
est_cost_gpu_h: 30
unresolved_fatal: ["E-0013 at 5.762 GiB compares the knapsack with uniform draws that spend about 0.45 GiB less memory, because the budget does not bind on the frame (C-0078)", "E-0013 format-failure rule counts every correct knapsack json_kv output as a failure because all hit the 100-token limit"]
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