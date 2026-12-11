# Stage A (Analyze) — thread T07: E-0020 was never run (missing input)

## Summary
E-0020 was meant to compare random allocations that spend nearly the whole memory budget with the knapsack. It produced **no result**. The engine's pre-run input check found that the frozen item panel it names, `/NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl`, does not exist. So no job started, no model call ran and 0 GPU-hours were spent. Nothing was measured, so no claim status can change. The experiment design itself was not found to be wrong. Only its input provisioning failed. I recommend a redesign (stage D) that builds and hashes the panel as step 0 of the experiment. I am confident about what blocked the run. I am not sure why the file is missing: either it was never built at full size, or it sits elsewhere behind a pointer file. Listing two directories would settle that in seconds.

## Analysis

### 1. Preregistered predictions, decision rule and the engine's call
E-0020 (band-uniform random sample versus the knapsack, a redesign of E-0013) was preregistered to test two rival hypotheses:
- **C-0038** ("small pool plus noise hides winners"): at least 10% of allocations drawn uniformly from those spending within 0.05 GiB below 5.155 and 5.762 GiB score at or above the knapsack on fresh six-task items.
- **C-0046** ("knapsack sits in the far tail"): at most 1% do.

The decision rule had three parts:
- Zero winners among 20 draws at both budgets, reproduced in at least 80% of cluster-bootstrap resamples, refutes C-0038.
- At least 2 reproduced winners at some budget refutes C-0046.
- A json_kv failure typology would be recorded as observations for:
  - C-0055: the payload copy is corrupted after the correct record is found;
  - C-0043: compressed keys collide, so a query retrieves another record;
  - C-0079: the pilot's json_kv errors were corrupted copies.

The engine's call (`verdict.json`) is **none**, because the run did not pass its audit. `audit.json` says `outcome: infeasible`, 0 jobs, 0.0 GPU-h. I agree. With no data, every prediction row is unchecked [OBS:results_inbox/E-0020/audit.json].

### 2. Raw data
There is none. There is no `results/` directory, no per-item rows, no sanity-test output and no `metrics.json`. No numbers can be recomputed [OBS:results_inbox/E-0020/exec_report.md]. The executor's report and the absence of raw data agree: the engine refused the run before anything executed.

### 3. Applying the decision rule as written
Under the prereg, a failed sanity test or a missing result gives outcome I (inconclusive) for both claims. So C-0038 and C-0046 stay `hypothesized`. The registered secondary readings also stay unmeasured:
- the json_kv near-miss share (C-0079 / C-0055);
- the rival-value share (C-0043);
- C-0077's prediction that banded draws lose by more than 5 points on median.

I see no reason to change the rule itself.

### 4. Deviations from the prereg and their impact
The only deviation is total: the run did not happen. It is worth recording how the error got through. The prereg named the panel as an input and also said that "its head and tail are in the bundle". In the same paragraph it admitted the design session could not list the panel directory, and it delegated the fallback ("rebuild it with `e0013_prep.py ... --max_m 100`") to the executor [OBS:results_inbox/E-0020/prereg.md]. The engine's input preflight runs before the executor and treats every path on the `- Inputs:` line as must-exist, so the conditional fallback could never fire [INFER]. The lesson for the redesign: **an input that may not exist must be produced by a step of the experiment, not listed as an input.**

### 5. Why the file is missing: candidate explanations

| Explanation | Strength | Cheapest check |
|---|---|---|
| (a) E-0013 only ever built the pilot-size panel (10 clusters per task, 60 items, the size used in its timing pilot, per C-0077), never the 100-cluster panel. | Strong. E-0013 stopped after its pilot [OBS:knowledge/claims.jsonl C-0077, C-0078]. | `ls` of `E-0013/results/panel/` and `E-0013/results/` (seconds, login node) |
| (b) The panel exists but was moved to `/data-store1/leesangjun/SSD/SJ/actquant_rloop/E-0013/` under the charter's rule that result files above about 50 MB go there with a pointer file. 600 items with 16K-token contexts are tens of MB. | Plausible [INFER] | `ls` of that SSD directory and a grep for a pointer file in `E-0013/results/` |
| (c) The other listed inputs are also missing: `fresh_keys.json`, `cluster_map.json`, `split.json`, `frame.json`, `pilot/`. | Unknown. The engine reports the first missing path, and the design session never verified the others either. | The same `ls` |

Explanation (c) matters most. If `split.json` or `fresh_keys.json` is missing, the panel cannot be rebuilt with the same reserved-cluster split. The redesign would then need to regenerate the fresh/reserved split first and say so, which costs CPU time only.

### 6. Does the design still deserve to run?
Yes. The question is still the charter §8 test at equal memory, and it is still the only path to a verdict-scored, metric-free pool:
- No uniform sample has ever been verdict-scored (C-0004).
- The five archived knapsack-independent arms cannot beat the knapsack even with oracle selection (C-0003).
- The PI directives require a retrospective oracle bound before any new selector proposal, and this pool would supply one.

One weakness should be fixed during the redesign. I am stating it separately and not changing the locked rule silently:
- **The C-0046 refutation is exposed to the winner's curse.** The prereg itself estimates the six-task paired standard error at about 1.8 points. That means a draw that is truly 2 points worse reads as "≥ 0" about 13% of the time.
- If most of the 20 draws per budget sit 1–3 points behind, two noise winners are not unlikely. The cluster bootstrap redraws items from the same panel, so it only partly protects against this [INFER].
- **Counter-proposal:** keep "W ≥ 2, reproduced in ≥ 80% of resamples" and add a held-out check. Split the clusters into two halves with a seed fixed in the prereg. A draw counts as a winner for the C-0046 refutation only if its mean difference is ≥ 0 on both halves.
- This adds no constant or margin and no compute. It does weaken power somewhat, so the redesign must restate P(refute C-0046 | 10% prevalence) under the new rule.

### 7. Queued experiments
This thread has nothing queued or pending (`queued: []`, `mine_pending: []`). E-0021 is running and belongs to another thread (T12, grid comparator memory cap), so it is untouched. There is nothing to cancel.

## Open questions
1. **Is the panel missing, or just elsewhere?** Cheapest check: `ls` the E-0013 results directory and the SSD directory (seconds, no compute). The answer decides between "depend on existing files" and "build them in step 0".
2. **Do `split.json` and `fresh_keys.json` exist?** If not, the fresh/reserved split must be regenerated before the panel is built. That should be a CPU job of minutes and must not touch any verdict-scored item.
3. **Is `e0013_prep.py --max_m 100` deterministic?** Cheapest check: build it twice on CPU and compare sha256 hashes. Add this as a sanity test in the redesign.

## Ranked shortlist
1. **Redesign E-0020 with panel construction as step 0** (CPU only: build the 100-cluster panel from the frozen split, hash it, run a determinism check). Then run the unchanged band sampling and scoring, about 26 A100 GPU-hours. It remains the cheapest decisive test of C-0038 versus C-0046 and the generator-versus-selector question C-0011.
2. **Add the split-half winner condition** to the C-0046 refutation row, with recomputed power. No extra compute; it removes a noise-winner false refutation.
3. **Keep the json_kv typology as a registered secondary** (C-0055, C-0043, C-0079). No extra GPU.

## Knowledge updates

```claims-jsonl
{"op":"update","id":"C-0038","status":"hypothesized","notes":"Iter 58 A: E-0020 (band-uniform sample within 0.05 GiB below 5.155 and 5.762 GiB versus the knapsack) was not run because its input panel /NAS/SJ/actquant/rloop/experiments/E-0013/results/panel/panel_items.jsonl did not exist at the engine's pre-run check; 0 GPU-hours, no data, outcome I. The claim stays untested; a redesign builds the 100-cluster panel inside the experiment."}
{"op":"update","id":"C-0046","status":"hypothesized","notes":"Iter 58 A: E-0020 produced no data (missing input panel, 0 GPU-hours), so the claim stays untested. Proposed for the redesign: count a draw toward the refutation threshold only if its six-task mean difference from the knapsack is at least zero on both of two preregistered random halves of the panel clusters, to guard against noise winners when the paired standard error is about 1.8 points."}
{"op":"update","id":"C-0079","status":"observed","notes":"Iter 58 A: its prediction (at least half of json_kv failures of banded draws share the correct value's first 8 characters) was not checked because E-0020 did not run; still rests on the 13 pilot failures only."}
{"op":"update","id":"C-0077","status":"observed","notes":"Iter 58 A: its prediction (median banded-draw deficit above 5 points) was not checked because E-0020 did not run."}
```

No literature searches were run in this stage, so there are no refs, searches or matrix rows. No graveyard entries: no idea was killed, only an execution was blocked.

```threads
threads:
  - problem: C-0011
    key_hypothesis: C-0038
    key_solution: null
    why: "Whether random allocations at full memory ever match the knapsack decides between building better selectors and pivoting to the search space; the test is designed but has not run yet."
```

~~~brief
**What changed.** Nothing about the science: the random-allocation test E-0020 never ran, because the frozen item panel it needed was not on disk.
**Question.** How often does an allocation drawn at random from those that use nearly the whole memory budget (within 0.05 GiB below 5.155 and 5.762 GiB) score at or above the knapsack on fresh items?
**Result.** No answer yet. The engine checked the inputs before launching and found the 100-cluster panel file from the earlier experiment E-0013 missing. No GPU time was spent. The design had said "rebuild the panel if missing", but that fallback could not run because the input check comes first. Most likely only the small 10-cluster pilot panel was ever built, or the large file was moved to the SSD storage area behind a pointer file.
**Why we think so.** Engine and audit records only. No experimental evidence exists either way for C-0038 (at least 10% of such random allocations match the knapsack) or C-0046 (at most 1% do).
**What would prove it wrong.** Unchanged: no winner at either budget refutes the 10% hypothesis; two or more reproducible winners at one budget refute the 1% hypothesis.
**Disagreements.** None yet; the other model reviews at the next gate. One model suggests also requiring each winner to hold on both halves of the item panel, to avoid counting lucky noise as a win.
**Next.** Redesign: build and fingerprint the panel as a CPU step inside the experiment (minutes), then run the same test, about 26 A100 GPU-hours.
~~~

~~~research-md
# Mixed-precision search for long-context models — research overview
## Problem
We want a benchmark-free way to choose weight precision, key/value cache precision and ThinK pruning under a memory budget on Qwen3-8B at 16K context, so that the chosen allocation beats both a knapsack and a grid search. The knapsack beat our best prose-fidelity pick, s0le, by 0.87 eight-family macro points at 5.155 GiB (paired 95% interval +0.11 to +1.60) and by 1.06 at 5.762 GiB (+0.38 to +1.75). Every fidelity-to-16-bit reading tried so far ranks the knapsack behind at both budgets. This thread asks the prior question: does a random allocation pool that uses the full budget contain knapsack-level allocations at all, that is, is the problem the generator or the selector?
## What is established
- Perfect selection among the five archived knapsack-independent configurations still loses to the knapsack, by 1.01 and 0.92 macro points at 5.155 and 5.762 GiB (C-0003, archived verdicts).
- No metric-free random sample has ever been scored on the verdict benchmarks (C-0004).
- Shuffle agreement as a metric (C-0042) is refuted by audited synthetic probes (E-0012, E-0015). The decision-subspace error metric (C-0039) is killed.
- Observations from the E-0013 pilot (one random draw per budget, 60 fresh items, not banded to the budget):
  - The draws lost heavily: 0.533 versus 0.750 at 5.155 GiB and 0.617 versus 0.783 at 5.762 GiB (C-0077).
  - Most of their json_kv errors were corrupted copies of the right value (C-0079).
  - Uniform draws at 5.762 GiB use only about 5.3 GiB (C-0078).
  - These are small-sample observations, not tested hypotheses.
## Current hypotheses
- **C-0038 (at least 10% of random full-budget allocations tie or beat the knapsack) versus C-0046 (at most 1% do).** Both are hypothesized and untested.
  - The test is E-0020: 20 draws per budget, sampled within 0.05 GiB below the budget, scored against the knapsack on 100 fresh items per task, about 26 A100 GPU-hours.
  - It did not run, because the frozen item panel it named was missing at the engine's pre-run check (0 GPU-hours spent).
  - A redesign builds the panel inside the experiment. It also proposes that a draw count as a winner only if it holds on both halves of the items, to avoid counting noise as wins.
- **Retrieval-failure ideas.** C-0055 (near-miss copy after finding the right record) and C-0043 (record collision) rest on reasoning plus the small pilot observation C-0079. The banded sample measures their failure shares at no extra cost. C-0056 (retrieval contributes little at the target budgets) has audited numbers in its favour, but no preregistered threshold.
## Tried and dropped
- Reweighted divergence, margin and spectral selectors.
- Total centred-logit error.
- Synthetic retrieval selectors.
- Shuffle agreement.
- The decision-subspace projection metric.
- The unbanded random sample at 5.762 GiB: it compared allocations with about 0.45 GiB less memory.
## Open questions and next step
Does any allocation that spends the budget beat the knapsack? We don't know yet. First, list the E-0013 results and storage directories (seconds) to learn whether the panel exists elsewhere. Then redesign E-0020 with panel construction as its first step and queue it, about 26 A100 GPU-hours. Its pool would also give the first oracle headroom bound for any future selector.
~~~

## Vote
E-0020 has no result: the engine marked it infeasible because its input file was missing, and it used 0 GPU-hours. The prereg's rule then says to redesign (D), not to propose new ideas (P), because the idea was not shown to be the problem. Nothing else in the ledger answers C-0038 versus C-0046. The redesign is cheap: list the directories, build and hash the panel as a CPU step, and add the split-half winner condition. Afterwards the experiment costs the same as before, about 26 A100 GPU-hours. This thread should stay high priority, because its outcome decides between investing in selectors and the charter §8 pivot to the search space.

```vote
next: D
focus: [C-0038, C-0046]
reason: "The random full-budget allocation test E-0020 never ran because its item panel file was missing (0 GPU-hours spent); redesign it so the experiment builds and fingerprints the panel itself, then run the same test of C-0038 (at least 10% of random allocations match the knapsack) versus C-0046 (at most 1% do), about 26 A100 GPU-hours."
est_cost_gpu_h: 26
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