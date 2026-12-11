I reviewed the precision-profile proposal against the gate review, the claim ledger, and the archived inputs. The counting argument holds, and a read-only check confirmed that corrected grid and the project’s existing search pick are legal members of the sampling band at both memory caps. The evidence supports a CPU diagnostic of candidate coverage. Whether changing the sampling law improves answer quality remains open. [OBS:draft.md] [OBS:review.md] [OBS:knowledge/claims.jsonl] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/prep/] [INFER]

```response
- id: I1
  issue: "The proposed sampling law changes coverage, but the draft provides no mechanism linking profile counts to scored decisions."
  decision: alternative
  reason: "Adopt the CPU comparison as a diagnostic. Rare incumbent profiles would establish undercoverage of those profiles, while common incumbent profiles would weaken that specific explanation. Neither result warrants a GPU run by itself."
  changed: "Replaced the GPU preregistration with a CPU-only diagnostic targeting C-0094. Removed the proposed claim addition under C-0113, which the ledger already assigns to the shared-key-scale hypothesis."
- id: I2
  issue: "The proposed GPU comparison is expensive and has limited ability to establish a practical gain."
  decision: alternative
  reason: "A smaller GPU comparison against grid and knapsack would measure hindsight headroom, but it would lose the matched sampling-law comparison needed to attribute that headroom to profile weighting. The CPU diagnostic resolves the narrower coverage premise first."
  changed: "Replaced the GPU allocation arms, second-panel scoring, bootstrap, and binary outcome flags with a continuous profile-rarity measurement at both caps and a zero GPU-hour budget."
- id: I3
  issue: "Random layer placement confounds interpretation of a negative result about precision counts."
  decision: alternative
  reason: "Restrict the conclusion to the sampling probability of role-count profiles. A depth-spread correlation from 20 archived draws per cap would remain descriptive and would leave the placement mechanism unresolved."
  changed: "The diagnostic decision table limits every outcome to incumbent-profile coverage. It makes no status change about downstream quality or placement."
```

## Analysis

### C-0094 — What limits fixed-cost joint compression search?

In E-0022 (audited band-uniform sampling), the best of 20 allocations per cap trailed intact knapsack by 13.8 six-task percentage points at 5.155 gibibytes (GiB) and 3.7 points at 5.762 GiB on the first diagnostic panel. E-0023 (audited hard-cap baseline comparison) measured corrected grid minus knapsack at −0.33 and +0.50 points, respectively, on 100 paired questions per task. Both intervals included zero. These comparisons used Qwen3-8B at 16,384 tokens and one greedy decoding run per allocation. The E-0022 maximum bounds what any selector could have achieved with those draws on that panel. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0022/] [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/]

A precision-count profile records how often each legal setting occurs within each weight-projection or cache role. For a role repeated across \(L\) layers, a profile with counts \(h_j\) has \(L!/\prod_j h_j!\) placements. On the verified frame, option costs are constant across depths within a role. Conditioning on the memory band therefore preserves the multiplicity weighting among feasible profiles. The natural diagnostic is to ask how often the existing generator samples profiles at least as rare as those reached by corrected grid and the project’s existing `s0le` search. [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013_frame.py] [OBS:/login2-data/leesangjun/SJ/actquant/search/tests/rloop/e0013b_frame.py] [INFER]

The read-only preflight found zero illegal options in all four reference allocations. At 5.155 GiB, corrected grid and `s0le` had 1,812,766 and 4,608,382 bytes of cap slack. At 5.762 GiB they had 11,171,141 and 4,386,629 bytes of slack. All four fit the original 0.05 GiB bands under the frame’s byte model. No rarity percentile or new downstream score was computed. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0023/results/prep/] [OBS:/login2-data/leesangjun/SJ/actquant/search/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv]

The closest project comparison is E-0022, which sampled complete placements. *EvoPress: Accurate Dynamic Model Compression via Evolutionary Search* uses whole-model evolutionary search for nonuniform compression and reports interactions between compression choices. *Single Path One-Shot Neural Architecture Search with Uniform Sampling* establishes uniform path sampling as a precedent in architecture search. The verified papers provide context for comparing sampling units. Evidence connecting equal weighting of role-count profiles to scored long-context answers remains absent. [OBS:draft.md] [FACT:arXiv:2410.14649] [FACT:arXiv:1904.00420] [EvoPress](https://arxiv.org/abs/2410.14649) · [Single Path One-Shot NAS](https://arxiv.org/abs/1904.00420)

### C-0110 — Trace wrong-record suffixes in lookup outputs

E-0029 (running archived-output census) already tests whether a failed lookup output contains a marker unique to the target record and a suffix unique to a different record in the same prompt. The strict join distinguishes identifiable splices from ambiguous matches and requires verification of the original prompt tokens. The census can establish output provenance within eligible archived rows. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/prereg.md]

### C-0111 — Check answer completion before cap hits

The same E-0029 census replays the frozen task scorer on full outputs and on prespecified earlier boundaries in wrong outputs that hit the generation cap. A verified earlier correct answer establishes an observed correct-then-overlong output. Zero eligible cases is interpretable only with the scorer replay and monotonicity checks. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/prereg.md]

## Convergent

The draft and review agree that sampling complete placements favors count profiles with many placements, and that the downstream effect of changing those weights is speculative. They also agree that any verdict-based pool maximum would measure headroom for the tested draws. A deployable procedure would need a benchmark-free way to recover that headroom. [OBS:draft.md] [OBS:review.md] [INFER]

## Divergent

- **Draft.** Calibration sampling noise and stable calibration misordering remain distinct explanations. Once a pool shows practical headroom, disjoint full-document calibration panels can distinguish changing picks from a repeatable preference for a weaker allocation. Ordinary question-sampling noise can also inflate a hindsight pool maximum. [OBS:draft.md] [INFER]
- **Review.** The projected uncertainty across the original 80 comparisons and the archived 3.7-point deficit make a decisive positive result unlikely. The proposed 7–9 GPU-hour alternative would reduce the number of contrasts, while relying on historical uniform results from a different question panel. [OBS:review.md] [INFER]

## Conflicts

The draft favored scoring two frozen pools on the second panel. The review favored a rarity screen followed, if warranted, by a single-cap GPU test. The cheapest resolving action is to measure the reference profiles’ rarity under the exact-band placement sampler. This costs zero GPU-hours and up to one hour of CPU wall time. A rare profile would justify asking what its placements preserve. A downstream test would still need a mechanism and a contemporaneous matched rival. [OBS:draft.md] [OBS:review.md] [INFER]

## Dropped

- The profile-uniform GPU ticket is withdrawn. Its oracle endpoint could establish headroom for a locked pool, while the link to scored decisions and the contribution of layer placement would remain unresolved. The draft identifier `C-0113` already belongs to the hypothesis that shared key-cache packing reverses allocation order. [OBS:review.md] [OBS:knowledge/claims.jsonl] [INFER]
- The review’s tenth-percentile automatic kill is dropped. Two reference allocations can test whether the known references occupy scarce profiles. Their positions cannot rule out useful scarce profiles elsewhere in the space. [OBS:review.md] [INFER]

## Open questions

How much placement-uniform probability falls on profiles at least as rare as the two reference profiles at each cap? If the references are rare, which depth-specific operations does their placement preserve, and could a benchmark-free rule identify that property? [INFER]

## Ranked shortlist

1. **Measure reference-profile rarity under the audited placement law.** This tests the immediate coverage premise with zero GPU-hours. [INFER]
2. **Use the running archive census for suffix provenance and early-correct cap hits.** One existing ticket covers both requested supporting tasks. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/prereg.md]
3. **Revisit calibration repeatability when a pool has credible downstream headroom.** Independent full-document panels can then distinguish unstable choices from stable misordering. [INFER]

## Knowledge updates

```refs-jsonl
{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search"}
{"id":"arXiv:1904.00420","title":"Single Path One-Shot Neural Architecture Search with Uniform Sampling"}
```

```searches-jsonl
{"query":"https://arxiv.org/abs/2410.14649","where":"arXiv","purpose":"Verify the draft's closest dynamic-compression search precedent and exact current title.","found":[{"id":"arXiv:2410.14649","title":"EvoPress: Accurate Dynamic Model Compression via Evolutionary Search","relevance":"high","note":"The current record describes evolutionary search and reports interactions among compression decisions."}],"conclusion":"The paper supports whole-model search as a precedent and does not establish downstream benefits for uniform sampling of feasible role-count profiles."}
{"query":"https://arxiv.org/abs/1904.00420","where":"arXiv","purpose":"Verify the gate review's uniform-sampling precedent.","found":[{"id":"arXiv:1904.00420","title":"Single Path One-Shot Neural Architecture Search with Uniform Sampling","relevance":"partial","note":"The paper uses uniform architecture paths during supernet training, including for mixed-precision search spaces."}],"conclusion":"Uniform path sampling is a verified precedent for defining the sampling unit."}
```

~~~prereg
# Preregistration — Are incumbent precision profiles rare under placement sampling?

Complete allocations that share precision counts can have very different layer assignments. Compare the count profiles of corrected grid and the existing benchmark-free search pick with the distribution induced by the audited uniform placement generator. The result tests whether the generator undercovers profiles known to be reachable by structured searches.

- Type: diagnostic
- Target claims: C-0094 (what limits fixed-cost joint compression search)
- Code change: small
- Depends on: none
- Size: Two fixed references per cap, 20 archived allocations per cap, and 4,096 independent accepted Monte Carlo placements per cap with replacement, from separate NumPy PCG64 streams seeded 8605155 and 8605762. For a profile-rarity percentile near 10%, the binomial standard error is about 0.47 percentage points, and its worst-case value is 0.78 points. Use 10% as a descriptive reference and report uncertainty near that reference.
- Inputs: Let `S=/login2-data/leesangjun/SJ/actquant/search` and `X=/login2-data/leesangjun/SJ/actquant/rloop/experiments`. Verified present are `S/tests/rloop/e0013_frame.py`, `S/tests/rloop/e0013b_frame.py`, `S/config/qwen3.json`, `S/save/awq_table/2611231600_Qwen3-8B_awq_kivi_think_w234k234v234_g128r128_sk8_t16384_s0le/archs.csv`, `X/E-0023/results/prep/cfg_grid344.json`, `X/E-0023/results/prep/cfg_grid89.json`, `X/E-0022/results/draws/cfgs_band_5.155.json`, `X/E-0022/results/draws/cfgs_band_5.762.json` and `/login2-data/leesangjun/sbatch/actquant/cpu_job.sh`.
- Start from: Reuse `components`, `memory`, and `arch_key` in `e0013_frame.py` and `BandFrame.draw` in `e0013b_frame.py`. Implement the census in a new `tests/rloop/t13_profile_diagnostic.py`. Select the unique `s0le` row by numeric `budget`.
- One-item command: `bash /login2-data/leesangjun/sbatch/actquant/cpu_job.sh "python3 -u tests/rloop/t13_profile_diagnostic.py --cap 5.762 --smoke --out /tmp/t13_profile_diagnostic_smoke.json"`
- Expected fields: Smoke runs the synthetic fixture, profiles corrected grid at 5.762 GiB, and verifies one accepted sample. Emit cap and actual bytes, profile counts by role, log multiplicity, architecture hash, band validity, and fixture status.
- Question: Under uniform placement in each original 0.05 GiB band, how often is a sampled allocation’s count profile at least as rare as each reference profile?

## Machine-readable predictions

```predictions
- claim: C-0094
  metric: rarity_percentile
  group: corrected_grid_5_762
  direction: below
  threshold: 0.10
  why: "Corrected grid occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity."
- claim: C-0094
  metric: rarity_percentile
  group: s0le_5_762
  direction: below
  threshold: 0.10
  why: "The existing benchmark-free pick occupies a low-mass profile at 5.762 GiB if fewer than one in ten placements in that band have a profile of equal or lower multiplicity."
```

## Hypotheses under test & predictions

If profile weighting undercovers the particular profiles reached by structured search, both references should have low rarity percentiles at the primary 5.762 GiB cap. A mixed result limits that explanation to one reference. Common reference profiles weaken that explanation and leave both placement effects and other profiles open.

## Design

- **Manipulated variable.** None. Compare fixed reference profiles and archived uniform draws against newly simulated placements from the audited sampler.
- **Controls and baseline.** Reconstruct the same model, legal options, context length, byte model, and integer band edges as E-0022. Verify role-wise option and cost identity across layers and confirm exact bytes after accepting each sample. Corrected grid is the primary structured reference and `s0le` is a second reference. No benchmark outcomes enter the census.
- **Known-answer test.** For three binary layers with a toy band retaining counts zero and one, enumerate the four legal placements. Verify profile masses \(1/4\) and \(3/4\), and rarity percentiles \(1/4\) and \(1\), including equal-multiplicity placements. Verify exact inclusion at both band edges and rejection one byte outside.

## Metrics

- **Primary.** Estimate \(P_{\mathrm{placement}}[M(H)\leq M(h)]\) for each reference, with pointwise 95% Wilson intervals. \(M\) is the product of multinomial placement counts across roles. Compare exact integer multiplicities to handle ties.
- **Secondary.** Report each archived draw’s percentile, all reference and draw byte slack, accepted and proposed sample counts, seeds, and input hashes. Report both caps, with 5.762 GiB primary. The existing audited score comparisons supply downstream context.

## Decision rule

| Outcome | Interpretation | Claim action | Next stage |
|---|---|---|---|
| Both primary upper bounds below 10% | The generator places little mass on profiles at least as rare as either incumbent’s. | Keep C-0094 open and record the coverage observation after audit. | A, then P to seek a theory connecting a prospective proposal rule to scored decisions. |
| Both primary lower bounds at or above 10% | Scarcity of these two incumbent profiles is a weak explanation for the uniform-pool deficit. | Keep C-0094 open and retire this rationale for the proposed sampler. | A, then P if a distinct coverage mechanism is available. |
| Mixed or threshold-overlapping estimates | The result is reference-specific or imprecise at the descriptive cutoff. | Report continuous estimates and keep C-0094 open. | A. |
| Invalid input, known-answer failure, or incomplete estimates | The diagnostic is unresolved. | No status change. | A for the execution report, then D if recoverable. |

## Budget

- Max GPU-hours: 0.
- Max wall-clock: 1 hour of CPU execution, excluding queue wait.

## Pseudocode

```text
run known-answer fixtures and validate the frame and reference files
for each cap, compute exact role-profile multiplicities of references and archived draws
sample 4096 accepted placements with replacement and verify their exact bytes
compute rarity percentiles and intervals, then emit diagnostics and input hashes
```
~~~

~~~brief
**What changed.** The gate review narrowed the precision-profile proposal to a CPU check of whether ordinary random sampling seldom reaches profiles like those found by corrected grid and our existing search.

**Question.** Does counting every layer assignment equally make the precision counts reached by structured searches unusually hard to sample?

**Result.** Some precision counts allow many more layer assignments than others, so ordinary sampling favors them. Both reference allocations fit the original memory band at 5.155 and 5.762 gibibytes. We do not know yet where their profiles rank in the sampling distribution.

**Why we think so.** The sampling bias follows from counting assignments. In E-0022 (audited uniform sampling), the best of 20 draws at 5.762 gibibytes trailed intact knapsack by 3.7 points across six tasks. Connecting that deficit to precision counts is still reasoning only.

**What would prove it wrong.** If both reference profiles are common at 5.762 gibibytes, their scarcity cannot explain why the sampled pool fell short of those references.

**Disagreements.** One model proposed scoring two new pools. The other proposed checking profile rarity first. The revised plan measures rarity and leaves answer quality open.

**Next.** Estimate the reference profiles’ rarity in up to one hour of CPU time and zero graphics processing unit hours. An existing archive census covers wrong-record suffixes and answers completed before the generation cap.
~~~

~~~research-md
# What limits fixed-cost joint compression search?

## Problem

C-0094 (what limits fixed-cost joint compression search) asks whether a long-context language model loses downstream accuracy because search generates weak candidates, because calibration choices fluctuate, or because a stable calibration objective favors weaker allocations. Each candidate assigns weight precision, key and value cache precision and grouping, and channel pruning under a hard memory cap.

## What is established

E-0021 (audited grid replay) identified legal grid winners at 5.155 and 5.762 gibibytes. E-0023 (audited grid-versus-knapsack comparison) measured corrected grid minus knapsack at −0.33 and +0.50 six-task percentage points, respectively, using 100 paired questions per task and one greedy decoding run per allocation. Both intervals included zero.

E-0022 (audited uniform sampling) found that none of 20 allocations drawn per cap reached intact knapsack on the first diagnostic panel. The best draws trailed by 13.8 points at 5.155 gibibytes and 3.7 points at 5.762 gibibytes.

E-0025 (audited task-specific selection) tested C-0096 (task-specific gains transfer to new questions). At 5.762 gibibytes, separate task winners from the 20 draws gained four points over one common choice on 50 selection questions per task. They lost three points on 50 held-out questions per task, with an approximate 95% interval from −6.26 to +0.26 points. The locked choices failed the two-point transfer prediction.

E-0024 (audited trial-size planning) estimated that a later locked trial would need 423 and 221 independent questions per task at the respective caps for 80% planned joint power to detect a true two-point lead, conditional on archived baseline variances.

## Current hypotheses

Candidate coverage remains open. A precision-count profile records how many layers in each role receive each legal setting. A profile that can be assigned to layers in more ways receives more probability under ordinary placement sampling. Counting establishes that difference in probability. Whether it hides useful allocations is unknown. The proposed CPU diagnostic estimates how often uniform sampling reaches profiles at least as rare as corrected grid and the existing benchmark-free search pick.

C-0032 (calibration draw changes paired advantage) remains a separate hypothesis in another thread. Stable calibration misordering is also possible. Independent full-document calibration panels would distinguish unstable choices from a repeated preference for a weaker allocation once a pool shows credible downstream headroom.

## Tried and dropped

The held-out test retired task-specific selection from the tested uniform pool at the primary cap. Earlier work closed calibration-uncertainty tiebreaking and additive rate-distortion guidance. The proposed graphics processing unit comparison of randomly placed profile pools was withdrawn at review because its hindsight result could leave both the role of layer placement and benchmark-free selection unresolved.

## Open questions and next step

We do not know yet whether corrected grid or the existing search pick has rare precision counts. The cheapest check compares their profiles with the audited placement sampler at both caps, using up to one hour of CPU time. E-0029 (running archived-output census) already covers C-0110 (wrong-record lookup suffixes) and C-0111 (answer completion before a generation cap). Its results can refine the account of failures in the archived runs.
~~~

The diagnostic can run before this thread analyzes whether the reference profiles are rare. The running archive census already covers both output tasks. [OBS:/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0029/prereg.md] [INFER]

```vote
next: A
focus: [C-0094]
reason: "Analyze the CPU diagnostic for C-0094 (what limits fixed-cost joint compression search) to determine whether ordinary placement sampling seldom reaches the precision-count profiles of corrected grid and the existing benchmark-free pick."
est_cost_gpu_h: 0
unresolved_fatal: []
kill: []
park: []
kill_direction: false
exploration_exception: false
calibration_passed: null
split: []
priority: normal
escalate: false
escalate_reason: ""
```