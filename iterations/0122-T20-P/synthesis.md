## Summary

The final design for C-0136 (whether a shared value error, one value row read by four query heads, can make an independent-head screen discard the better equal-memory allocation) now rests on two experiments:

1. A zero-GPU check of whether any independent-head value screen is active in the non-knapsack search code.
2. A conditional matched-memory test of screen disagreement on complete answers.

I accepted all three review issues. The ratio-only replay is withdrawn. The reviewer's counterexample is right: with identical sibling attention rows and identical W_O slices, the coherence ratio equals G whether the attention is diffuse or sharp, so sharpness alone gives no kill threshold [INFER]. I could not open the search directory from this session (shell permission), so the code facts below come from the reviewer's reading and are unverified here. The check in E-A is what settles them. I am not confident that C-0136 changes any real decision. C-0094 and C-0137 stay with T13 and T15, and I add nothing to them.

## Analysis

**Response to the review.**
- **I1.** Granularity is a fact about the code, so the draft's tabulation of knapsack allocations is dropped; the knapsack stays an unchanged comparator. The review reports that the layer-wise knapsack and the stage-two search both evaluate complete candidates through the model, and so already include cross-head terms [OBS:review.md]. The trace becomes the zero-GPU prereg E-A. It is a `role: task` claim (C-0142) that gates the main experiment, and it looks only at the non-knapsack run manifests and code.
- **I2.** I accept that a norm replay cannot observe the allocation choice or its consequence. E-B replaces it with the reviewer's matched-memory screen disagreement on fresh complete answers. I changed three details:
  - The alignment control becomes a secondary arm. Alignment attribution only matters if the primary effect exists, and the control is the expensive, new-code part.
  - Pairs come from the s0le search archive (10,520 configs), not from the knapsack. The pool is capped at 400 configs per cap.
  - I do not require two pairs to agree on every item. Each pair is a separate unit, and both must pass.
- **I3.** The overlap-weighted metric is killed (G-0069 and G-0070 already record the same two target directions). Any deployable metric needs a prospective equal-cost selection trial first. I do not design that now.

**Closest prior work, with the exact delta.** arXiv:2612.04275 ("Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization") combines projected query-head outputs before scoring key regroupings, with cached values held fixed [FACT:arXiv:2612.04275]. arXiv:2610.03027 ("Tailoring the Quantization Space for 1-Bit KV Cache Compression") gives the independent-head projected value-error criterion in Appendix C [FACT:arXiv:2610.03027]. The delta is a head-to-head comparison of two screens on complete answers at equal memory. Neither paper does this [INFER].

**If true, who acts.** An external allocator that screens value-cache settings per head, as in the value-error criterion of arXiv:2610.03027, would price KV groups jointly. If the precise null holds under verified exposure, it keeps the cheaper independent-head screen.

**Nearest previous attempts.** G-0114 (head-granular K precision) was closed for low sensitivity spread. G-0069 and G-0070 (propagated attention error) and G-0012 and G-0019 (copy selectivity) are the neighbours for any metric version. E-B tests a choice between screens at fixed pairs. It is not a new metric [OBS:knowledge/graveyard.jsonl].

**Scope check.** Both screens are per-configuration sums over layers, used only to pick which member of a pair to prefer. The claim is about whether they disagree on answers, not about decomposing the loss. The judge is fresh synthetic lookup items. Neither screen uses verdict data. J is not used.

## Open questions

- Does any non-knapsack run in fact use a per-head value screen? E-A settles this at zero GPU cost.
- Will byte-matched pairs on which the two screens disagree exist in the s0le archive? E-B's first step answers this, and if none exist the screens are shown to be decision-equivalent in that pool.

## Ranked shortlist

1. **matched-memory-screen-disagreement (C-0141).** It is the only design that observes both the choice and its answer-level consequence.
2. **layer-granular-pricing-already-coherent (C-0142, task).** It costs zero GPU and decides whether the first one is worth running.

Dropped: coherent-value-error-at-sharp-reads (ratio-only; the reviewer's counterexample defeats its kill threshold). attended-token-value-fidelity becomes the rival readout inside E-B, not a separate test. overlap-weighted-value-error-metric is killed (G-0069 duplicate).

```response
- id: I1
  issue: "Evaluator paths already combine sibling-head responses; no independent-head rejection is shown, and tabulating knapsack allocations exceeds comparator-only use."
  decision: accept
  reason: "Correct on both counts: whole-layer and whole-model evaluation contains cross-head terms, and reading the knapsack's allocations is out of scope."
  changed: "New prereg E-A, a zero-GPU trace of value-option admission in non-knapsack runs, now gates E-B through Depends on. The knapsack allocation tabulation is removed. New task claim C-0142 replaces the standalone layer-pricing hypothesis."
- id: I2
  issue: "A ratio-only replay cannot decide allocation ranking; identical diffuse attention yields maximal coherence."
  decision: alternative
  reason: "The counterexample is correct, since identical rows and identical W_O slices give rho = G for any attention row. I adopt the matched-pair design but make the alignment-control arm secondary, because it needs new code and only matters if the primary effect exists."
  changed: "New prereg E-B with win and kill rows on paired exact-match difference, the pair pool fixed from the s0le archive, and a secondary alignment-control arm. New claim C-0141. The sharp-versus-diffuse thresholds are removed."
- id: I3
  issue: "The overlap-weighted metric's retrospective success criterion repeats the two directions the retired propagated attention-output metric already obtained."
  decision: accept
  reason: "G-0069 and G-0070 already contain the same two target directions, so the metric adds nothing that can be tested."
  changed: "overlap-weighted-value-error-metric is removed from design and recorded in the graveyard. No claim is added for it."
```

```claims-jsonl
{"op":"add","id":"C-0141","kind":"hypothesis","title":"Joint value screen beats independent-head screen","statement":"Among byte-matched pairs of intact joint weight, cache and pruning allocations on which an independent-head value-error screen and a joint-head value-error screen choose opposite members, the member the joint screen prefers gives higher complete-answer exact match on fresh lookup prompts, with a signed gold-versus-rival logit margin that moves in the same direction.","status":"hypothesized","evidence":[{"type":"citation","ref":"arXiv:2610.03027"},{"type":"citation","ref":"arXiv:2612.04275"}],"parents":["C-0136"],"predictions":["In each of two frozen pairs, the paired exact-match difference between the joint-screen choice and the independent-head choice is at least 0.05 with a 95 percent interval above zero on 400 fresh lookup items."],"falsified_by":"With shared value exposure verified on the answer prefix, the upper 95 percent bound of the paired exact-match difference is below 0.03 in both frozen pairs.","source":"both","candidate":"matched-memory-screen-disagreement","if_true":"An external mixed-precision allocator that screens value-cache settings per head, as in arXiv:2610.03027, would price KV groups jointly instead; under the null it keeps the cheaper independent-head screen."}
{"op":"add","id":"C-0142","kind":"hypothesis","title":"Current search has no per-head value screen","statement":"No non-knapsack search run in this project applies a per-head value-error screen that excludes an admissible value-cache setting, so independent-head pricing cannot have changed any past allocation choice.","status":"hypothesized","evidence":[{"type":"log","ref":"review.md"}],"parents":["C-0136"],"predictions":["Tracing value-option admission in the run manifests and code finds only whole-layer or whole-model evaluation and no per-head filter."],"falsified_by":"A per-head scoring expression that rejects at least one admissible value-cache option is found in a run manifest or in the code path the run used.","source":"both","role":"task","if_true":"If a per-head filter exists, the allocator comparison in C-0141 addresses a real screening decision; if none exists, C-0136 is parked for layer-granular allocators."}
```

```graveyard-jsonl
{"claim_ids":[],"summary":"Overlap-weighted value-error search metric: score a configuration by value-path output error restricted to positions where sibling query heads co-attend.","reason":"Its retrospective success test repeats the two knapsack-above-s0le directions already obtained by the propagated attention-output error metrics G-0069 and G-0070, so it cannot be distinguished from them.","revive_if":"A prospective equal-cost selection trial design exists in which the co-attention restriction makes a prediction that those metrics did not."}
{"claim_ids":[],"summary":"Coherence-ratio replay at copy steps versus prose, killed if the ratio is at most 1.3 in every layer.","reason":"With identical sibling attention and identical output-projection slices the ratio equals the group size for any attention row, so sharp versus diffuse attention supplies no threshold, and a ratio does not observe an allocation choice.","revive_if":"A design that fixes per-head output-projection alignment and varies only attention overlap, tied to a choice between allocations, is proposed."}
```

```refs-jsonl
{"id":"arXiv:2612.04275","title":"Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization"}
{"id":"arXiv:2610.03027","title":"Tailoring the Quantization Space for 1-Bit KV Cache Compression"}
{"id":"arXiv:2604.11501","title":"Attention-Weighted Value Projection for KV-Cache Compression"}
{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"}
```

```searches-jsonl
{"query":"KV cache grouped query attention shared value distortion output aware quantization angular projected error cross head interference","where":"web","purpose":"novelty of C-0141 and closest work for the shared value error path","found":[{"id":"arXiv:2612.04275","title":"Who Should Share a Scale? Correction-Aware Token Regrouping for Multimodal KV Cache Quantization","relevance":"high","note":"Combines projected query-head outputs before scoring key regroupings; values held fixed."},{"id":"arXiv:2610.03027","title":"Tailoring the Quantization Space for 1-Bit KV Cache Compression","relevance":"high","note":"Appendix C gives the per-head projected value-error criterion."},{"id":"arXiv:2604.11501","title":"Attention-Weighted Value Projection for KV-Cache Compression","relevance":"high","note":"Sums per-head Gram matrices for rank reduction, not for ranking allocations."}],"conclusion":"Joint projected distortion exists in neighbouring work. No located paper compares an independent-head screen with a joint screen on complete answers at equal memory. These results are taken from the review's search, not rerun this session."}
{"query":"grouped query attention KV quantization output projection layerwise sensitivity KVTuner","where":"web","purpose":"layer-wise allocator precedent","found":[{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"high","note":"Layer-wise precision-pair search with pruning and clustering."}],"conclusion":"Layer-wise selection is established; a head-independent failure needs a specific screen that changes which feasible allocation survives."}
```

~~~prereg
# Preregistration — E-A: Is any per-head value screen active in the non-knapsack search?

**In plain words:** Qwen3-8B shares one cached value row among four query heads. If a search screened value-cache settings per head, ignoring interactions between those heads, it could discard a good setting. We read the run manifests and search code of the non-knapsack runs to find out whether any such per-head screen exists. If none does, the shared-error question cannot have changed any past decision and its main experiment is cancelled.

- Type: diagnostic
- Target claims: C-0142, C-0136
- Code change: none
- Depends on: none
- Size: One search procedure; the decision is a yes or no on the existence of a scoring expression, so no seeds are needed. Noise: none.
- Inputs: /login2-data/leesangjun/SJ/actquant/search/search_mckp.py, /login2-data/leesangjun/SJ/actquant/search/second_search_new.py, /login2-data/leesangjun/SJ/actquant/search/baseline_search.py, and the run manifests under /login2-data/leesangjun/SJ/actquant/search/save/awq_table/ for the s0le search (not the knapsack arm). I could not list these from this session, so the engine's input check is the verification.
- Start from: none
- One-item command: none
- Expected fields: per code path, `granularity` (layer | head | whole-model), the `scoring_expression` file and line, and `affected_option` (an example value-cache option it could reject, or null).
- Question: Does any non-knapsack search path score or filter a value-cache option with a per-head term that excludes cross-head interaction?

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0142 (no per-head value screen is active) | Every path found is layer-wise or whole-model; `affected_option` is null | A per-head scoring expression that rejects an admissible option is found |

## Design
- Manipulated variable: none (read-only trace).
- Controlled variables: only s0le and other non-knapsack paths are read; knapsack allocations are not opened.
- Strongest simple baseline: not applicable.
- Model / data: code and manifests only.
- Seeds / independent items: not applicable.
- Known-answer / sanity test: the trace must locate the layer-wise knapsack value measurement in the code (reading code only, without opening its allocations), confirming the trace can find a scoring expression.

## Metrics
- Primary: count of per-head value screens found (0 or more), each with file, line and one affected option.
- Secondary: manifest availability (found | missing).

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| 0 screens found, manifests present | Current pipeline cannot be affected | C-0142 supported (by this audited trace); C-0141 parked | P for other targets |
| at least 1 screen found with an affected option | A real decision exists | C-0142 refuted; C-0141 proceeds | E-B runs |
| manifests missing | Premise unverified | none | E-B runs, premise marked unverified |

## Budget
- Max GPU-hours: 0 (CPU under 1 hour)
- Max wall-clock: 2 h

## Pseudocode
```
for path in [search_mckp.py, second_search_new.py, baseline_search.py] + run manifests:
    find where a value-cache option is scored or admitted
    record granularity, scoring expression (file:line), one affected option or null
```
~~~

~~~prereg
# Preregistration — E-B: Matched-memory disagreement between independent-head and joint value screens

**In plain words:** Two ways of scoring a value-cache setting can disagree: one adds up each query head's error separately, the other adds the heads' errors first and then measures the total. We find two pairs of equal-memory configurations where the two scorers pick opposite members, then check on fresh lookup questions which member answers better. If the joint scorer's pick does not answer better, the independent-head screen loses nothing and the idea is retired.

- Type: poc
- Target claims: C-0141, C-0136
- Code change: new
- Depends on: E-A (promote) — run only if E-A found at least one per-head screen or could not verify the premise (the engine cancels this run otherwise)
- Size: 2 frozen pairs, 400 fresh items each. With an assumed discordance rate of about 15 percent between the two members, the standard error of the paired difference is about 0.019, so the 95 percent interval half-width is about 0.037. That separates the 0.05 win margin from the 0.03 kill margin only marginally; a HOLD is the likely outcome if the true gap is 0.03 to 0.05, and that is acceptable. The discordance rate is an assumption to be re-measured on the first 50 items, and the item count is raised to 600 per pair if it is above 20 percent.
- Inputs: /login2-data/leesangjun/SJ/actquant/search/save/awq_table/bo3/Qwen3-8B_eps_moo4_keep/iter_200.stats (the s0le search archive, 10,520 configs; exists per CHARTER, not re-listed from this session); Qwen3-8B checkpoint and AWQ tables as used by `tests/*.py`; 16 non-verdict calibration documents (not the gov_report documents behind J), built by the run from a public corpus at a fixed seed.
- Start from: tests probe scripts under /login2-data/leesangjun/SJ/actquant/search/tests (the executor picks the one that scores a full config with logits); add hooks that record A_h, the value error and W_O^h per layer.
- One-item command: `python3 -u tests/<probe>.py --config <one archive config> --n 1 --out /tmp/x.json`, to be named by the executor after E-A.
- Expected fields: per item and config: `exact_match`, `gold_minus_rival_logit_margin` before the first divergent token, `split` (calibration | judge); per config: `S_indep`, `S_joint`, `memory_bytes`.
- Rival mechanism: the independent-head screen is sufficient. It predicts the independent-head choice answers as well or better, and that changing alignment at fixed per-head norms adds no margin effect. The joint mechanism predicts the opposite sign on the same items.
- Threshold basis: 0.05 is the smallest gain that would justify an external allocator switching to a joint screen; the kill margin 0.03 sits below that and above half the interval width, so a precise null is distinguishable from noise.
- Question: At equal memory, does the member that a joint-head value screen prefers answer fresh lookup questions better than the member an independent-head screen prefers?

## Machine-readable predictions
```predictions
- claim: C-0141
  role: win
  metric: em_diff_ci_lower_min_over_pairs
  group: joint_choice
  direction: above
  threshold: 0.0
  why: "In both pairs the joint-screen choice beats the independent-head choice with the 95 percent interval above zero."
- claim: C-0141
  role: win
  metric: em_diff_min_over_pairs
  group: joint_choice
  direction: above
  threshold: 0.05
  why: "The smaller of the two paired gains is at least 5 points, the least that would make an allocator switch screens."
- claim: C-0141
  role: kill
  metric: em_diff_ci_upper_max_over_pairs
  group: joint_choice
  direction: below
  threshold: 0.03
  why: "Both pairs exclude a gain of 3 points, a precise null, so the independent-head screen loses nothing."
```

## Hypotheses under test & predictions
| Hypothesis (claim id) | Predicted outcome if true | Predicted outcome if false |
|---|---|---|
| C-0141 (joint screen beats independent-head screen) | Joint choice has higher paired exact match, at least 0.05, in both pairs; logit margin favours it; the aligned control raises the margin more than the equal-norm unaligned control | Differences within about 0.03 of zero or negative; no alignment effect |

## Design
- Manipulated variable: which member of a frozen byte-matched pair is run (the one chosen by the joint screen or the one chosen by the independent-head screen). Secondary: alignment of the injected value error at fixed per-head norms.
- Controlled variables: memory (byte-matched to within 0.1 percent), calibration inputs, candidate pool and evaluation count for both screens, the fresh items, decoding settings, GPU type (A100-80GB).
- Strongest simple baseline: the independent-head choice, which costs the same. Rival readout on the same prefixes: the attended-token value-error readout (reconstruction error of the gold token's value row).
- Model / data: Qwen3-8B at 16K. Pool of 400 archive configs within 1 percent of the 5.155 and 5.762 GiB caps. The knapsack is not used. Judge items: 400 synthetic key-to-value lookup prompts per pair, generated by a fixed seed and not drawn from HELMET or LongBench.
- Seeds / independent items: 400 items per pair (see Size). Calibration is run with two independent draws, and a pair counts only if both screens keep the same call on both draws.
- Known-answer / sanity test: plant a pair with value bits 2 versus 8 in the layers that carry the answer; the 8-bit member must beat the 2-bit member by at least 0.20 exact match. Tolerance: 0.05.
- Verification gate: before scoring, check that the layers where the two members differ in value bits are read on the common answer prefix; otherwise the pair is ineligible.
- Secondary arm: on the first 100 items, add a norm-matched error whose per-head projected contributions are aligned versus orthogonalised, and report the margin difference.

## Metrics
- Primary: paired exact-match difference, joint choice minus independent choice, per pair, with a 95 percent bootstrap interval clustered by item.
- Secondary: signed gold-versus-rival logit margin before the first divergent token; the attended-token readout; the alignment-control margin difference.

## Decision rule (outcome → next action)
| Outcome | Interpretation | Claim status change | Next stage |
|---|---|---|---|
| Win rows met in both pairs | Joint screening preserves better answers; design a prospective equal-cost selection trial | C-0141 promoted | P (solution proposal) |
| Kill row met | Independent-head screen is sufficient in this pool | C-0141 killed | S2 re-scan |
| Neither | Effect between 0.03 and 0.05 or too noisy | C-0141 held; one redesign allowed | D |
| No eligible pair exists | Two screens are decision-equivalent in the pool | C-0141 parked | P for other targets |

## Budget
- Max GPU-hours: 12 (about 3 on L40S for the screens, about 8 on A100 for the answer runs)
- Max wall-clock: 24 h including queue waits

## Pseudocode
```
screens: for each of 2 calibration draws, record A_h, dV, W_O^h on 16 calibration docs;
         S_indep = sum_g sum_h ||W_O^h A_h dV||^2 ; S_joint = sum_g ||sum_h W_O^h A_h dV||^2
pairs:   from the 400-config pool pick 2 pairs, byte-matched, whose screens disagree on both draws
verify:  value layers that differ are read on the answer prefix; else drop the pair
freeze:  write pair ids to disk before any judge item is scored
judge:   for each pair and fresh item, run both members, store exact_match and margin
stats:   paired difference and clustered bootstrap CI per pair; write metrics.json
```
~~~

~~~brief
**What changed.** The question about shared value errors (C-0136) now has a decisive test design that compares two ways of scoring value settings on complete answers, replacing a ratio measurement that could not decide anything.

**Question.** Four query heads read the same cached value in Qwen3-8B. Could a score that treats the heads independently pick the worse of two equal-memory allocations?

**Result.** Two experiments are queued. The first is a zero-GPU code and manifest check of whether any non-knapsack search actually uses a per-head value score. If none does, the idea is parked. If one does, a second experiment takes two byte-matched pairs of configurations on which the independent and the joint score choose opposite members. It compares them on 400 fresh lookup questions each at 16K tokens, about 12 GPU-hours at most.

**Why we think so.** Reasoning only, plus two papers that give the pieces separately. Nobody we found compares the two scores on complete answers. A reviewer showed our earlier ratio test could not decide, so we dropped it.

**What would prove it wrong.** If both pairs show a joint-choice gain below 3 points at the upper end of the 95 percent interval, the idea is dead. A per-head score absent from the code also parks it.

**Disagreements.** None open. The reviewer's three issues were accepted, with the alignment control kept secondary because it needs new code.

**Next.** Run the zero-GPU check first, then the pair test (up to 12 GPU-hours).
~~~

~~~research-md
# Shared value errors and allocation ranking — research overview
## Problem
Qwen3-8B shares each cached value among four query heads. If a search screens value-cache settings head by head, it could discard the better of two equal-memory allocations of weight bits, cache bits and key-channel pruning. The open problem is C-0136. It matters to the charter goal of beating the knapsack and grid search at equal memory.
## What is established
Nothing from an audited experiment in this thread yet. Reported in verified papers: value errors enter the attention output linearly, and an independent-head projected value-error criterion exists (arXiv:2610.03027). A paper on key regrouping already combines query-head outputs before scoring (arXiv:2612.04275).
## Current hypotheses
- C-0141 (hypothesized): among byte-matched pairs on which an independent-head screen and a joint-head screen disagree, the joint screen's pick answers fresh lookup questions better. Tested by the pair experiment E-B, once the premise check passes.
- C-0142 (hypothesized, supporting task): no non-knapsack search applies a per-head value screen. Tested by the zero-GPU trace E-A.
## Tried and dropped
- Coherence-ratio replay at copy steps: the ratio equals the group size for any shared attention, so it cannot decide.
- Overlap-weighted value-error metric: repeats the directions of retired propagated-attention metrics G-0069 and G-0070.
- Head-granular key precision (G-0114): sensitivity spread too small.
## Open questions and next step
Does any real search use a per-head value screen? Run E-A first at no GPU cost; if it passes, run E-B (at most 12 GPU-hours).
~~~

```vote
next: A
focus: [C-0136]
reason: "Experiment E-A (zero-GPU trace of whether any non-knapsack search uses a per-head value screen) and E-B (paired equal-memory test of independent-head versus joint value screens on fresh lookup answers) are queued, so this thread should wait for and analyse their results."
est_cost_gpu_h: 12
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