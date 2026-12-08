# T20 Propose (candidates first): shared value errors under grouped-query attention, with notes on C-0094 and C-0137

## Summary

The main target is C-0136, an open problem: can a quantization error in a value vector that several query heads share make per-head sensitivity scores discard the better equal-memory allocation? I derived when such a shared error adds up coherently across heads. The derivation finds that coherence needs two things: the sibling query heads must attend to the same positions, and their output-projection slices must point the same way. Diffuse prose attention averages the cross-head terms toward zero, while sharp copy attention (as in json_kv lookups) does not. This gives a testable reason why prose-based fidelity metrics might misrank allocations on copy-heavy tasks [INFER].

There is also a boring rival that may make C-0136 moot. Neither the knapsack nor the J search prices value error per head. Both perturb whole layers, so any cross-head coherence is already inside their measurements. A zero-GPU code and config check can decide this first. I am moderately confident in the derivation and not confident that it matters for the charter goal. The two other targets, C-0094 and C-0137, belong to other threads (T13 and T15), and I add nothing new to them.

## Analysis

### Target C-0136: shared value errors and allocation ranking

**Setting.** Qwen3-8B uses grouped-query attention (GQA): 32 query heads share 8 KV heads, so each value head serves G = 4 query heads. These figures come from the public model config, which I did not re-check this session [SPEC].

**How a shared value error reaches the output.** For one KV group g with value error δV (one row per token), the error added to the layer output is

  e_g = Σ_{h∈g} W_O^h · A_h · δV,

where A_h is head h's attention row and W_O^h is its slice of the output projection.

An "independent-head" assessment scores Σ_h ‖W_O^h A_h δV‖². The true squared error ‖e_g‖² also contains cross terms between heads. Define the coherence ratio

  ρ_g = ‖e_g‖² / Σ_h ‖e_h‖², which lies in [0, G].

If δV is roughly independent across tokens with covariance Σ_δ, then the expected cross term between heads h and h′ is proportional to

  (Σ_t a_{h,t} · a_{h′,t}) · tr(W_O^h Σ_δ W_O^{h′ᵀ}) [INFER].

The first factor is the attention overlap between sibling heads. It is about 1/n under diffuse attention over n tokens and about 1 when both heads focus on the same token. So ρ_g ≈ 1 on prose, while ρ_g can approach G = 4 at copy steps, but only if the W_O slices are aligned [INFER].

Two project observations fit this picture without testing it:
- Every prose-based fidelity reading ranks the knapsack below s0le (our J search pick), yet the knapsack wins on benchmarks. One example is C-0085 (the knapsack's share of error on competitor directions is not lower on prose) [OBS:C-0085].
- 70.3% of random-allocation json_kv failures are near-miss copies of the gold value [OBS:C-0106].

**Closest work.**
- arXiv:2604.11501 extends a value-projection objective to GQA. It uses the result for rank reduction, not for ranking bit allocations [FACT:arXiv:2604.11501].
- arXiv:2608.02691 writes down the GQA value-error path through each head's output-projection slice. It does not use it to rank allocations [FACT:arXiv:2608.02691].
- arXiv:2608.14191 shows that value errors enter the attention output linearly [FACT:arXiv:2608.14191].
- MixKVQ and "Quantize What Counts" study the key-versus-value bit split. Neither addresses cross-head coherence [FACT:arXiv:2512.19206] [FACT:arXiv:2502.15075].

**Weak points I raised against my own candidates.**
- **Moot premise.** Both baselines measure value error at whole-layer granularity, so coherence is already counted. Per-head pricing only matters for head-granular allocation. The nearest previous attempt there, G-0114 (head-granular K precision), was closed because its sensitivity spread was below break-even.
- **Graveyard neighbours for any metric built on this:** G-0030, G-0069 and G-0070 (propagated attention error, including the AOE readings and the J + AOE combination); G-0012 and G-0019 (copy selectivity); G-0005 (copy confidence).
  - A metric survives only if it makes a prediction those entries did not. Mine is: restricted to high-overlap positions, the metric ranks the knapsack above s0le at 5.155 and 5.762 GiB, where the prose readings rank it below. That is a named observation it must reverse.
- **Scope risk.** ρ_g is a ratio of error norms within one layer, not an additive split of the loss. Even so, the reviewer should check it against the "no decomposition / covariance pricing" rule. G-0120 (covariance-priced allocation) was rejected on those grounds. Candidate D below avoids per-layer pricing and scores whole configurations.

### Target C-0094: what limits fixed-cost joint compression search

T13 owns this. Its live solutions are C-0134 (dependency-guided placement at fixed precision counts) and C-0135 (compound byte-balanced exchanges). The calibration-repeatability branch overlaps T04's C-0032 (calibration draw changes paired advantage). I have nothing new for it.

C-0136 links to it in one way: if candidate A holds, C-0094's third branch (a stable calibration objective that misorders candidates on fresh tasks) gains a concrete mechanism, namely prose calibration cannot see coherent copy-step value error [INFER].

### Target C-0137: verify simulated and packed operand parity

This is a task claim under T15's C-0113 (key packing reverses allocation order). T15 is in stage A and owns it, and I have nothing new. T15 should run the trace before any scored ordering of the key-layout comparison is attributed to the shared key quantization range.

```candidates
- name: coherent-value-error-at-sharp-reads
  kind: hypothesis
  source: literature
  statement: "In grouped-query attention, the value-quantization error shared by the four query heads of a KV group adds coherently (coherence ratio well above 1) at copy steps where sibling heads attend to the same token, but stays incoherent (ratio near 1) on diffuse prose attention, so prose-calibrated sensitivity underprices value precision in layers whose sibling heads co-attend during copying."
  mechanism: "The expected cross-head term is proportional to the attention overlap between sibling heads times the alignment of their output-projection slices; overlap is about 1/n under diffuse attention and about 1 under shared sharp attention, so coherence appears only at copy-like reads."
  rival: "Per-token value quantization makes the attended token's own error magnitude decisive whatever the grouping: the ratio stays near 1 at copy steps too (for example because sibling output-projection slices are near-orthogonal in a 4096-dimensional residual stream), and the layer ordering by value error is the same for copy steps and prose."
  outside_decision: "Designers of GQA KV-cache quantizers and mixed-precision allocators (KVTuner-style layer pricing, per-head value projections as in arXiv:2604.11501) would calibrate value precision on copy-like reads, or price KV groups jointly, if the ratio is large and layer-specific; under the rival they keep per-head or prose calibration."
  closest_work: "arXiv:2604.11501 extends value projection to grouped query attention for rank reduction, and arXiv:2608.02691 writes down the per-head value-error path; neither measures cross-head coherence or its effect on ranking bit allocations."
  cheapest_test: "One L40S forward per input with FP16 activations upstream and simulated 2-bit per-token values in every layer, about 20 stored E-0022 json_kv items (diagnosis only) plus 16 non-verdict prose documents. Record the ratio per layer and KV group at answer-copy steps versus prose tokens, plus the Spearman correlation of the two layer orderings. Kill if the ratio at copy steps is at most 1.3 in every layer. About 1-2 L40S GPU-h."
- name: layer-granular-pricing-already-coherent
  kind: hypothesis
  source: practice
  statement: "The shared-value ranking problem cannot change any decision of the current baselines or the J search, because all three measure value-cache error by perturbing whole layers, which already contains every cross-head term, and value bits vary little between the competing allocations at 5.155 and 5.762 GiB."
  mechanism: "A whole-layer measurement of ||e_g||^2 is exact for coherence, so a per-head pricing error can only arise in head-granular allocation, which G-0114 (head-granular K precision) closed for insufficient sensitivity spread."
  rival: "Some sensitivity table or proposal step in the existing pipeline is per head (or value bits differ materially between the knapsack, s0le and the corrected grid), so a per-head pricing error could reach real decisions."
  outside_decision: "If the premise fails, C-0136 is parked as irrelevant to layer-granular allocators and practitioners keep layer-level KV pricing; if it holds, per-head pricing becomes a concrete defect to fix in head-granular allocators."
  closest_work: "arXiv:2502.04420 (KVTuner) prices KV precision per layer; none of the located work checks whether per-head pricing errors reach layer-granular search decisions."
  cheapest_test: "Zero GPU: read the sensitivity and proposal code under the search directory to find the granularity of value perturbation, and tabulate per-layer value bits and group sizes from archs.csv for the knapsack, s0le and corrected grid arms at both caps (only reading the knapsack config as an unchanged comparator, as diagnostics allow). Under 1 CPU-hour."
- name: attended-token-value-fidelity
  kind: hypothesis
  source: anomaly
  statement: "Near-miss json_kv copies under low-precision allocations start at the first answer position where the gold value's own reconstructed value vector, read through the copy heads, sits closer to a neighbouring digit token's readout than to the gold token's; cross-head coherence adds nothing beyond this per-token error."
  mechanism: "Per-token value quantization perturbs the attended token's value row directly; once the readout of that perturbed row crosses the decision boundary between visually or numerically similar tokens, the copy diverges after a correct prefix, as C-0106 observes."
  rival: "The coherent-value-error hypothesis predicts that the divergence position is predicted better by the group coherence ratio at that step than by the single-token reconstruction error."
  outside_decision: "Value-cache quantizer designers would protect individual high-attention tokens (outlier-token or attention-sink style retention) rather than redesign group-level pricing."
  closest_work: "arXiv:2402.02750 (KIVI) quantizes values per token; arXiv:2608.14191 shows value errors enter the output linearly; neither relates the divergence position of a copied string to per-token readout error."
  cheapest_test: "Same replay as the coherence test (shared run, no extra GPU): logistic regression of the divergence step on per-token readout margin versus coherence ratio over the stored failed copies, with the item clustered. About 0.5 extra L40S GPU-h."
- name: overlap-weighted-value-error-metric
  kind: solution
  source: literature
  statement: "A benchmark-free search metric that scores a full configuration by its value-path output error restricted to positions where sibling query heads co-attend, measured on synthetic copy contexts built from non-verdict text, ranks the knapsack above s0le at 5.155 and 5.762 GiB, where every prose fidelity reading ranks it below."
  mechanism: "If coherent value error at shared sharp reads drives the scored copy failures, a metric that sees only those positions measures the error that decides answers, and prose averaging dilutes it."
  rival: "Previous attention-error and copy-selectivity metrics (G-0030, G-0069, G-0012, G-0019) already captured this signal and failed, so the overlap restriction adds noise but no ordering information; the metric then ranks the knapsack below s0le like the prose readings."
  outside_decision: "Mixed-precision search designers would replace prose-fidelity calibration with copy-read coherence calibration for long-context retrieval workloads if the metric passes a prospective trial."
  closest_work: "arXiv:2604.11501 sums group value errors to choose a projection basis; no located work uses co-attention-restricted value error as a search objective over joint weight, KV and pruning allocations."
  cheapest_test: "Only after the coherence test shows copy-step ratios above 2: score the metric on the five knapsack-independent arms plus the knapsack and s0le at the two target caps (retrospective rejection test on the over-used panel; adoption needs a prospective trial), about 3 L40S GPU-h. Kill if it ranks the knapsack below s0le at either cap."
```

## Open questions

- **Is C-0136 relevant to any real decision?** We don't know yet. The cheapest check is the zero-GPU code and config read in `layer-granular-pricing-already-coherent`. If that premise holds, the coherence work still says something about value calibration for GQA quantizers, but it cannot explain the knapsack's win through per-head pricing.
- **Are the output-projection slices of sibling heads aligned at all?** This decides whether coherence can occur even under shared attention. It can be checked offline from the weights alone, with zero GPU, by computing tr(W_O^h W_O^{h′ᵀ}) normalised per pair. This is a sub-step of the coherence test.

## Ranked shortlist

1. **`layer-granular-pricing-already-coherent`.** It costs no GPU time and can park C-0136 outright, so it comes first.
2. **`coherent-value-error-at-sharp-reads`.** It is the only candidate with a derived, distinctive prediction (copy-step ratio well above prose ratio), and it costs about 1–2 GPU-h.
3. **`attended-token-value-fidelity`.** It is the direct rival of the second candidate and runs on the same data at almost no extra cost.
4. **`overlap-weighted-value-error-metric`.** It is the method candidate. Its prior is low because of its graveyard neighbours, and it should run only if the second candidate succeeds.

```refs-jsonl
{"id":"arXiv:2604.11501","title":"Attention-Weighted Value Projection for KV-Cache Compression"}
{"id":"arXiv:2608.02691","title":"Output-Aware Rotation for INT2 KV-Cache Quantization"}
{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding"}
{"id":"arXiv:2502.15075","title":"Quantize What Counts: More for Keys, Less for Values"}
{"id":"arXiv:2512.19206","title":"MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning"}
{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference"}
{"id":"arXiv:2402.02750","title":"KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache"}
{"id":"arXiv:2102.07188","title":"Think Global and Act Local: Bayesian Optimisation over High-Dimensional Categorical and Mixed Search Spaces"}
```

```searches-jsonl
{"query":"grouped-query attention KV cache quantization value error shared across query heads sensitivity mixed precision","where":"web","purpose":"novelty of the coherent shared-value-error mechanism behind C-0136","found":[{"id":"arXiv:2502.15075","title":"Quantize What Counts: More for Keys, Less for Values","relevance":"partial","note":"Key-versus-value bit split; no cross-head analysis."},{"id":"arXiv:2512.19206","title":"MixKVQ: Query-Aware Mixed-Precision KV Cache Quantization for Long-Context Reasoning","relevance":"partial","note":"Per-channel mixed-precision keys, per-token values; no group coherence."},{"id":"arXiv:2502.04420","title":"KVTuner: Sensitivity-Aware Layer-Wise Mixed-Precision KV Cache Quantization for Efficient and Nearly Lossless LLM Inference","relevance":"partial","note":"Layer-granular pricing, which already contains cross-head terms."}],"conclusion":"No located work measures cross-head coherence of shared value error or its effect on allocation ranking."}
{"query":"value cache quantization error propagation output projection grouped query heads coherent error correlation attention output","where":"web","purpose":"closest work for C-0136 mechanism","found":[{"id":"arXiv:2604.11501","title":"Attention-Weighted Value Projection for KV-Cache Compression","relevance":"high","note":"Extends a value-projection objective to grouped query attention for rank reduction, not bit-allocation ranking; abstract checked."},{"id":"arXiv:2608.02691","title":"Output-Aware Rotation for INT2 KV-Cache Quantization","relevance":"partial","note":"Writes the per-head value-error path through output-projection slices."},{"id":"arXiv:2608.14191","title":"KV Cache Compression Through the Lens of Transform Coding","relevance":"partial","note":"Value errors enter the output linearly."}],"conclusion":"The GQA value-error path is known; the attention-overlap condition for coherence and its effect on search ranking are not tested in located work."}
{"query":"mixed-precision quantization search Fisher information cross-layer interaction block-diagonal Hessian bit allocation LLM","where":"web","purpose":"check whether interaction-aware bit pricing is established (relevant to the scope rule on covariance pricing)","found":[],"conclusion":"Located methods (SFMP, BAQ, SqueezeLLM, ScaleBITS) use diagonal or layer-local sensitivities; none prices cross-head value coherence. No ids recorded because only snippets were read."}
{"query":"trust region Bayesian optimization combinatorial mixed categorical spaces local search incumbent Hamming ball CASMOPOLITAN","where":"web","purpose":"possible search-method angle for C-0094 (exploitation near incumbents)","found":[{"id":"arXiv:2102.07188","title":"Think Global and Act Local: Bayesian Optimisation over High-Dimensional Categorical and Mixed Search Spaces","relevance":"partial","note":"Hamming-ball trust regions around the incumbent; relevant to T16/T13, not carried as a candidate here."}],"conclusion":"Incumbent-centred trust-region search is established; left to T16, which owns the exploitation-structure question."}
```

~~~brief
**What changed.** The open question about shared value errors (C-0136) now has a derived condition for when it could matter, and a cheap check that could make it irrelevant.

**Question.** Under grouped-query attention, four query heads read one cached value. Could a quantization error in that shared value make per-head sensitivity scores pick the worse of two equal-memory allocations?

**Result.** Four candidate ideas, no experiments yet:
- (1) A premise check. The knapsack and our own search both measure value error one whole layer at a time, and that measurement already includes any interaction between heads. If so, the question cannot change any current decision.
- (2) A derived prediction. A shared error adds up across heads only when those heads look at the same token and their output projections point the same way. This should happen at copy steps, such as reading a value in json_kv, but not on prose. That could explain why prose-based error metrics misrank allocations.
- (3) A rival idea. Copy failures depend only on the error of the single token being copied.
- (4) A search metric built on idea (2), to be tried only if (2) holds.

**Why we think so.** Reasoning only, plus papers found this session. Published papers describe how a value error travels through each head, but none tests whether heads add up their errors or whether that changes rankings.

**What would prove it wrong.** Whole-layer pricing everywhere in the pipeline would make the question moot. A head-interaction ratio of at most 1.3 at copy steps in every layer would kill idea (2).

**Disagreements.** None yet; the other model reviews at the gate.

**Next.** Design the premise check (zero GPU, under one CPU-hour) and the head-interaction measurement (about 1–2 L40S GPU-hours).
~~~

~~~research-md
# Shared value errors and allocation ranking — research overview
## Problem
Qwen3-8B uses grouped-query attention: each cached value is read by four query heads. If the value is quantized, one error reaches four heads. The open problem (C-0136) asks whether scoring heads independently could make a search discard the better of two equal-memory allocations of weight bits, cache bits and key-channel pruning. This matters for the charter goal: a search metric or method that beats the knapsack and grid search at 5.155 and 5.762 GiB.
## What is established
Nothing in this thread yet. Related observations from other threads, each from an analysed experiment:
- On prose, the knapsack does not look better than our J search pick by error-to-FP16 readings, even at the budgets where it wins on benchmarks (C-0085).
- Random allocations mostly fail the json_kv lookup task with near-miss copies of the correct value: 70% of 1,602 failures (C-0106).
## Current hypotheses
These are candidates, not ledger claims yet:
- **Premise check.** The baselines price value error per whole layer, which already includes head interactions, so the problem is moot. Settled by a code and config read with no GPU.
- **Copy-step coherence.** Shared value errors add up across heads only where sibling heads attend to the same token, which happens at copy steps but not on prose. Settled by a 1–2 GPU-hour replay that measures a head-interaction ratio per layer.
- **Single-token rival.** Copy failures follow the error of the one token being copied.
- **Search metric.** Value-path error measured only where heads co-attend. Tested only if copy-step coherence holds.
## Tried and dropped
Nearby ideas already in the graveyard, so they are not re-proposed:
- Head-granular key precision: sensitivity spread too small.
- Propagated attention-error metrics: did not order the panel.
- Copy-selectivity and copy-confidence metrics: failed the ordering tests.
- Covariance-priced allocation: rejected as a return to additive pricing.
## Open questions and next step
Run the premise check first. It costs no GPU and could park the problem. If the problem survives, measure copy-step coherence.
~~~

## Vote

The next step is to design the top two candidates in this same stage. The zero-GPU premise check comes first because it can park C-0136 outright. The coherence replay comes next: it costs about 1–2 GPU-hours and separates the copy-step mechanism from its single-token rival. C-0094 and C-0137 stay with T13 and T15. Priority stays normal: the idea is a long shot, but its first check is nearly free.

```vote
next: P
focus: [C-0136]
reason: "Design the zero-GPU check of whether shared value errors (C-0136) can affect any current allocation decision, and the 1-2 GPU-hour copy-step coherence measurement that separates the shared-error mechanism from the single-token rival."
est_cost_gpu_h: 2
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

Sources:
- [Attention-Weighted Value Projection for KV-Cache Compression](https://arxiv.org/pdf/2604.11501)
- [Output-Aware Rotation for INT2 KV-Cache Quantization](https://arxiv.org/pdf/2608.02691)
- [KV Cache Compression Through the Lens of Transform Coding](https://arxiv.org/pdf/2608.14191)
- [Quantize What Counts: More for Keys, Less for Values](https://arxiv.org/html/2502.15075v3)
- [MixKVQ](https://arxiv.org/pdf/2512.19206)
- [KVTuner](https://arxiv.org/pdf/2502.04420v1)
- [Think Global and Act Local (CASMOPOLITAN)](https://arxiv.org/pdf/2102.07188)
- [SFMP](https://arxiv.org/html/2602.01027), [ScaleBITS](https://arxiv.org/html/2602.17698v1), [SliM-LLM](https://arxiv.org/pdf/2405.14917), [FAMPWQ](https://arxiv.org/pdf/2608.24945)
- [KVLinC](https://arxiv.org/html/2510.05373v1), [AlignPred](https://arxiv.org/pdf/2610.17970), [QuantMLA](https://arxiv.org/pdf/2609.36760)