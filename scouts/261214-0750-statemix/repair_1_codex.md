## K1

**title**  
Should joint KV–state allocation predict its own next compression event?

**root_question**  
At fixed memory caps, does predicting the probability of reaching the next compression boundary separately for each early KV–state split improve the accuracy of the selected feasible path by at least 3 percentage points over a search that already models split-specific compression sensitivity?

**contribution**  
The original field decision is whether to give the allocator a split-specific arrival model. The consequential rival says that predicting how much compression hurts after arrival is sufficient, even when individual runs reach the boundary under one split and finish under another. A matched-cost win would justify adding the arrival model to allocation search. A practical tie would favor the simpler search.

**source_type**  
Bridge.

**source**  
E-0118 p2/p3 supplies the S20 and S30 state plans, ledger feasibility and the unresolved difference in serving throughput. Without it, there is no measured basis for the proposed feasible choice. E-0111 supplies PK, the failed late-switch comparison and the gate-reported −0.2 pp cross-validated selection result for the old five-method pool. Without it, the repair would lack both the strongest local control and the requirement to show new selection headroom. GGA+PW Tables 7 and 10 show 29.07K versus 35.15K mean generated tokens at almost equal state bytes with KV fixed. Without that comparison, the published premise for treating length as an outcome of the split is weaker. PM-KVQ §3.1 supplies the incumbent decision to reduce KV precision when memory fills. [GGA+PW](https://arxiv.org/html/2610.39931v1), [PM-KVQ](https://arxiv.org/html/2505.18610v2).

**first_pass**  
K1 and lead L2. The original bypass experiment measures a downstream loss, but its sign and size cannot tell the allocator whether it needs a separate arrival model. The repair keeps the same field decision and tests it through the accuracy of actual selected paths.

**thesis**  
D1 / G-31(b). Search over feasible joint KV–state paths as output grows under multiple fixed caps.

**hypothesis**  
For each feasible path, estimate the probability of a correct answer if its next reduction is bypassed, then subtract the probability of arriving at that reduction times the expected accuracy loss conditional on arrival. The two structured searches share the first and third estimates exactly. One uses a common arrival estimate for the two byte-matched mixed-state paths. The other predicts arrival conditional on the proposed split. All features must be available before the choice. Neither search runs a probe continuation online.

For example, suppose both paths have 70% predicted accuracy with the reduction bypassed. The S30 and S20 paths lose 20 and 15 pp conditional on arrival, respectively. A shared 50% arrival prediction chooses S20, at 62.5% versus 60%. Split-specific predictions of 20% and 60% choose S30, at 66% versus 61%. These are illustrative values. The repaired hypothesis predicts that such changes in choice yield at least 3 pp on fresh items at a tested cap.

**rival**  
The strongest mechanistic rival is the shared-arrival search with split-specific conditional loss. The strongest simpler method is a MetaKV-style direct predictor of each path’s final in-cap correctness. It gets the same path menu, predecision features and calibration allowance, and may benefit from needing fewer labels. PK, the best eligible static joint cell and qualified published recipes remain deployment comparators.

The gate’s counterexample gives each split 50% arrival, with 10% of pairs arriving under each split alone. If compression harms half of the KV-only arrivals and none of the state-only arrivals, the old statistic is +5 pp. In the repaired test, a shared conditional arrival model can represent that example and let the conditional-loss estimates account for the difference. If the learned arrival models produce identical choices, the execution difference is exactly zero. If finite-sample fitting produces different choices whose actual accuracies differ by less than 3 pp, the accuracy clause fails. If the challenger beats the shared-arrival fit by over 3 pp but the direct predictor equals or beats it, the direct-comparator clause fails. If a slower challenger gains accuracy, the matched-cost clause fails. Conversely, cancellation in the old statistic cannot trigger KILL when the selected-path gain survives the actual contest. [MetaKV design and baselines](https://arxiv.org/html/2609.07966v1#S3.SS1).

**estimand**  
At each prespecified cap, the paired difference in final MATH accuracy between the frozen split-specific search and each eligible frozen comparator, on fresh items reaching the common decision point. Every score comes from executing the chosen path at its assigned cap. The roomy bypass outcomes are calibration and diagnostic data.

**poc**

1. **Qualify the paths.** On 24 non-verdict prefixes, test 128 MB and 144.83 MB per-sequence reservations. Verify reachable S20 and S30 paths from a common prefix, equal resident bytes at the fork, the same fresh-KV byte rate, and the same subsequent KV reduction on pages written after the fork. Include PK as a fallback from the fork. Reproduce the ALL32 no-op and check packed peak during the transition and through 16,384 generated tokens. If these checks fail, the matched decision is unavailable.
2. **Check selection headroom before fitting on verdict data.** Replay the complete feasible menu on a separate development panel. Calculate the paired upper bound `mean(max eligible path score − reference score)` against PK and each locked external reference with matching rows. Read existing scored rows first, including the old five-method result. Use historical rows for the exact bound only if the prompt, seed, path and cap match. Keep the oracle scores out of calibration and selection. If the upper confidence bound is below 3 pp against any qualified reference at both caps, retire this menu. If headroom is unresolved, record that uncertainty before commissioning the verdict run. Fit and freeze the two structured searches and the direct predictor on independent non-benchmark calibration data with known answers.
3. **Execute the frozen choices.** Target 1,200 verified unused MATH items, one fixed seed per item, at both caps. Run each unique chosen path once per item and cap where execution, sampler and packed path are identical. Score full generations with finalize87 and the common 16,384-token limit. Keep early completions eligible under the shared policy definition. Report simultaneous item-paired intervals separately at each cap. For a serving decision, confirm the D1 long-input guardrail on HELMET and RULER-hard and measure throughput with selection and recoding included.

**win_kill**  
At a cap, **WIN** if the split-specific search beats the shared-arrival search, the direct predictor and every other qualified comparator by more than 3 pp at the simultaneous lower bound, while meeting the same hard packed-memory, batch and throughput requirements. Adopt it only at caps that pass, and only after the long-input guardrail passes. If a third recipe serves both caps and wins under the same rules, use it at both. If accuracy is equivalent within ±3 pp and a qualified recipe has lower measured cost, use the cheaper one.

**KILL** the split-specific search for this menu and cap range if a qualified comparator rules out its 3 pp advantage at each cap. Retire the shared-arrival or direct search as a deployment option only where it is itself dominated or loses on cost in an established practical tie. An interval crossing the decision margin is inconclusive. Keep the qualified incumbent there. A missing baseline, insufficient fresh items or an unverified packed peak is a feasibility result and leaves the serving decision open.

**secondary**  
Keep the earlier bypass intervention as a diagnostic. Report marginal and paired arrival, compression loss on both-arrive and one-arrive pairs, generated tokens, exit types and paired logit changes. The bypass was the weaker primary intervention because it could detect a downstream loss without showing that the allocator needed an arrival model. The frozen selector contest answers that decision directly. E-0118’s path discrepancy makes the same-path control the cheapest implementation check.

Use the published ReCo result as evidence that compression can lengthen generation. Its full recipe uses early stopping and reflection penalties, so it is ineligible under the fixed generation rules. Its compression-only component and ReasonAlloc’s online routing remain comparator candidates if they can be reproduced on the target at the required peak and throughput. An unverified port leaves the broader serving comparison open. [ReCo §2 and method](https://arxiv.org/html/2608.04771v1), [ReasonAlloc](https://arxiv.org/html/2606.11164v1).

**arithmetic**  
A nominal 10 MB S20–S30 exchange needs about 4,883 historical token equivalents at 2,048 B saved per equivalent by a 4→3-bit KV reduction. Confirm page granularity, queues, scales, tails, conversion scratch and measured peak. Use published rows and released artifacts first. Reading an available row or using a released recipe incurs no reproduction generation cost. Porting, calibration, packed verification and executing fresh rows incur separate charges. Old accuracy rows cannot substitute for a changed path, model or cap. Charge each structured search its bypass labels and feature computation, and credit the direct predictor for the labels it can omit. Include build cost separately and selection latency in served cost.

The oracle and calibration stages are separate from the verdict. A 240-item planning panel with three full feasible paths and two calibration bypasses per cap costs approximately **13.7 GPU-hours** at a projected 1,000 tok/s with 25% overhead, plus up to 4 GPU-hours for qualification. A verdict with seven distinct complete paths per item and cap costs approximately **95.6 GPU-hours** at that rate before any replay deduplication. At 1,000 tok/s, four distinct paths fit in about **54.6 GPU-hours** and five cost about **68.3 GPU-hours**. Freeze the replay inventory and measure throughput before launching. If the eligible contrast exceeds 64 GPU-hours, it requires approval. The observed E-0118 fake-quant rates are planning inputs, and packed rates for these paths are unverified.

At 1,200 independent items, illustrative simultaneous half-widths for up to 12 pairwise cap comparisons are about **2.6 pp** at 10% paired score discordance and **3.7 pp** at 20%. Resolving a true +6 pp against the +3 pp margin with roughly 80% power per contrast would take about **1,530** or **3,060** items, respectively. The eligible inventory and discordance are unverified. If the attainable precision cannot decide the margin, the result stays inconclusive. A verified larger inventory, fewer distinct eligible paths through exact reuse, or sufficient measured throughput would remove the corresponding blocker.

```repair
repair:
- id: "K1"
  answers:
  - "Equal arrival can trigger the old WIN → only held-out executed accuracy against the shared-arrival model, direct predictor and qualified incumbents can trigger WIN."
  - "Opposing losses can cancel and trigger the old KILL → use upper bounds on actual selection gain; the bypass statistic is secondary."
  - "The old selection pool lacked headroom → compute the exact new feasible-menu oracle before fitting or opening the verdict panel."
  - "Common paths at two caps are unverified → qualify matched bytes, identical fresh-KV growth, the shared reduction and packed peaks on non-verdict prefixes."
  - "Fresh item count and variance are unknown → verify inventory and estimate paired precision; report the attainable precision and GPU-hours before the verdict."
  changed: "Replaced the diagnostic acceptance rule with a matched-cost contest over frozen allocation searches. Added a direct final-outcome comparator and explicit outcomes for a cheaper or stronger qualified recipe."
  dropped: ""
```

```searches
searches:
- {query: "arXiv cache allocation long reasoning LLM trajectory policy optimization offline direct answer accuracy KV compression adaptive 2026", where: "Web search and arXiv, checked through 2026-12-14", hits: ["arXiv:2609.07966 MetaKV", "arXiv:2608.04771 Fewer Tokens, Smaller Cache", "arXiv:2606.11164 ReasonAlloc"], open: "Direct outcome prediction and online KV routing are live competitors. The checked passages do not settle split-specific arrival prediction at a shared KV–state cap."}
refs:
- {id: "arXiv:2609.07966", title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference", url: "https://arxiv.org/html/2609.07966v1", checked: "2026-12-14"}
- {id: "arXiv:2608.04771", title: "Fewer Tokens, Smaller Cache: Reward-Coordinated Efficient Reasoning", url: "https://arxiv.org/html/2608.04771v1", checked: "2026-12-14"}
- {id: "arXiv:2606.11164", title: "ReasonAlloc: Hierarchical Decoding-Time KV Cache Budget Allocation for Reasoning Models", url: "https://arxiv.org/abs/2606.11164", checked: "2026-12-14"}
papers:
- {id: "arXiv:2609.07966", title: "MetaKV: Adaptive KV Cache Compression for Constrained LLM Inference", date: "2026-09", result: "Reports about +7 pp average and up to +13.5 pp constrained success over its best static comparator.", assumption: "Direct predictions of correctness, latency and memory suffice for per-prompt selection.", endpoint: "Correct responses satisfying both constraints across four datasets.", open: "Direct path prediction versus split-specific arrival at a live hybrid decoding decision.", contradicts: []}
- {id: "arXiv:2608.04771", title: "Fewer Tokens, Smaller Cache: Reward-Coordinated Efficient Reasoning", date: "2026-08", result: "Reports longer generations on up to 79.8% of MATH-500 items under compression; the full recipe also changes stopping.", assumption: "Process reward tracks tolerance to KV compression.", endpoint: "Generated length, accuracy and latency on reasoning benchmarks.", open: "Value of predicting additional compression exposure when natural generation is preserved.", contradicts: []}
- {id: "arXiv:2606.11164", title: "ReasonAlloc: Hierarchical Decoding-Time KV Cache Budget Allocation for Reasoning Models", date: "2026-06", result: "Reports gains over uniform-budget R-KV, SnapKV and Pyramid-RKV, largest at budgets of 128–512 retained tokens.", assumption: "Offline layer demand and online head utility guide KV allocation.", endpoint: "MATH-500 and AIME 2024 on three dense reasoning models.", open: "Packed shared-byte comparison with active recurrent state on Qwen3.5-4B.", contradicts: []}
```