```text
VERDICT: GO — Whether delaying one-bit value compression until memory fills saves correct answers over the best equal-byte static allocation remains unmeasured. Size unknown.

The proposed decision
1. Retain every token, initially using random-sign block rotations and K2V2.
2. When another block would exceed the byte cap, convert the oldest blocks to K2V1, leaving keys unchanged.
3. Compare long-generation answer accuracy against the strongest static allocation fitting the same terminal budget.

Closest published work

PM-KVQ, July 2026 revision
https://arxiv.org/pdf/2505.18610
§3.1, p.4 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens”
Already establishes pressure-triggered progressive quantization. Its schedule ends at two bits. AIME24 pass@1 improves from 51.88% to 64.79% on R1-70B (§4.2), with additional allocation and calibration changes.

Spend Bytes on Breadth, October 2026
https://arxiv.org/pdf/2610.05685
§5.7, p.9 “LM-c1 collapses, with 0–12% calibration accuracy and 73–100% of samples capped”
Directly tests random-sign Hadamard codecs during reasoning. Its one-bit experiment compresses both components. Its budgeted hybrids evict tokens. Neither isolates delayed V-only compression.

Downshift, December 2026
https://arxiv.org/pdf/2612.18060
§3.2, p.5 “K4V2 retains the four-bit key code and the two most significant bits of the value code”
Already implements pressure-driven value-only demotion and physical memory reclamation. Selects requests under serving pressure, stopping at K4V2.

Geodesia-KV, August 2026
https://arxiv.org/pdf/2608.23599
§3.2, p.2 “Demotion of a block is allowed from 16 down to 4”
Uses causal importance to allocate older blocks. Table 2 reports PG-19 perplexity 15.490 versus KIVI-4’s 15.475 at similar storage. Long-answer correctness remains unresolved.

MultiAlloc, October 2026
https://arxiv.org/pdf/2610.18642
Appendix F.2 “After offline optimization, inference directly applies the precomputed static policy”
Table 1 reports 46.35 versus PM-KVQ’s 44.95 at 423 MB on Llama-3-8B. Static optimization can win. This comparison uses higher precision.

Additional precedent, July 2026
https://github.com/vllm-project/vllm/issues/49198
Feature proposal, description “progressively quantize older completed blocks into lower-precision tiers.” Age-based demotion is already proposed. No controlled accuracy result.

Local IDs († listing only; all five selected PDFs opened)

arXiv:2505.18610v2 | part | Pressure-triggered shrinking ends at two bits.
arXiv:2505.18610 | part | Earlier version of progressive shrinking.
arXiv:2610.05685 | part | Rotated one-bit reasoning and equal-byte comparisons include eviction.
arXiv:2612.18060 | part | Value-only demotion ends at K4V2.
arXiv:2608.23599 | part | Irreversible page allocation evaluated by perplexity.
arXiv:2610.18642 | part | Offline budget allocation supplies static comparator.
arXiv:2603.08727 † | part | Pressure triggers demotion or eviction.
arXiv:2611.29497 † | part | Overflow triggers utility-based compression, merging or eviction.
arXiv:2609.33536 † | part | Pressure-dependent execution fidelity.
arXiv:2612.14202 † | part | Runtime mixed-precision policies.
arXiv:2609.07966 † | part | Adaptive versus static constrained correctness.
arXiv:2608.05326 † | part | Recoverable window quantization.
arXiv:2510.01290 † | part | Thought-dependent reasoning precision.
arXiv:2612.15740 † | part | Temporary early precision improves later video generation.
arXiv:2605.08317 † | part | Joint allocation permits deletion and lacks global streaming cap.
arXiv:2605.06675 † | part | Static rate-distortion allocation.
arXiv:2502.04420 † | part | Static asymmetric layer allocation.
arXiv:2506.08018 † | part | Gradient-based layer allocation.
arXiv:2611.10096 † | part | Coordinated KV precision across agents.
arXiv:2512.19206 † | part | Query-aware mixed precision.
arXiv:2612.22714 † | part | Query-calibrated historical allocation.
arXiv:2608.28911 † | part | Semantic allocation near two-bit collapse.
arXiv:2609.37988 † | part | Learned context-dependent precision.
arXiv:2501.19392 † | part | Adaptive low-bit KV allocation.
arXiv:2607.23047 † | part | Joint static precision optimization.
ACL:2026.findings-acl.1314 † | part | Tests preferential key precision.
OpenReview:Ha1JYBbjAn † | part | Equal-cost asymmetric precision depends on scale protocol.
OpenReview:yjr2jX41qO † | part | Channel-dependent mixed precision.
rStation:kv_cache_pareto_frontier/1 † | part | Selected page upgrades above K2V2.
arXiv:2511.18643 † | part | Reasoning benefits from preferential key precision.
arXiv:2610.19605 † | part | Key-channel allocation on long outputs.
arXiv:2402.02750 † | part | Recent residual window and older two-bit KV.
arXiv:2606.03458 † | part | Two-bit reasoning accuracy with normalization.
arXiv:2608.01631 † | part | All-token two-bit reasoning versus eviction.
arXiv:2510.10964 † | part | Memory-optimal reasoning precision.
OpenReview:b6qQmQ2F13 † | part | Model-dependent memory-optimal reasoning.
arXiv:2610.03027 † | part | Near-one-bit transform coding.
arXiv:2607.16248 † | part | K1V1 retrieval with distribution restoration.
arXiv:2605.17757 † | part | Rotated two-bit KV.
arXiv:2608.02691 † | part | Output-aware two-bit rotation.
arXiv:2608.04074 † | part | Query-aware two-bit transform.
arXiv:2609.38121 † | part | Data-adaptive two-bit transform.
arXiv:2605.08114 † | part | Different accumulation of key and value errors.
arXiv:2608.14191 † | part | Transform coding and rate allocation.
arXiv:2612.02036 † | part | Sealed-block K2V2 coding.
arXiv:2612.16389 † | part | Streaming geometry-dependent quantization.
arXiv:2611.30720 † | part | Historical cache changes after maintenance.
arXiv:2607.28495 † | part | Earlier cache precision changes subsequent correctness.
arXiv:2609.32663 † | different | Distance-based retention removes tokens.
arXiv:2610.20641 † | different | Learned replacement rows discard original KV.
arXiv:2611.25433 † | different | Online pruning changes token count.
arXiv:2606.26472 † | different | Eviction-induced looping.
arXiv:2608.15797 † | different | Generation rescue after eviction.
arXiv:2604.04921 † | different | Trigonometric compression.
arXiv:2610.02815 † | different | Older KV receives low-rank representation.
arXiv:2610.37921 † | different | Adaptive dictionary replacement.
arXiv:2610.11245 † | different | Reduces read precision while retaining stored bits.
arXiv:2606.08635 † | different | Transfer-time precision.
arXiv:2609.38166 † | different | Periodic recurrent-state requantization.
arXiv:2611.14418 † | different | Changes weight precision during generation.

Need and decisive comparison

The need is real for memory-constrained reasoning inference. PM-KVQ demonstrates accuracy losses, Downshift demonstrates actual reclamation, and BreadthKV documents catastrophic low-bit generation failures.

First measure paired pass@1 differences against a calibrated MultiAlloc/KVTuner-style static search including K2V1, fixed positional splits and layer/head mixtures. Include a static allocation matching exactly the dynamic policy’s final block precisions to isolate timing. Charge metadata, rotation seeds, scales and temporary storage. Report cap-hit frequency, termination, and answer accuracy across feasible budgets between K2V1 and K2V2. The research contribution is establishing whether delayed precision loss buys correct answers.
```