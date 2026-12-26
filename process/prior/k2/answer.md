# Codex: GO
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

# Claude: GO
```
VERDICT: GO — nobody has tested lowering only the oldest blocks' values from 2 to 1 bit when a cap is hit, against a static plan of equal final bytes, on long-output accuracy. Size unknown; that is the first measurement.

Closest works
- PM-KVQ, arXiv:2505.18610 (May 2025, ICLR 2026), full HTML opened. §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy", "in the order of 16, 8, 4, and 2 bits". Shared: lowers precision online when memory is full, tested on 32K-token long-CoT output. Differs: it shrinks a whole layer's cache (no oldest-first order, no value-only step), never goes below 2 bits, and has no progressive-vs-static ablation. Table 3 only compares shift rules: 38.33 vs 12.08 pass@1, AIME24, R1-Llama-8B, 4-bit.
- Quantize What Counts, arXiv:2502.15075 (ACL Findings 2026), HTML opened (first 100K of 140K characters). Table 3 (HQQ, GSM8K), KxV1 vs K1Vx: Qwen3-8B 0.48 vs 0.00, Llama-3.1-8B 0.31 vs 0.00. Table 2: K4V2 0.752 vs K2V2 0.511 (Llama-3.1-8B). Shared: values tolerate fewer bits than keys. Differs: static only, no age split, no K2V1 row.
- SemKV, arXiv:2608.28911 (Aug 2026), HTML opened (first 100K characters). Its quality cliff is "(2.0,2.322]" bits on Llama-3.1-8B. Differs: one width per token for both K and V; "rather than relying on token position or recency heuristics", so no recency arm was tested.
- Downshift, arXiv:2612.18060 (Dec 2026), abstract only: nested INT8 codes are dropped "down to INT4 or 2-bit codes" under memory pressure. Reports SLO misses, not accuracy at equal memory; 1 bit not mentioned.
- Geodesia-KV, arXiv:2608.23599: only the abstract opened, and it gives no demotion rule. The note on file says pages are demoted one way by attention mass and value distortion, evaluated on perplexity only.

Ids from the files
- 2505.18610 / 2505.18610v2 PM-KVQ: part (online shrink; 2-bit floor, whole layer, no static arm)
- 2612.18060 Downshift: part (pressure-driven downshift; serving metric only)
- 2608.23599 Geodesia-KV: part (one-way page demotion; perplexity only)
- ACL 2026.findings-acl.1314 Quantize What Counts: part (V-before-K evidence; static)
- 2603.08727 ARKV: part (actions under a cap are BF16/FP8/evict, not 2→1 bit)
- 2026.findings-acl.201 HqeKV, 2605.08317 RDKV: part (offline static allocation = the comparator class)
- 2510.10964 Not All Bits Are Equal: part (memory-optimal static choice for reasoning)
- 2610.03027 TaSQ: part (1-bit KV is usable with calibration; uniform)
- 2608.05326 QEvict, 2609.07966 MetaKV, 2609.33536 ElasticKV: different (promotion / admission-time choice / serving)
- 2606.03928 VaSE: part (risk: losing large-range values causes loops, so old values may matter)
- 2610.19605 PN-Mix, kv_cache_pareto_frontier/1: different (key-channel / question-guided upgrade)

Is the need real?
- Yes. PM-KVQ reports 10–100 GB of KV for long-CoT output and shows that filling memory before shrinking pays off.
- The open part is the step that matters when the final length is unknown. A static plan must fix its V1 fraction at admission; the online rule keeps everything at V2 until the cap is hit. Nobody has priced that gap, or checked whether 1-bit old values trigger VaSE-style loops.
- Practitioners today: KIVI/K2V2-style uniform codes, or PM-KVQ's online shrink to a static per-layer floor.

Strongest comparator
- PM-KVQ with its final width set to fill the cap, plus the best static K2/V-mix found by an HqeKV/RDKV-style offline search at equal final-token bytes. Include K2V2 with eviction (R-KV/SnapKV) as the third arm, per Not All Bits Are Equal.

Not opened or listing only: the full texts of Downshift, Geodesia-KV and Not All Bits Are Equal; TalkMosaic's "staircase" halving (arXiv:2409.13941), KVmix, Kitty and CommVQ, seen only in search listings.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v1), [Quantize What Counts](https://arxiv.org/html/2502.15075), [SemKV](https://arxiv.org/html/2608.28911), [Downshift](https://arxiv.org/abs/2612.18060), [Geodesia-KV](https://arxiv.org/abs/2608.23599), [TalkMosaic](https://arxiv.org/pdf/2409.13941), [KVmix](https://arxiv.org/pdf/2506.08018), [Kitty](https://arxiv.org/pdf/2511.18643), [CommVQ](https://www.arxiv.org/pdf/2506.18879), [1-bit visual KV](https://arxiv.org/html/2502.14882v1)

