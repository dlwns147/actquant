# Codex: GO
```text
VERDICT: GO
The KV-first rule is published, but whether demoting a live recurrent state buys additional usable context at acceptable accuracy under a true shared memory cap remains open. Size unknown.

Steps
1. Observe occupied bytes as decoding advances.
2. When the next allocation would overflow, downgrade resident KV blocks.
3. Exhaust the selected KV precision reductions before reducing recurrent-state precision.
4. Spend reclaimed bytes on additional low-precision KV blocks.

Closest works

PM-KVQ (2026-07 revision)
https://arxiv.org/html/2505.18610v2
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens by progressively reducing the bit-width of the existing KV Cache.”
Already does steps 1–2 and 4. No recurrent state.

Joint KV-Cache and Recurrent-State Quantization (2026-11)
https://arxiv.org/html/2611.38968v1
§8: “bits should be removed from the KV cache first and the state should keep its bits.”
Already establishes the ordering at long context. Recommends reducing state with error feedback before KV2. Static simulated configurations. Figure 1 explicitly retains a full-precision residual outside reported cache accounting.

Downshift (2026-12)
https://arxiv.org/html/2612.18060v1
§3.4: “When a running request fails to allocate, Downshift computes the block shortfall and reclaims blocks from other running requests by demoting them.”
Implements physical reclamation across requests. No recurrent-state decision.

StateTier (2026-12)
https://arxiv.org/html/2612.07603v1
§3.2: “Each running request owns exactly one fp32 state.”
Shares one byte pool with KV but compresses resting checkpoints. Table 1 reports Qwen3.5-9B zero-shot MATH-500 losses of 11.1 points for running bf16 versus 0.6 for StateTier.

ARKV (2026-03)
https://arxiv.org/html/2603.08727v1
§IV-F: “At each step, tokens outside a protected window of size W are reassigned as follows:”
Ranks tokens for retention, quantization and eviction rather than waiting for overflow.

IDs (remaining entries marked L were assessed from local listings only)

arXiv:2505.18610v2 | same | KV-only method, steps 1–2,4
arXiv:2505.18610 | same | original PM-KVQ record
arXiv:2611.38968 | part | joint ordering, static widths
arXiv:2612.18060 | part | pressure-triggered physical KV reclamation
arXiv:2612.07603 | part | shared pool, protects running state
arXiv:2603.08727 | part | continuous token reassignment
arXiv:2609.33536 | part | L, pressure-driven KV fidelity
arXiv:2611.29497 | part | L, overflow triggers competing compression actions
arXiv:2608.23599 | part | L, one-way page demotion
arXiv:2612.14202 | part | L, mixed-precision KV runtime
arXiv:2607.16184 | part | L, trades expert-weight precision for KV capacity
arXiv:2610.05685 | part | L, KV precision versus token count
arXiv:2610.18642 | part | L, budgeted KV precision
arXiv:2605.08317 | part | L, rate-distortion allocation with eviction
arXiv:2605.06675 | part | L, KV rate-distortion allocation
arXiv:2609.07966 | different | L, selects whole-prompt configuration
arXiv:2610.25431 | different | L, offline layer allocation
arXiv:2609.02029 | part | L, hybrid head residency
OpenReview:b47jrUdTcU | different | L, recurrent signals guide retention
arXiv:2610.14754v2 | different | L, recurrent signals guide eviction
arXiv:2610.14754 | different | L, same GateSight record
rStation:kv_cache_pareto_frontier/1 | part | L, mixed-width hybrid pages
rStation:kv_cache_pareto_frontier/9 | part | L, recurrent-state crossover accounting
arXiv:2611.07552 | different | L, fixed state projection ranks
arXiv:2608.27513 | part | L, recurrent precision allocation
arXiv:2610.39931 | part | L, recurrent allocation and write windows
arXiv:2609.30950 | part | L, recurrent storage distortion
arXiv:2610.15709 | part | L, preserving low-bit state updates
github:tomalmog/carrykernel | part | L, explicitly charges residual bytes
arXiv:2612.17776 | different | L, joint checkpoint reuse
arXiv:2611.26153 | different | L, state migration and scheduling
arXiv:2610.11245 | different | L, changes reads without reclaiming storage
arXiv:2607.16892 | different | L, output-length reservation
2026.findings-acl.201 | part | L, offline quantization/eviction
ACL:2026.findings-acl.201 | part | L, same HqeKV record
acl:2026.findings-acl.201 | part | L, same HqeKV record

Need and decisive comparison

Hybrid serving operators face a real capacity/accuracy trade-off. Joint quantization §6 reports GSM8K falling from 60.0% to 34.5% with eight-bit state, recovering to 60.0% with feedback. That does not measure late demotion.

Compare against PM-KVQ with protected running state, Downshift-style in-place reclamation, StateTier, and the best static joint split. Measure additional completed tokens and paired answer accuracy at identical packed peak bytes, including residuals, scales and conversion workspace. Derive the switch from marginal quality loss per reclaimed byte. The priority rule alone offers little novelty.

All five linked full texts opened.
```

# Claude: STOP
```
VERDICT: STOP
The core is already published. Lowering cache precision only when the budget fills is PM-KVQ, and demoting live KV blocks under memory pressure is Downshift. The joint rule ("take bits from the KV first, the state last") is a stated recommendation in 2611.38968. The piece nobody has run is the online version on a hybrid. It would reproduce that ordering, and its new lever, lowering state precision at run time, is the one the same source measures as the costly one (4-bit state 0.3–1.8 nats vs ≤0.03 for 4-bit KV). It would not change what a practitioner deploys.

Closest works (full text opened unless marked):
- PM-KVQ, arxiv.org/abs/2505.18610 (2025-05, v2 2026-07). §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2 bits." §4.3: shrinking "is triggered only when memory is fully utilized." Table 2: Qwen-7B AIME24 40.00 vs KIVI 32.08 at batch 40. Shares: the trigger and progressive lowering. Differs: dense models only, no recurrent state.
- Downshift, arxiv.org/abs/2612.18060 (2026-12). §3.4: it "demotes the requests that free the most blocks until the shortfall is covered," and "raises the precision of newly written pages one rung at a time" when pressure eases. Layers are demoted in the order of an offline damage profile (§5.2). Table 6: no rung is distinguishable from BF16. Shares: in-place demotion of live blocks against a memory cap. Differs: no hybrid models and no state (none mentioned anywhere I read). I read 100K of its 108K characters.
- Joint KV-Cache and Recurrent-State Quantization, arxiv.org/abs/2611.38968 (2026-11). §6.3: "the state should be the last memory to lose bits at long context, and the KV cache the first." §8: under tighter memory, "reduce the state bits under error feedback rather than taking the KV cache to 2 bits." Shares: the joint ordering on Qwen3.5. Differs: the allocation is static, a grid at fixed lengths, with no online policy.
- ARKV, arxiv.org/abs/2603.08727 (2026-03). §IV-F: the tailor is "triggered when the KV cache reaches the limit" and keeps, quantizes or evicts each token by score (Table II: 0.972 of full LongBench). Differs: dense models, and eviction is part of the policy.
- StateTier, arxiv.org/abs/2612.07603 (2026-12). One elastic pool for running states, checkpoints and KV. Under pressure it evicts checkpoints and never lowers precision. "Outputs are unchanged" (App. B).

Ids from the files:
2505.18610 same (step: trigger + progressive lowering) | 2612.18060 same for the KV part (live demotion) | 2611.38968 part (ordering, static) | 2603.08727 part (cap-triggered demotion, dense) | 2611.29497 Gossamer part (cap-triggered choice among evict/merge/quantize; listing only) | 2609.33536 ElasticKV part (lower fidelity under pressure; listing only) | 2612.07603 part (joint pool, no precision change) | 2609.07966 MetaKV part (chosen once at admission) | 2607.16184 PagedWeight part (run-time precision trade, weights vs KV) | 2610.15139 / NeurIPS LCFM-173810 different (static state allocation) | 2502.04420, HqeKV different (offline static) | 2609.02029 different (eviction) | 2510.10964 different (dense, static) | 2604.12374, 2606.15007 different (fixed state format) | 2610.11245 different (read-time precision) | rStation/1 different (static page upgrade)

Is the need real: yes. A vLLM RFC (#55196) reports fp8 KV saving little on Mamba/GDN hybrids, and state-dtype options there stop at 16 bit (seen only in a search listing). What people do today: run state at FP32 or BF16 (StateTier, SGLang), or INT8 with stochastic rounding (Nemotron 3), and compress KV separately.

Strongest baseline a plan must beat: PM-KVQ or Downshift-style demotion on the attention KV, with the state held at a static 6–8 bits with error feedback (2611.38968).

Not opened: the Gossamer and ElasticKV full texts. Downshift's last 8K characters were not read.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610v2), [Downshift](https://arxiv.org/html/2612.18060), [Joint KV/State](https://arxiv.org/html/2611.38968), [ARKV](https://arxiv.org/html/2603.08727), [StateTier](https://arxiv.org/html/2612.07603), [vLLM #55196](https://github.com/vllm-project/vllm/issues/55196), [hybridquant](https://github.com/skytinstone/hybridquant)

