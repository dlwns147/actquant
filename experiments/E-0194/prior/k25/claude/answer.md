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
