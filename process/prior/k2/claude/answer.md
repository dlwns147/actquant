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
