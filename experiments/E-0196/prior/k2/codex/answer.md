```text
VERDICT: STOP
PM-KVQ already implements the proposed memory-triggered precision schedule. Comparing it against progressive KV alone compares the intervention with itself. The remaining benchmark question is open, but supplies no additional intervention.

Closest works

1. PM-KVQ (2025-05, revised 2026-07)
https://arxiv.org/pdf/2505.18610
§3.1, p.4: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy to accommodate more tokens by progressively reducing the bit-width of the existing KV Cache.”
Exactly the proposed trigger, action and timing, using 16→8→4→2 bits. Appendix C.8 explicitly explains the early-generation accuracy benefit. Table 8 beats static KVTuner by 6.04 and 2.71 percentage points on AIME24/25 under common GPU and batch constraints.

2. Downshift (2026-12)
https://arxiv.org/pdf/2612.18060
p.6: “When a running request fails to allocate, Downshift computes the block shortfall and reclaims blocks from other running requests by demoting them.”
Physical memory reclamation during decoding is implemented too. Its controller operates across concurrent requests. §4.2 reports −1.4 to +0.3 points versus FP8 on paired serving runs.

3. MultiAlloc (2026-10)
https://arxiv.org/pdf/2610.18642
Table 1, Llama-3-8B: “PM-KVQ (ICLR 2026) 423 MB 30.30 79.98 24.56 44.95”; “MultiAlloc (Ours) 423 MB 32.83 80.36 25.85 46.35”.
Static allocation wins by 1.40 average points on GPQA/GSM8K/LongBench-v2. Reported KV budgets, without the requested peak-memory comparison.

4. Gossamer (2026-11)
https://arxiv.org/pdf/2611.29497
p.7: “A = {Evict, Merge, Quantize}”
Overflow triggers utility-based token decisions. Fig.16 reports 55.0% MATH-500 at budget 256 on QwQ-32B.

5. Geodesia-KV (2026-08)
https://arxiv.org/pdf/2608.23599
§3.2: “Demotion of a block is allowed from 16 down to 4, but there is no promotion back”
Importance-guided page demotion. p.6 reports PG-19 perplexity 15.490 versus KIVI-4 15.475 at approximately five resident bits.

Local IDs (* listing only)

2505.18610v2 | same | budget-triggered progressive shrinking
2505.18610 | same | original PM-KVQ
2612.18060 | part | allocation failure triggers cross-request demotion
2611.29497 | part | overflow selects among three actions
2608.23599 | part | monotonic page demotion
2603.08727 | part | preservation, quantization and eviction under cap
2610.18642 | part | static budget allocation
2610.05685 | part | calibrated precision-count trade-off
2609.33536 | part | pressure-dependent executable fidelity
2612.14202 | part | shared mixed-precision storage backend
2510.01290* | part | thought-dependent precision
2610.19605* | part | norm-dependent key precision
2609.07966* | part | predicted peak selects whole-request configuration
2608.05326* | part | reversible window quantization
2605.08317* | part | joint eviction and precision allocation
2605.06675* | part | rate-distortion allocation
2608.28911* | part | semantic precision allocation
2609.37988* | part | learned context-dependent configuration
2512.19206* | part | query-dependent precision
2502.04420* | part | static layer precision
2506.08018* | part | static gradient-based allocation
2026.findings-acl.201* | part | offline hybrid allocation
ACL:2026.findings-acl.201* | part | same HqeKV
acl:2026.findings-acl.201* | part | same HqeKV
2402.02750* | different | fixed precision with residual window
2501.19392* | different | interlayer prediction
2607.16892* | different | capacity reservation
2607.16184* | different | changes expert weights

The need is real for memory-constrained reasoning deployments. PM-KVQ already addresses it. The remaining MATH/ZebraLogic advantage at equal measured peak is size unknown. A separate evaluation should compare full PM-KVQ, its progressive-only ablation and tuned final-length-feasible MultiAlloc/KVTuner, recording actual peak including conversion workspace and metadata. No selected full text failed to open.
```