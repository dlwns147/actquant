# Codex: STOP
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

# Claude: STOP
```
VERDICT: STOP
The method as written is PM-KVQ's progressive quantization. Its trigger is the
memory budget, and it steps stored blocks 16→8→4→2 bits. The goal's second bar
("better than progressive KV alone") cannot be met by progressive KV itself; only
an added component could meet it, and the question names none. Against a static
plan that fits at the last token, a nested step-down holds the same bits at the
cap and more bits before it, so the result is close to settled by construction.
Measuring it again would not change what a deployer picks.

Closest works (full text opened unless marked):
- PM-KVQ, arXiv:2505.18610v2 (v1 2025-05, v2 2026-07), https://arxiv.org/html/2505.18610v2
  §3.1: "once the memory budget is fully utilized, we apply a bit-width shrinking
  strategy … in the order of 16, 8, 4, and 2 bits". The Equivalent Right Shift is
  exact requantization (App. D). Table 7: KIVI at 16/8/4/2 bits scores
  21.88/36.67/39.38/32.08 on AIME-24; PM-KVQ at 2-2 bits scores 40.00.
  Same: every step. Differs in what is measured: the budget is KV only (§3.2),
  there is no peak measurement, no isolated progressive-vs-static ablation, no
  MATH or ZebraLogic, and no hybrid model.
- ARKV, arXiv:2603.08727 (2026-03), §IV-F: the tailor is "triggered when the KV
  cache reaches the limit". It keeps, demotes or evicts tokens. GSM8K at a
  512-token budget: 0.697 vs uniform quantization 0.010.
  Same trigger; differs by adding eviction and using short outputs.
- Downshift, arXiv:2612.18060 (2026-12, abstract only): "adapts the KV precision
  of running requests to memory pressure". It uses nested INT8→INT4→2-bit codes
  and frees blocks in place. Same mechanism; the metric is SLO miss rate, with no
  task accuracy.
- Geodesia-KV, arXiv:2608.23599 (seen only in near_rest, not opened): one-way
  page demotion; 15.490 vs KIVI-4 at 15.475 perplexity (PPL) at matched bits.

Ids:
2505.18610v2 / 2505.18610 PM-KVQ | same | trigger and step-down
2612.18060 Downshift | same mechanism | differs in metric (latency only)
2603.08727 ARKV | part | demotion at the cap plus eviction
2608.23599 Geodesia-KV | part | one-way demotion, PPL only
2609.33536 ElasticKV | part | fidelity driven by memory pressure, TTFT only
2611.29497 Gossamer | part | controller at the cap chooses quantize/evict/merge
2609.07966 MetaKV | different | one choice at admission, no reselection during generation
2610.11245 Read What Matters | different | read precision, not storage
2611.10096 Coordinated MP | different | multi-agent; matches PM-KVQ
2510.01290 ThinKV | part | thought-adaptive precision
2512.01953 / 2026.eacl-industry.9 KV Pareto | different | static frontier
2412.12706 MiKV-style token-precision (web only, not on file) | part | lower bits for less important tokens

Is the need real: yes. Long-CoT serving under a fixed GPU budget is what
PM-KVQ, Downshift and ARKV were built for. Today they use PM-KVQ-style shrinking
or nested-code downshift.
Still open, but it does not change the choice: nobody has measured the isolated
gain of progressive over static at equal measured whole-device peak.
PM-KVQ's gain also includes its calibration and allocation. That gap is real but
of unknown size. A deployer would still choose progressive, since it weakly
dominates static.

Strongest baseline a plan must beat: PM-KVQ (Equivalent Right Shift plus
block-wise integer-program allocation and positional calibration), or a
Downshift-style nested-code step-down, run at equal measured peak.
A new plan needs a component beyond KV step-down. In a hybrid model that would
be stepping down recurrent state or weights inside the same peak.
Not opened: Downshift full text, Geodesia-KV, ElasticKV.
```

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610v2)
- [ARKV](https://arxiv.org/html/2603.08727v1)
- [Downshift](https://arxiv.org/abs/2612.18060)
- [More Tokens, Lower Precision](https://arxiv.org/html/2412.12706v1)
- [SQuat](https://arxiv.org/html/2503.24358v2)
- [InnerQ](https://arxiv.org/pdf/2602.23200v2)

