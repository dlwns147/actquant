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
