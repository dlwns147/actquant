```
VERDICT: STOP
Budget-triggered, staged requantization of existing KV entries (16→8→4→2) during
long decoding is already published (PM-KVQ), and a runtime version exists (Downshift).
For the recurrent state, the published evidence says to keep its bits and take them
from the KV cache. The one thing left is the order of demotion (oldest first versus
the whole cache), and nobody has measured what that is worth.

Closest works
- PM-KVQ, arXiv:2505.18610 (2025-05, v2 2026-07), opened §3.1: "we initially store the
  KV Cache in 16-bit… Once the memory budget is fully utilized, we apply a bit-width
  shrinking strategy… in the order of 16, 8, 4, and 2 bits." §4.1.2 keeps the first and
  last 128 tokens at 16 bits. Same as the question at every step. It differs on two:
  it does not say the oldest blocks go first (it shrinks "the existing KV Cache"), and
  it has no recurrent state. It never tests the schedule against a fixed bit width at
  equal memory. The nearest numbers are Table 2: 40.21 vs 40.00 AIME, a confounded
  comparison.
- Downshift, arXiv:2612.18060 (2026-12), abstract only: "frees memory blocks in place
  by dropping low-order bits, down to INT4 or 2-bit codes, within one decode step,"
  driven by memory pressure. Same mechanism, aimed at serving. It does not say which
  blocks go first.
- Joint KV/state quantization, arXiv:2611.38968 (2026-11), opened: state and KV are
  equal in size at T* ≈ 768 tokens. Long context: "bits should be removed from the KV
  cache first and the state should keep its bits" (§8). Only fixed pairs are tested,
  with no online schedule.
- ARKV, arXiv:2603.08727 (2026-03), opened §IV-F: under a cap, tokens are kept in BF16,
  demoted to FP8 or evicted. Ranking is by heavy-hitter score, not age.
- SAQ, arXiv:2410.18441 §4.2 (search listing only): bits halve every S tokens, so older
  tokens get fewer bits. Age-based, not budget-triggered. No benchmarks found.
- KVmix, arXiv:2506.08018 (abstract): recent tokens kept at full precision, older ones
  compressed. Its PDF would not open (too large).

Ids from the files
- 2505.18610v2 / 2505.18610 PM-KVQ: same (steps 1–3; only the order is unstated)
- 2612.18060 Downshift: same mechanism (step 3), serving setting
- 2603.08727 ARKV: part (demotes under a cap, but by score, not age)
- 2608.23599 Geodesia-KV: part (one-way page demotion by attention mass; per file note, the full text was not read)
- 2611.29497 Gossamer: part (quantize, merge or evict when over the cap)
- 2609.33536 ElasticKV: part (fidelity reduced under memory pressure)
- 2510.01290 ThinKV: part (precision set by thought type, not age)
- 2609.07966 MetaKV: different (one choice per prompt at admission)
- 2026.findings-acl.201 HqeKV, 2512.01953 KV Pareto, 2510.10964 / b6qQmQ2F13: different (static allocations)
- 2612.29580, sglang#51531, 2610.15139: decide the state step (shrinking the state is costly)
- 2511.18643 Kitty, 2610.19605 PN-Mix, 2609.02029 HeadWiseKV: different (static or by channel/head)

Is the need real? Yes. People running long chain-of-thought at a fixed memory size
(PM-KVQ's setting) and serving engines facing memory pressure (Downshift) both have it.
Today they use PM-KVQ-style shrinking or a static low-bit KV with a full-precision
recent window (KIVI-style). The recurrent state is not a good place to save memory.
sglang#51531 shows a BF16 state already costs -0.079 MATH-500 accuracy on Qwen3.5-9B,
and arXiv:2612.29580 shows it adds +21.4 pp budget hits. Both are file notes; I did not
open them.

What a plan must compare with: PM-KVQ (progressive 16→8→4→2 with block allocation and
a protected sink/recent window), plus a static FP32 state, at equal measured peak
memory. A secondary baseline is a static K2V2/K4V4 cache with a BF16 recent window.
The only open gap is oldest-first versus whole-cache shrinking. Its size is unknown,
and it would not change what someone adopting PM-KVQ does unless it is measured first.

Seen only in a listing: SAQ, Downshift (abstract only), Geodesia-KV (abstract only).
Would not open: the KVmix PDF.
```

Sources:
- [PM-KVQ](https://arxiv.org/html/2505.18610v2)
- [Downshift](https://arxiv.org/abs/2612.18060)
- [Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/html/2611.38968)
- [ARKV](https://arxiv.org/html/2603.08727v1)
- [SAQ (arXiv 2410.18441)](https://arxiv.org/pdf/2410.18441)
- [KVmix](https://arxiv.org/abs/2506.08018)
- [Geodesia-KV](https://arxiv.org/abs/2608.23599)
