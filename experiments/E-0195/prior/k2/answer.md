# Codex: GO
```text
VERDICT: GO — The gain from dynamically reallocating actual runtime bytes between recurrent state and growing KV versus the best fixed state precision plus progressive KV is size unknown. Measure this first.

Steps
1. During uninterrupted decoding, observe occupied bytes against a fixed cap.
2. On overflow, select the oldest resident token blocks.
3. Repeatedly lower their precision until allocations fit.
4. Decide whether sacrificing recurrent-state precision instead preserves more answer quality per byte.

Closest works

PM-KVQ (July 2026 revision)
https://arxiv.org/pdf/2505.18610
§3.1, p.4: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. Implements 16→8→4→2 during generation. §3.2 allocates across transformer layers. Appendix C.8 confirms length-dependent precision. No explicit oldest-first selection or recurrent allocation.

AgeTieredKV (September 2026 implementation)
https://veloxquant.dev/docs/algorithms/age-tiered/
Method: “On every step, the whole per-(batch, head) buffer is re-tiered from its current age”. Implements oldest-first staged precision through fixed age boundaries. Benchmark reports 13.20 versus 2.23 perplexity for 8/4/2 versus uniform INT4, at unequal realized bits (2.12 versus 4). Simulated storage.

Downshift (December 2026)
https://arxiv.org/pdf/2612.18060
§3.4: “it demotes the requests that free the most blocks until the shortfall is covered.” Physically releases packed blocks during decoding. Excludes the requesting sequence from memory-pressure demotion.

Gossamer (November 2026)
https://arxiv.org/pdf/2611.29497
p.7, Eq.2: “A = {Evict, Merge, Quantize}”. Acts on overflow using lowest utility rather than age. KV only.

Joint KV-Cache and Recurrent-State Quantization (November 2026)
https://arxiv.org/pdf/2611.38968
p.11: “At long context the KV cache is the footprint and the state is a rounding error on the memory axis”. Table 1 reports KV4/S6 with error feedback at 32% nominal footprint (512 tokens), GSM8K 55.5% versus 60% BF16. Simulated fixed configurations exclude the full-precision feedback residual from cache accounting. This does not establish an achievable runtime frontier.

Need and comparison

Serving operators face real allocation failures. Downshift p.8 reduces agentic workload SLO misses from 27% to 1% against FP8 offloading. Compare against tuned fixed recurrent precision combined with PM-KVQ and physically reclaimable Downshift-style pages, plus utility-based selection. Match measured peak device bytes including residuals and conversion workspace, generation horizon and latency. Measure answer accuracy and completion rate. Specify what happens when every block reaches minimum precision.

IDs — † listing/notes only. All five primary sources above opened.

arXiv:2505.18610v2 | part | cap-triggered staged KV shrinking, layer allocation.
arXiv:2505.18610 | part | same paper.
arXiv:2612.18060 | part | pressure-triggered physical reclamation across requests.
arXiv:2611.29497 | part | overflow-triggered utility allocation.
arXiv:2611.38968 | part | joint fixed precision grid.
arXiv:2608.23599 | part | graded pages become immutable after retirement.
arXiv:2612.14202 | part | mixed-precision policy execution infrastructure.
arXiv:2603.08727 † | part | capped importance-based demotion and eviction.
arXiv:2402.02750 † | part | recent residual window, single demotion.
arXiv:2510.01290 † | part | thought-dependent precision.
arXiv:2609.07966 † | part | configuration selected before generation.
arXiv:2609.32663 † | part | offline distance-dependent retention.
arXiv:2610.18642 † | part | budgeted precision allocation.
arXiv:2605.08317 † | part | joint KV eviction and quantization.
arXiv:2605.06675 † | part | rate-distortion allocation.
arXiv:2608.28911 † | part | semantic precision assignment.
arXiv:2610.05685 † | part | byte-matched precision/count tradeoff.
arXiv:2609.24298 † | part | KV bit/rank allocation.
arXiv:2610.25431 † | part | decoder-layer cache allocation.
arXiv:2609.02029 † | part | hybrid KV residency budget.
arXiv:2610.14754v2 † | different | recurrent signals select KV eviction.
OpenReview:b47jrUdTcU † | part | recurrent signals and age quotas.
arXiv:2611.07552 † | part | fixed heterogeneous recurrent ranks.
arXiv:2612.28739 † | part | online recurrent projection.
arXiv:2611.14246 † | part | adaptive recurrent low-rank compression.
arXiv:2608.27513 † | part | decay-based recurrent precision.
arXiv:2609.38169 † | part | recurrent quantization sensitivity.
arXiv:2610.39931 † | part | recurrent bit allocation and write windows.
arXiv:2609.30950 † | part | low-bit recurrent storage.
arXiv:2610.15709 † | part | recurrent update preservation.
arXiv:2612.07603 † | different | resting-state compression.
arXiv:2608.30386 † | different | recurrent checkpoint compression.
arXiv:2612.17776 † | different | joint prefix reuse scheduling.
arXiv:2607.16184 † | part | trades expert precision against KV growth.
arXiv:2607.16892 † | different | reserves memory under length uncertainty.
arXiv:2609.33536 † | part | mixed-fidelity KV runtime.
arXiv:2608.07855 † | different | compression at tool commits.
arXiv:2605.23200 † | part | adaptive segment retention.
arXiv:2610.03007 † | part | capped payload-aware eviction.
arXiv:2610.37921 † | part | fixed-size dictionary cache.
arXiv:2502.04420 † | part | static layer precision search.
arXiv:2605.18475 † | different | global model bit allocation.
arXiv:2510.10964 † | part | memory-optimal reasoning configurations.
OpenReview:b6qQmQ2F13 † | part | same configuration tradeoff.
arXiv:2512.01953 † | part | model/cache memory frontier.
2026.eacl-industry.9 † | part | same frontier.
ACL:2026.eacl-industry.9 † | part | same frontier.
doi:10.18653/v1/2026.eacl-industry.9 † | part | same frontier.
2026.findings-acl.201 † | part | hybrid KV quantization and eviction.
ACL:2026.findings-acl.201 † | part | same allocation.
acl:2026.findings-acl.201 † | part | same allocation.
rStation:kv_cache_pareto_frontier/9 † | part | recurrent crossover cost accounting.
rStation:kv_cache_pareto_frontier/1 † | part | selective higher-precision pages.
```

# Claude: STOP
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

