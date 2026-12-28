I found no published work that does this, so the verdict is GO. ThinKV and ReCo show that compression lengthens generation; MetaKV and Downshift choose compression from memory and quality, not remaining length.

```
VERDICT: GO — nobody predicts, for each candidate cut, how many more tokens the run will need and then picks the cut under a hard memory cap; how much that choice gains is unmeasured (size unknown, first measurement). The length cost it targets is measured: up to 5.1x longer output under quantization (ThinKV Fig. 10(d)) and +39-79% under eviction (ReCo §2.2).

Closest works:
- ThinKV arXiv:2510.01290 (2025-10), §2: "aggressive quantization inflates L_gen, eroding the memory savings"; memory model Mem ∝ (I+b·L_gen)·a·β. Shares: the length term in memory. Differs at the decision step: it sets precision by thought type and predicts no length.
- ReCo arXiv:2608.04771 (2026-08, new), §2.2: R-KV at 25% raised length 3268.7→4538.1 (+38.8%) and 4409.8→7891.7 (+79.0%). Eq. 1 sets retention from a process reward; §3.3 "stop and commit when PPL(a) ≤ τ_p" after a closing prompt. Shares: compression coupled to the reasoning, plus a forced-answer probe. Differs: no memory cap as input, no length prediction per cut, dense models only, eviction rather than precision.
- MetaKV arXiv:2609.07966 (2026-09): LightGBM predicts "latency and peak memory utilization for all candidate configurations", choosing once before generation. Differs: decides once at the start, not when memory fills; no probe; no recurrent state.
- Downshift arXiv:2612.18060 (2026-12): "adapts the KV precision of running requests to memory pressure"; abstract only. Differs: no length or answer term in its choice.
- Remaining-length probe arXiv:2607.05316 (v2 2026-11): abstract only. Used for length steering; no compression, no memory use.

Ids from files:
2510.01290 part (length step) | 2609.07966 part (choice step, at start only) | 2612.18060 part (cut under pressure) | 2607.05316 part (length estimate) | 2603.10335 part (length estimate, no compression) | 2612.12491 part (probe step: stops when two short answers agree; abstract only) | 2611.29497 part (picks action under cap; utility not visible in abstract) | 2607.16892 different (reservation) | 2608.15797 different | 2612.11997 part (forced answer recovers ~20% of lost accuracy) | 2612.12635 part (forced stop) | 2609.03633 part (injected-exit failure) | 2611.21946 part (commit) | 2611.12127, 2612.29580 part (state precision lengthens output, bf16 only) | 2606.25519 part (inflation) | 2505.18610 part (baseline, progressive bit cuts) | 2612.07603 different (state slots)

Is the need real: yes. ThinKV Table 4: at 3.5 bits, length inflation "negates most of the compression gains" (1.1x throughput). Serving engines today drop bits or evict by a fixed rule (Downshift, PM-KVQ, Gossamer), or preempt.

Baselines a plan must beat: PM-KVQ-style progressive cuts and a Downshift-style "drop bits on pressure" rule at the same cap. For the probe step, compare with ReCo's close-and-score and the agreement rule of 2612.12491. Note: forcing an answer out of a partial trace fails on 42% of cases a free continuation solves (arXiv:2604.06613 via search; I did not verify the numbers). That threatens the probe step directly.

Settings:
- PM-KVQ widths: the paper uses 16>8>4>2 and keeps the first token exact; ours 4>3>2 without it (inherited from the user). Size of the effect unmeasured.
- Quantization plus eviction together reduce length inflation (ThinKV §2). Arms with no eviction (all of them) may make the length term look larger than it is in practice.
- 2611.38968's grid losses were measured without PW (noted in your settings).
- Others (AWQ W4, sampling, exact window, KIVI code, metric): no published work found that sets them otherwise.

Seen only in a listing or abstract: Downshift, 2607.05316, 2612.12491, Gossamer, 2604.06613. The ReCo PDF did not open; its HTML did. 2611.38968 and 2610.39931 were not opened.
```

Sources:
- [ThinKV](https://arxiv.org/html/2510.01290)
- [ReCo, 2608.04771](https://arxiv.org/html/2608.04771v1)
- [MetaKV](https://arxiv.org/html/2609.07966)
- [Downshift](https://arxiv.org/abs/2612.18060)
- [Remaining-length probe, 2607.05316](https://arxiv.org/abs/2607.05316)
- [Risk-adaptive probe scheduling, 2612.12491](https://arxiv.org/abs/2612.12491)
- [Gossamer](https://arxiv.org/abs/2611.29497)
- [Forced-answer gap, 2604.06613](https://arxiv.org/html/2604.06613v2)
