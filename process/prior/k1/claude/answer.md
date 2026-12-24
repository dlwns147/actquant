```
VERDICT: STOP

Closest works (full text opened unless marked):
- arXiv:2612.29580, Dec 2026, "Cannot Forget, Cannot Stop". §4.3: "Keeping the slowest 10% in fp32 removes most of the degradation" (88% [77,99] of excess budget hits, Qwen3.5-9B). App. G: "Shortening the memory of the slowest 10% of heads leaves accuracy 0.7 points below fp32 while using 15% fewer tokens" (Qwen3.6-35B-A3B, 64K budget, −0.7 [−3.6, 2.0]). In that arm more answers are correct by 16K and 32K than with fp32. This paper has your steps 1–2 (slow heads delay </think>; precise slow heads fix it) and your from-start baseline. The store never changes during a generation (§4.1), and memory is not matched.
- arXiv:2611.38968, Nov 2026, joint KV and state quantization. It states "the state should be the last memory to lose bits at long context, and the KV cache the first." At 32K, a 6-bit versus 16-bit state is 1.4% of total memory. It differs from yours in using uniform widths that never change.
- arXiv:2611.40077, Nov 2026, "Forget Faster, Think Shorter". A static κ=2 on every decay rate raises 2B MATH-Dev from 66.5 to 76.0, "mainly from more traces finishing within the budget". No subset of heads and no timing were tested (Limitations).
- arXiv:2608.27513, Aug–Sep 2026, DAMP (abstract only). Offline, decay-aware FP16 channels over INT8, about 9.9 bits, close to FP32 on reasoning. The plan is fixed offline.

What decides it:
(a) Late narrowing frees little memory: at long context the state is about 1.4% of total.
(b) There is little accuracy left to gain: shortening from the start is already within 0.7 points of fp32 (CI includes 0) and beats it at tighter budgets.
(c) The mechanism runs the wrong way. Round-to-nearest narrowing stalls decay, so the slow heads forget less, not more (2612.29580 abstract). Only stochastic rounding or a decay scale avoids this.
No one has tested a schedule that changes during generation. But its upper bound is under 1 point and about 1.4% of bytes, which would not change what someone deploys.

Ids:
2612.29580 same (steps 1–3, plus the from-start baseline) | 2611.38968 part (memory split; state should lose bits last) | 2611.12127 part (bf16 nearest rounding lengthens thinking; same-width SR fixes it) | 2611.40077 part (static forgetting) | NeurIPS2026-LCFM-173810 / NeurIPS2026:173810 / 2610.15139 part (allocation worth about as much as dropping the state) | 2505.18610 / 2505.18610v2 PM-KVQ part (bits narrow as length grows, KV only) | 2611.37751 RTAQ part (protect components that matter for stopping; weights) | 2606.15007, 2604.12374 part (SR state cache) | 2610.29545, 2609.38169, 2608.30386, 2609.04490, 2611.21946, 2610.19934, 2612.01267, 2610.13778 different (fixed codecs or other axes) | all remaining ids different (KV-only, weights, or interpretability)

Is the need real? Yes. Serving engines (vLLM, SGLang) store the state in bf16, and DAMP and STEPQuant compress it. Today the practice is a fixed state format (fp32, SR-bf16, or mixed precision chosen offline), not a schedule.

What a plan must beat: the slowest 10% of heads shortened from the start (2612.29580 App. G), combined with a state stored with SR or error feedback at the best fixed KV/state split (2611.38968: KV4+S8).

Not verified: the Table 21 columns came through garbled in the fetch, so I quote only the sentence. DAMP abstract only. 2611.12127 seen in a search listing only.
```

Sources: [2612.29580](https://arxiv.org/html/2612.29580) · [2611.38968](https://arxiv.org/html/2611.38968) · [2611.40077](https://arxiv.org/html/2611.40077) · [2608.27513](https://arxiv.org/abs/2608.27513) · [2611.12127](https://arxiv.org/pdf/2611.12127)
