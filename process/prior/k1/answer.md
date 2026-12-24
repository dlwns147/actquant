# Codex: GO
```text
VERDICT: GO
The accuracy gain from delaying selective forgetting until KV growth consumes spare memory, against equally memory-constrained static precision and immediate forgetting, remains unmeasured. Size unknown.

Closest works

December 2026 — Cannot Forget, Cannot Stop
https://arxiv.org/pdf/2612.29580
Appendix E, Table 16, Qwen3.5-9B:
“fp32, slowest 10% shortened 30.2 −10.7 [−13.3, −8.2] 65.8 +7.5 [5.1, 9.8] 0.87”
Immediate shortening already gains 7.5 accuracy points over FP32. Table 1 shows protecting those heads removes 88% of excess budget hits. Appendix D shows bf16 decreases closing-token log probability by 1.87 nats. Crucially, ordinary narrowing can impede forgetting. The selective layout is emulated (p.12).

November 2026 — Forget Faster, Think Shorter
https://arxiv.org/pdf/2611.40077
§2, p.4: “We instead multiply every decay rate by one factor, shared by all heads”
Appendix Table 3 reports 11.7–18.6% shorter MATH-500 thinking. The intervention is global and fixed throughout generation.

August 2026 — DAMP
https://arxiv.org/pdf/2608.27513
§5, p.9: “under a fixed total memory budget for recurrent states and the KV cache.”
Offline decay-aware precision allocation achieves 83.82 versus 85.46 FP32 on AIME26 at 9.9 bits. The joint-budget experiment measures serving latency and cache reuse.

October 2026 — Low-Bit GDN Recurrent-State Quantization
https://arxiv.org/pdf/2610.39931
Appendix B, p.17: “Inference uses the frozen bit widths and pivots for each configuration.”
GGA+PW achieves 69.83 versus STEP+PW 63.67 on 4B. It protects recent writes without changing head widths during decoding.

November 2026 — Joint KV-Cache and Recurrent-State Quantization
https://arxiv.org/pdf/2611.38968
Limitations, p.11: “Quantization is simulated”
Joint KV4/S6 GSM8K accuracy rises from .100 to .555 with feedback, which requires an additional residual buffer.

Candidate IDs — full text inspected above

2612.29580 | part | both selective interventions, no delayed switch
2611.40077 | part | constant global forgetting
2608.27513 | part | static decay-aware allocation
2610.39931 | part | frozen allocation and recent-write protection
2611.38968 | part | static joint precision grid

Additional candidates — project listings only

2611.12127 | part | precision-induced thinking inflation
sglang#51531 | part | deployment truncation and accuracy
2608.30386 | part | decay-aware checkpoint compression
2609.30950 | part | state-error retention
2609.38169 | part | writeback sensitivity
2610.15709 | part | preserving small writes
2610.29545 | part | periodic state rounding
2609.39185 | part | rounding-error control
2610.15139 | part | dynamic scale feedback
NeurIPS2026-LCFM-173810 | part | scale feedback
NeurIPS2026:173810 | part | scale feedback
2612.12939 | part | memory-length-aware pruning
2612.28739 | different | online rank compression
2611.07552 | different | fixed state projection
2612.07603 | part | precision changes between resting and running
2609.33477 | different | suffix replay
2612.21548 | different | trained memory redistribution
2610.14754v2 | part | recurrence guides KV eviction
2609.02029 | part | hybrid head residency
2510.08525 | part | reasoning-sensitive KV heads
2610.19605 | part | mixed key precision
2505.18610 | part | progressive KV precision
2505.18610v2 | part | progressive KV precision
2612.18060 | part | memory-triggered KV narrowing
2612.14202 | part | mixed KV serving policies
2510.01290 | part | thought-dependent KV compression
2611.29497 | part | constant-budget reasoning cache
2510.10964 | part | memory-optimal reasoning
OpenReview:b6qQmQ2F13 | part | memory-optimal reasoning
2610.05685 | part | equal-byte reasoning tradeoff
2611.14418 | part | decoding-time weight escalation
2611.37751 | part | termination-aware expert precision
2612.12491 | part | adaptive early termination
2612.12635 | part | forced termination
2606.00206 | part | answers available before stopping
2606.02011 | part | loop rescue
2606.02011v2 | part | loop rescue
2612.11997 | part | compression-induced nontermination
2610.19934 | part | answer commitment after pruning
2609.39801 | part | token-level stopping correction
2606.25519 | part | quantization-induced length inflation
2604.10044 | different | repetitive suffix removal
2609.03633 | different | forced closing-token behavior

Need and decisive comparison

Hybrid serving operators face real accuracy losses when shrinking recurrent storage. Existing remedies include stochastic rounding, compensated decay, selective FP32 and explicit decay acceleration.

Compare the best validated static allocation with immediate slow-head shortening, including their combination, under identical measured peak bytes, token limits and sampling. Charge KV, scales, residuals and conversion buffers.

First establish that late narrowing actually accelerates forgetting and increases closing probability on identical prefixes. Then measure paired final-answer accuracy against those controls. KV occupancy alone does not establish that solving is complete.

All five principal PDFs opened successfully.
```

# Claude: STOP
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

