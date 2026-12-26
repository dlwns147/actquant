# Codex: GO
```text
VERDICT: GO — Whether lowering live recurrent-state precision first beats demoting historical KV first under the same growing memory constraint remains unmeasured, size unknown.

The proposed steps
1. Start with sufficient recurrent precision to preserve learned forgetting rates.
2. Monitor combined resident bytes as KV grows.
3. At pressure, choose between recurrent-state demotion and historical KV demotion.
4. Continue decoding with the converted memory and higher-precision fresh KV writes.

Closest published work

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), November 2026, p. 6. “The frontier at long context therefore shows how the memory axis moves, not how the loss changes with T.” Already solves the static allocation problem. Extrapolates footprints using 512-token loss. Leaves step 3 during generation open.

[Downshift](https://arxiv.org/pdf/2612.18060), December 2026, §3.4. “Once decoding is fast again, the controller raises the precision of newly written pages one rung at a time.” Implements pressure-triggered demotion and subsequent higher-precision writes. Selects running requests for KV demotion without a recurrent-state alternative.

[PM-KVQ](https://arxiv.org/pdf/2505.18610), May 2025, revised July 2026, §3.1. “During generation, we initially store the KV Cache in 16-bit format to alleviate the large cumulative quantization error.” Progressively shrinks existing KV at capacity through 16/8/4/2 bits. Covers the KV branch.

[Cannot Forget, Cannot Stop](https://arxiv.org/pdf/2612.29580), December 2026, Table 1. “Slowest 10% 77 +2.6 −3.0 88 [77, 99]”. Protecting slow heads in FP32 removes 88% of excess budget hits on Qwen3.5-9B. Establishes step 1 with fixed protection.

[DAMP](https://arxiv.org/pdf/2608.27513), August 2026, p. 10. “It ranks key channels using quantization error and decay-based error retention estimated during calibration, then realizes the allocation as a static mixed-precision layout.” Supplies allocation theory within recurrent memory.

File IDs — full texts above, all other IDs listing only. No selected PDF failed to open.

arXiv:2611.38968 | part | Joint static frontier.
arXiv:2612.18060 | part | Pressure and fresh-write recovery.
arXiv:2505.18610v2 | part | Capacity-triggered KV shrinking.
arXiv:2505.18610 | part | Same PM-KVQ work.
arXiv:2612.29580 | part | Protect slow forgetting.
arXiv:2608.27513 | part | Decay-aware fixed allocation.
arXiv:2611.12127 | part | State rounding from generation start.
arXiv:2612.07603 | part | Running versus resting state precision.
arXiv:2608.30386 | part | Decay-aware checkpoint compression.
arXiv:2609.38169 | part | Temporal state-error propagation.
arXiv:2609.30950 | part | State-error sensitivity.
arXiv:2610.39931 | part | Gradient allocation and buffered writes.
arXiv:2609.38166 | part | Periodic state conversion.
arXiv:2610.29545 | part | Buffered state rounding.
arXiv:2610.15709 | part | Preserve small state updates.
arXiv:2609.39185 | part | State rounding correction.
arXiv:2611.01864 | part | Recurrent rounding accumulation.
arXiv:2610.15139 | part | Scale-state feedback.
NeurIPS2026-LCFM-173810 | part | Same feedback mechanism.
NeurIPS2026:173810 | part | Same feedback mechanism.
arXiv:2611.40077 | different | Intentionally changes forgetting.
arXiv:2611.07552 | different | Fixed state rank allocation.
arXiv:2612.28739 | different | Online basis updates at fixed ranks.
arXiv:2608.23599 | part | Irreversible KV page demotion.
arXiv:2603.08727 | part | Online demotion with protected recent KV.
arXiv:2611.29497 | part | Pressure-triggered KV action selection.
arXiv:2612.14202 | part | Mixed-precision KV serving infrastructure.
arXiv:2609.33536 | part | Mixed-fidelity KV execution.
arXiv:2402.02750 | part | High-precision recent KV.
arXiv:2610.18642 | part | Budgeted KV precision.
arXiv:2605.08317 | part | KV rate-distortion allocation.
arXiv:2609.07966 | different | Admission-time selection.
arXiv:2612.17776 | different | Joint prefix reuse scheduling.
arXiv:2610.14754v2 | different | Recurrent signals select KV eviction.
arXiv:2610.14754 | different | Same eviction method.
arXiv:2611.30720 | part | Historical conversion changes retained values.
rStation:kv_cache_pareto_frontier/9 | part | Recurrent-state cost crossover.

Need and decisive comparison

Hybrid reasoning servers face a real trade-off. Joint Quantization, p. 9, reports Qwen3.5-4B GSM8K accuracy of 60.0% baseline, 59.5% with KV4, and 34.5% with S8 without feedback. These fixed-format results favor protecting state on reasoning but cannot establish the cost of switching late.

Compare against Downshift-style KV demotion with permanently protected slow heads, PM-KVQ, and the best fixed joint configuration including error feedback. Charge residuals, metadata and conversion peaks. Measure paired reasoning accuracy, retrieval, budget hits and latency at identical physical caps. The research contribution must be a predictable advantage from choosing conversion order.
```

# Claude: GO
```
VERDICT: GO. Nobody has measured the decision this method turns on: once a hybrid's KV
outgrows its state mid-generation, should you lower the state precision or demote the older KV
blocks first, with new blocks written at high precision? Size unknown, so a matched-peak
comparison of the two orders on long generation is the first measurement.

Steps: (1) track resident bytes as KV grows; (2) start with a high-precision state that
preserves decay; (3) at a trigger, pick an order (state↓ or old-KV↓, new KV high);
(4) keep going under the cap.

Closest works
- arXiv:2611.38968 (Nov 2026), Joint KV-Cache and Recurrent-State Quantization. §3.3:
  "Below T* the recurrent state is the larger memory; above it the KV cache dominates"
  (T*=768 tokens, Qwen3.5-4B). §6.3: "the state should be the last memory to lose bits at
  long context, and the KV cache the first." Shares steps 1, 2 and the order question.
  Differs at step 3: bit widths are fixed for the whole run, and it never compares the two
  orders at matched memory (Table 1: 512 tokens, NLL and GSM8K).
- arXiv:2505.18610 (May 2025), PM-KVQ, §3.1: "Once the memory budget is fully utilized, we
  apply a bit-width shrinking strategy", 16→8→4→2 on the existing KV. It keeps the first
  and last 128 tokens at INT16. This is the KV-first arm of step 3, on Transformers only,
  with no recurrent state.
- arXiv:2609.38169 (Sep 2026), STEPQuant, HTML read for the first 100k characters (the
  PDF would not open): "The pivot selection and bit allocation are determined during
  offline calibration and fixed across requests." Step 2 only (lifetime-weighted state
  bits), with no KV.
- arXiv:2612.07603 (Dec 2026), StateTier, abstract only: "each request owns a single fp32
  running state, every resting copy is an int8 checkpoint"; "one elastic memory pool is
  shared by running states, checkpoints and the KV cache." The running state is never
  lowered, so it implicitly takes the KV-first side.
- arXiv:2609.30950, abstract only: "quantize decay rates logarithmically", which preserves
  forgetting (step 2). Static.

Ids from the files
2611.38968 part (3) | 2505.18610, 2505.18610v2 part (3: KV only) | 2603.08727 ARKV part (3: BF16→FP8/evict, no state) | 2609.33536 ElasticKV part (3: KV only) | 2608.23599 Geodesia part (3: page demotion, dense) | 2608.27513 DAMP part (2: static) | 2609.02029 HeadWiseKV part (1: eviction, state native) | 2609.07966 MetaKV part (3: chosen at admission only) | 2611.12127 part (2) | 2606.15007, 2604.12374 part (2: static FP16+SR) | 2512.01953, 2026.eacl-industry.9 part (1: static, dense) | NeurIPS2026-LCFM-173810, NeurIPS2026:173810, 2610.15139 different (2: codec) | 2610.15709 different (2) | 2611.07552, 2612.28739, 2609.39185, 2610.36950, b47jrUdTcU, 2610.14754v2, 2610.11245, 2612.04275, 2510.10964, b6qQmQ2F13, ACL:2025.findings-acl.551, doi:10.18653/v1/2025.findings-acl.551, pmlr:v267/chiang25a, PMLR:chiang25a, PMLR:267/chiang25a different (none has step 3)

Is the need real? Yes. vLLM issue #55196 (listing only) says fp8 KV gives hybrids no gain at
short context and the Mamba state stays in bf16. Today, serving keeps the state at FP32/FP16
(StateTier, Nemotron) or a static split (2611.38968), and KV-only engines shrink KV
progressively (PM-KVQ). Nobody switches state precision mid-generation, and the switch costs
something: the state is requantized every step, so errors carry forward.

Strongest baseline to beat: the static KV4 + S6-with-error-feedback split from 2611.38968
(32% of bf16, GSM8K 0.555), plus a PM-KVQ-style KV-first shrink with the state held
(StateTier's policy), all at the same packed peak bytes.

Abstract or listing only: StateTier, 2609.30950, DASC 2608.30386, vLLM #55196.
STEPQuant's PDF did not open.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968v1) · [PM-KVQ](https://arxiv.org/html/2505.18610v1) · [STEPQuant](https://arxiv.org/html/2609.38169v2) · [StateTier](https://arxiv.org/abs/2612.07603) · [2609.30950](https://arxiv.org/abs/2609.30950) · [DASC](https://arxiv.org/abs/2608.30386) · [AVMP](https://arxiv.org/html/2605.22416v1) · [vLLM #55196](https://github.com/vllm-project/vllm/issues/55196)

