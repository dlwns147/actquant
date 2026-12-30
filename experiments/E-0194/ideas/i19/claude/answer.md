The first test should be a fidelity check on Nemotron-3-Nano-4B (a Mamba-2 hybrid). It asks whether the price, the single queue and the state codec carry over from GatedDeltaNet before anything else is ported. If it passes, the accuracy contest on that model comes next.

**1. What the user wants, and what the results show**

- **The goal now:** a score plus a search for lowering KV and state step by step under a fixed memory, a state quantizer for widths that fall, and all of it holding "for hybrid models in general" (12-31).
- **Ruled out:** heuristics, scores built on "the text does not end", added forgetting, grouping units, token positions, fp16 state starts, and mixtures of published parts presented as ours.
- **What the results establish, all on one architecture (Qwen3.5-4B):**
  - Texts that end are 95–100 % right in every arm. All loss is texts still running when memory is full.
  - X's lead over the published methods is reach: it lowers the state at all, which the rivals do not.
  - State and KV damage add within 3 %.
  - The gradient price orders cuts as well as anything else tried.
  - Rounding the state once per 9 writes follows damage ≈ (9/P)^0.5, where P is the number of writes between roundings.
- **Unexplained:** why the price over-forecast every new variant (write queue length, 3-bit dither, write correction).
- **What the facts sheet leaves out:**
  - E-0186 already measured Mamba-2 state rounding at every write. On Nemotron-9B-v2, 8 bit gives 0.130 nats per step against 0.0103 for Qwen, and 6 bit collapses (8.58).
  - In that run the damage sits in fast-decay heads of layers 0–1, not in heads where writes are lost to rounding.
  - The published joint paper 2611.38968 reports the opposite for Falcon-H1: a 4-bit state costs almost nothing, which it ties to the delta rule.
  - Nemotron-3-Nano-4B ended all 24 maths prompts in 137–860 tokens.

**2. What stands in the way: three competing explanations**

- **H1, the method is generic:** the price, the queue and once-per-9 rounding carry over; only the bytes change. It predicts the forecast-to-measured ratio stays near Qwen's 0.77–1.49 and the gain from rounding less often is about 3×.
- **H2, GDN's erase is doing the work:** in GDN the erase is computed from the stored state, so lost content is asked for again. Mamba-2 has no erase, so rounding error piles up and decays only through a_t. It predicts a 4-bit state stays far more costly per freed byte than 2-bit KV even with rounding once per 9 writes, so the queue never lowers the state and X becomes KV-only.
- **H3, the first-order price breaks down:** it does not hold where damage jumps (Nemotron 6→7 bit: 5.6 → 0.22). It predicts forecast and measured damage disagree by more than 2× and that cuts stop adding.

E-0186 supports H2/H3 for rounding at every write. Nothing has been measured with once-per-9 rounding, so the question is open.

**3. The first test, T1: Nemotron-3-Nano-4B, KL on fixed texts, fake quantization**

Run it only after its uncompressed check (step 322a) passes on KOR logic and the counters; maths alone will not, given 137–860 tokens. Use 8 texts the uncompressed model wrote itself. The state starts exact at the cut point; E-0186 r25 showed the matched-prefix protocol is not monotone in bits.

**Arms:**
- **(a) Whole state** at 8, 6, 4, 3 and 2 bit, rounded at every write (P1) and once per 9 writes (P9), compared at equal bytes. A Mamba-2 slot is the write's inputs: x (80) + B (128) + dt, stored in fp8.
- **(b) Single cuts:** 48 state heads, 12 from each quartile of decay, at 4 and 2 bit under P9. Also all 64 KV units (8 heads × K/V) taken to 2 bit. Compare measured damage over 2,048 tokens with the price, computed exactly as on Qwen.
- **(c) The real queue X at a memory cap of .50:** split the damage into the uncut state alone, state cuts, KV cuts and their interaction, as in step 318 b.

**Cost:** about 8 GPU-hours, from E-0186's ~50 s per row per text.

**What kills it, each threshold taken from Qwen:**
- The price fails if whole-state measured/forecast falls outside [0.5, 2] at ≤4 bit, or rank correlation over single cuts is below 0.6.
- Rounding once per 9 writes is not general if P9/P1 at 4 bit is above 0.7. Qwen gave about 1/2.9.
- One queue fails if the interaction exceeds 5 % of the total (Qwen: 0.3 % / −2.3 %).

**Forecast:** interaction near 0 (two separate memories). The once-per-9 gain is about 3×, from the measured law. The magnitude of the Nemotron state's deficit is unknown; E-0186 suggests 1–2 bits more than Qwen for equal damage.

**After each outcome:**
- **All pass:** natural generation at .50: uncompressed, X, and PM-KVQ 4>3>2 on a fixed 8-bit + write-queue state, as settled. Nemotron's state equals the KV of 2,520 tokens against 768 on Qwen, so H1 forecasts a larger lead than on Qwen.
- **Price fails:** the score is the gap; make the price horizon follow decay (a), then test again.
- **Codec fails, or state at 4 bit costs more per byte than all KV at 2 bit:** **the outcome that shows the method is particular to GatedDeltaNet.**

**Model order:**
1. Nemotron-3-Nano-4B: Mamba-2, attention in separate layers, reasoning, on disk, supported by vLLM. ReplaySSM (below) is also published on it.
2. Falcon-H1-Tiny-R-0.6B: Mamba-2 with attention in parallel in every layer. This decides between 2611.38968's "4-bit free" and E-0186.
3. Jamba-Reasoning-3B: Mamba-1, a different family, but slow without a vLLM file.

Skip granite-h-micro (instruct, short outputs), Olmo Hybrid (GatedDeltaNet again) and LFM2.5 (no accumulating state).

**What to change or drop for generality:**
- **Keep:** the price, one queue by damage per freed byte, and the end rule.
- **Change the fixed 8 write slots** into slots priced per head, using the (bits, slots) pricing of steps 317/318. Slot cost depends on the family: for Mamba-1 a slot is about 12 % of an 8-bit layer state, so 8 slots double it.
- **Drop:** the fitted write correction (b, c; its gain was never shown) and the 2-bit dither (the 3-bit dither lost 7 points). Both are GatedDeltaNet-specific.
- **Packed kernels** come only after T1 passes.

**4. What not to do now**

- No packed kernels for Mamba-2.
- No answer runs on three models at once.
- No MATH 16K runs on Nemotron.
- No KV-only work on new models (that is PM-KVQ's ground).

**Decisions that were wrong or have lost their reason:**
- Calling once-per-9 rounding ours. ReplaySSM already folds a 16-write buffer into a checkpoint, on Nemotron-3-Nano-4B and Qwen3.5-4B.
- The fixed 8 slots as part of the method.
- Owed item 19: its trigger was a KV share ≥ .70, and the measured share is .66.

**Owed items:**
- 1, 2, 12 and 13 (physical slot reuse, measured peak memory) come before any equal-memory claim in answers, but not before T1.
- 5, 8 and 16 stay behind on Qwen. For the codec, ReplaySSM is now a nearer rival than PACE.

**5. Nearest published work**

- **ReplaySSM** (NVIDIA): a checkpoint plus a 16-input buffer, with NVFP4 reads and an FP8 + stochastic-rounding recurrence. It does no per-head widths, no joint KV and state, and no memory cap, and it keeps a high-precision checkpoint.
- **2611.38968:** uniform widths, NLL and GSM8K only, Falcon-H1 used as a control.

Neither does per-unit lowering of KV and state together during generation.

**Question for the user:** on a family that needs more than 8 bits even with the write queue, may the 8-bit + queue ceiling rise, and may Mamba-1's unit be the layer, since it has no heads?

Requirements:
- 2026-12-31 "다른 하이브리드 아키텍쳐 작은 모델도 가쟈와서 테스트해…": met by T1 on Nemotron, then Falcon-H1 and Jamba, with a stated outcome that would make the method GatedDeltaNet-only.
- 2026-12-30 "1. kv, state … score 및 탐색 방법 2. … 양자화 방법": T1 tests both the price/queue (1) and the codec (2) on the new family.
- 2026-12-26 "어떤 기존의 방법을 받아들일거면 … 우리의 기여점을 확실하게": once-per-9 rounding is credited to the write-queue paper and ReplaySSM; ours is priced (bits, slots) per head in one queue with KV.
- 2026-12-28 "PW는 모든 state quant 에 넣는게 아니냐고": every arm keeps the write queue, with Mamba-2 slots.
- 2026-12-27 "4에서 하면 되지 않나? … 2 3 4": KV 4>3>2 in every arm.
- 2026-12-27 "8비트 pw를 상한으로": kept; raising it on another family is asked, not assumed.
- 2026-12-27 "계속 뭔가를 묶으려고 하는데": units are single heads; Mamba-1's layer unit goes to the user.
- 2026-12-29 "망각이 일반적으로 효과가 있으면…", 12-28 "휴리스틱은 좀 치우고": no added forgetting and no ending-based score.
- 2026-12-26 "강제로 끊는게 의미가 있나": natural generation only after T1.
- 2026-12-30 "왜 9b로 갑자기 넘어가는 거지": only small models, cause-first test.

Sources:
- [Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs (arXiv 2611.38968)](https://arxiv.org/pdf/2611.38968)
- [Summary of 2611.38968 (OpenTrain)](https://www.opentrain.ai/papers/joint-kv-cache-and-recurrent-state-quantization-in-hybrid-linear-attention-llms--arxiv-2611.38968/)
- [ReplaySSM (NVIDIA)](https://developer.nvidia.com/blog/replayssm-rethinking-state-storage-for-faster-hybrid-model-decoding/)
- [Nemotron-H (arXiv 2504.03624)](https://arxiv.org/pdf/2504.03624v3)
- [Low-Discrepancy Dither for Quantized Recurrent State Caches (arXiv 2609.39185)](https://arxiv.org/pdf/2609.39185)
- [Quantizing Recurrent Language Models Is Easier Than You Think (arXiv 2611.01864)](https://arxiv.org/pdf/2611.01864)
- [Lost in Rounding (arXiv 2611.12127)](https://arxiv.org/pdf/2611.12127)
