# Literature map: Goal: CHARTER D1 (G-31 b): joint KV + recurrent-state allocation on Qwen3.5-4B (W4 AWQ fixed; 24 Gated-DeltaNet + 8 full-attention layers); beat KIVI g128, GGA+PW, PM-KVQ at equal measured runtime memory on long output (MATH, cap 16K), no loss on long input. User D-104/D-106: ONE multi-objective search (no lambda sweep), D-108: no decode replay for scoring.
Question of this batch: every joint / time-varying KV x state plan tried ties the best static (KV width, state plan) cell at equal memory. Where is real headroom left, how large is it (an upper bound measurable from existing rows or a cheap probe), and which method family could capture >= 3 pt at 96-128 MB — or what shows D1 cannot be won by allocation alone (then: what changes the cell itself: codec, eviction policy, token selection, state compression form).
New fact: E-0132 p3 (fresh 120 items x 2 seeds + dev 120 x 3, pooled 240): late switch K3-LS20 (fp32 state until the cap binds, then S20) vs best static: 96 MB +0.8+-1.6 vs K3-S30, 128 MB +0.2+-1.0 vs K3-fp32; the dev +3 pt lead did not replicate. fp32 state is the worst static cell at 96 MB (+6.2+-2.3 for LS20).
New fact: E-0128 p3h DP one-search pick ties best static (96..192 MB: -2.5..+3.3, none at 2 SE); p4 front length ladder loses to K3-LS20 (-8.9 @96, -3.6 @128) because its stage-0 plan quantizes the state; E-0124 lambda picks lose 2.5-7.5 pt. E-0128 p3g: KV x state interaction ~0; additive unit costs rank plan JSD (rho 0.998).
New fact: E-0132 p2: accuracy loss per 1K evicted tokens c = -2.79+-0.28 pt (-5.5 at 96/128 MB); hit-cap rows 17-21 %.
New fact: E-0130 p1: S20 beats fp32 state at 96 MB only through freed pool bytes; E-0129: KV overtakes fp32 state at 4.9-9.3K tokens; per-position JSD of progressive KV grows x103 from 0-2K to 8-16K.
Bytes: KV bytes/token = 2,048 b + 512 (g128); fp32 GDN state 50.33 MB per request, conv 1.18 MB. Noise: per-item SE ~2.4 pt with 2 seeds; 240 pooled items give ~1.0-1.6 pt SE.
Running already (not to propose again): E-0126 p10 packed engine K3-LS20 + state codec kernel.

18 papers (newest 2026-11); showing 18. Ids listed here need not be searched again.

- rStation:kv_cache_pareto_frontier/1 (2026-11) Question-guided 4-bit pages over a 2-bit KV cache: a pre-registered noninferiority test on a hybrid and a dense model
  - result: On Qwen3.5-4B's eight full-attention layers, upgrading 10% of 16-token pages over a K2V2 base gave −0.1 LongBench points versus K4V4, interval [−1.7, +1.5], at 0.74× resident bytes. On fresh SQuAD retrieval the deficit shrank from 7.8 to 0.8 points, but the uncertainty interval missed the preregistered margin.
  - assumption: The question arrives after the document. Each layer and KV head selects pages once from resident two-bit keys. A four-bit host copy remains available until selection. The noninferiority margin was three points.
  - endpoint: Held-out 10-task LongBench mean, retrieval QA scores, measured GPU allocation, and 16K request admission. Abstract and §§5.2–6, v4.
  - open: Quality used simulated quantization. The page fraction needed calibration per model. Both K4V4 and guided pages lost roughly seven code-completion points against the uncompressed control. The packed-kernel quality evidence comes from later work.
  - contradicts: Guidance beat equal-byte random pages in every tested cell, but beat question-free saliency significantly in only one of four. Cocktail's dense retriever was unavailable, so there is no head-to-head result against the closest published method.
- github:tomalmog/carrykernel (2026-11) CarryKernel
  - result: 공개 저장소의 자체 보고에서 uniform INT8 GSM8K 41%가 error feedback과 per-V scaling을 사용하면 BF16과 같은 81%로 회복됐다. INT8 state와 INT8 residual을 합한 실질 절감은 FP32 대비 약 2배다.
  - assumption: 반복 write-back에서 잔차를 유지하면 작은 갱신의 손실을 줄일 수 있다.
  - endpoint: 저장소의 GSM8K 및 fused kernel 결과. 독립 재현은 미확인.
  - open: W4 하이브리드의 긴 자연 생성과 공동 KV 예산에서 FP8+SR 및 GGA+PW 대비 우위.
  - contradicts: E-0064와 조건부 긴장 관계. 모델, 폭, scale 및 평가 설정이 달라 직접 모순은 확정할 수 없다.
- arXiv:2610.19605 (2026-10) PN-Mix: Pair-Norm Guided Mixed-Precision Key Cache Quantization for Efficient Long-Output LLM Inference
  - result: At 2.26 average key bits, PN-Mix stayed within one point of FP16 on the standard-task average across four models. Uniform two-bit KIVI lost 5.0–9.7 points. PN-Mix achieved the highest non-FP16 mean in five of six AIME model–benchmark settings, with the pattern also observed under two-bit values.
  - assumption: Pair-norm-based channel importance supports mixed key precision without recomputing saliency during decoding.
  - endpoint: GSM8K, MATH-Algebra, HumanEval and GPQA-Diamond with a 4096-token limit on four dense models. AIME 2024/2025 with a 32768-token limit and ten responses per question on three reasoning models.
  - open: Whether key saliency and the resulting precision ordering remain useful when the upstream recurrent state that produces the query is itself quantized. The published comparison matches approximate key-bit budgets and does not establish equal whole-runtime peak.
- arXiv:2610.39931 (2026-10) Low-Bit GDN Recurrent-State Quantization: Global Gradient-aware Allocation and Pure-Write Sliding Windows
  - result: Qwen3.5-4B에서 GGA@4+PW-S8은 상태 5.784 bit/value로 AIME 74.00%, HMMT 57.58%를 기록했다. STEP@4+PW-S8은 5.790 bit/value로 각각 54.67%, 37.58%다. 표 8에서 100K 생성 상한 도달률은 STEP@4 36.66%, GGA@4+PW-S8 4.61%, FP32 4.54%다.
  - assumption: §4는 기준 궤적의 미래 손실 기울기 제곱으로 상태 양자화 잔차의 좌표별 비용을 매긴다. 최근 8개 쓰기는 FP8 벡터 쌍으로 유지하고 오래된 상태는 매 토큰 재양자화한다.
  - endpoint: 과제별 정확도(%), 100K 상한 도달률(%), 큐와 스케일을 포함한 상태 bit/value.
  - open: §6은 반복·상한 도달의 원인 및 창 길이·큐 정밀도별 결과가 일부만 확인됐다고 밝힌다. 비교 비용은 상태 저장량이다.
  - contradicts: arXiv:2609.38169의 배분을 같은 PW 창과 거의 같은 상태 저장량에서 직접 비교해 두 수학 과제에서 앞선다. 표의 다른 과제에서는 우위가 일률적이지 않다.
- arXiv:2610.14754 (2026-10) GateSight
  - result: Hybrid eviction from GDN beta/g/||v|| signals: 96.1-98.8% of FullKV on SCBench at p=0.1; decode-time AIME 32K: 93.3/91.7/86.7 at 4096/3072/2048 per-head caps vs FullKV 95.0, KVzap 86.1
  - assumption: GDN state kept exact; utility learned on 1K-token text
  - endpoint: SCBench, SQuAD, GSM8K, RULER, AIME on Qwen3.8-27B and Flash-Next
  - open: Quantized state; byte budgets mixing precision and count; small hybrids such as 4B
  - contradicts: arXiv:2612.00550 (hybrids fragile to KV compression)
- OpenReview:ZVWlmI6jIq (2026-10) Retention Geometry: Where the Evidence Sits Decides How KV-Cache Compressors Rank
  - result: Across 692,960 scored answers, 1–8 of 15 published-method pairs per harder query-aware cell reversed order with evidence depth. A one-prefill retention probe predicted held-out methods’ depth-resolved accuracy at R² 0.47–0.77, versus 0.41–0.58 for depth-averaged retention.
  - assumption: Known evidence is moved within the same item. The grid spans three models, 8K–32K contexts, six matched cache budgets and up to 21 depths.
  - endpoint: Pairwise accuracy reversals and explained variance in accuracy by depth. R² is a regression statistic. The probe costs one prefill per probed input.
  - open: Most reversals involved an endpoint depth. None was certified on the 996 original RULER QA rows with observational depths. Weighting the controlled grid by a real task’s depth distribution failed to predict that task’s ranking.
  - contradicts: Depth-averaged retention loses predictive information on the controlled grid. The query-visibility audit identifies a further source of rank reversals that fixing depth alone cannot resolve.
- arXiv:2608.30310 (2026-10) Tail-Replay: Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs
  - result: On Qwen3.5-4B, 5% prefix replay retained 98.9% of full-prefill LongBench and 99.9% of RULER scores.
  - assumption: Reuse exact attention KV for a matched prefix and rebuild GDN state from the suffix.
  - endpoint: Long-input benchmark scores and time to first token.
  - open: Live-state refresh with compressed KV, equal packed peak memory and 16K sampled output.
- arXiv:2609.30950 (2026-09) Low-Bit Recurrent States in Hybrid Language Models
  - result: at 4-bit mean payload, excess NLL cut 3.3-27.9x vs the best of seven baselines on three hybrids; at 6 bits within 0.005 nats of FP32 state
  - assumption: errors persist by channel decay; distortion weights from the observability Gramian; per-channel steady-state approximation (not a bound: errors orthogonal to repeated keys are never erased)
  - endpoint: NLL on three hybrid models
  - open: no attention-KV term or joint cap; no long-generation accuracy; gains shrink with less frequent write-back
  - contradicts: 동일 논문의 범위·균일 배분보다 Kimi 일부 조건에서 우세하다. 단순 쓰기 계수 기준선이 더 낮은 NLL을 보이는 표 1의 조건도 있다.
- arXiv:2609.39185 (2026-09) Low-Discrepancy Dither for Quantized Recurrent State Caches
  - result: Weyl dither beats SR in 15/15 cells on KL (11-49%); on hybrids RTN falls up to ~400x behind Weyl by 4096 steps; Weyl at INTk ≈ SR at INT(k+0.25)
  - assumption: the rounding rule matters more than width at fixed bytes
  - endpoint: KL to FP32, Mamba/Granite/Falcon-H1 ≤1.4B
  - open: no task accuracy or long reasoning; no GDN
  - contradicts: arXiv:2611.38968 (SR/RTN 순위)
- arXiv:2609.04748 (2026-09) Same Request, Different Answer: Quantization Amplifies Cache-Induced Divergence in LLM Serving
  - result: Cache-enabled versus recomputed execution changed 36.2% of trajectories at 16-bit weights and 75.0% at four-bit weights. Restoring cache state made each path repeatable on 40/40 items, although paths differed on 14.
  - assumption: Serial requests, fixed request order and explicit cache-state restoration isolate execution-path effects.
  - endpoint: Trajectory disagreement per episode and single-turn graded outcomes.
  - open: Trajectory disagreement alone gives no prediction for a vote over sampled final answers.
- arXiv:2609.33477 (2026-09) Just Let Linear States Forget the Distant Past: Prefix Caching via SuffixReplay for Hybrid LLMs
  - result: replaying k=128 anchors keeps 100 / 99.7% (Qwen3.5-4B) and 99.1 / 100% (Qwen3.6-27B-FP8) of full-prefill LongBench QA / RULER score; OLMo-Hybrid-7B at k=512 95.9 / 91.4%
  - assumption: linear-attention states forget distant input
  - endpoint: percent of full-prefill score, one emulated hit per sample
  - open: KV rows written after an approximate hit; repeated hits
- arXiv:2608.27513 (2026-08) DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization
  - result: Near-FP32 average accuracy at 9.9 bits/state value and 69.1% lower recurrent-state storage
  - assumption: Relative decay sensitivity is sufficiently stable across prompts and tasks to profile offline
  - endpoint: Six reasoning, general and code benchmarks on Qwen3.6-35B and Kimi-Linear-48B
  - open: Whether time-local or request-specific risk changes which live memory deserves bytes
  - contradicts: arXiv:2609.38169 표 1에서 DAMP의 저비트 변형이 STEPQuant에 뒤진다. DAMP INT8의 원래 결과와는 모델·비트가 다르다.
- arXiv:2607.05399 (2026-05) Benchmarking KV-Cache Optimizations across Task Quality and System Performance for Long-Context Serving
  - result: On Llama-3.1-8B-Instruct, CaM led KIVI4 on HotpotQA, 59.80 to 55.99, and on Qasper, 47.32 to 45.42. Their order reversed on MultiNews, 17.56 to 26.95. Full-cache MultiNews scored 27.15 and SnapKV scored 23.04.
  - assumption: LongBench-style evaluation on Llama and Mistral. Methods were run at their specified settings and realized compression varied by workload. The arXiv submission page dates v1 to May 3 despite the July identifier.
  - endpoint: QA benchmark points and MultiNews ROUGE points. GovReport was used for system measurements. See Tables 1–2 and 4.
  - open: Table 2 does not decompose Qasper by answerability or MultiNews by source-fact coverage. TurboQuant summarization was run only once, using a third-party compatible implementation.
  - contradicts: CaM and KIVI4 reverse order across QA and summarization in the same evaluation. Different realized memory costs prevent an equal-byte interpretation.
- arXiv:2605.08317 (2026-05) RDKV: Rate-Distortion Bit Allocation for Joint Eviction and Quantization of the KV Cache
  - result: On 16 LongBench tasks with Llama-3.1-8B-Instruct, RDKV scored 49.47 at 1,024L, 0.35 points below FullKV. At 64L it led the strongest evaluated baseline by 2.7 points.
  - assumption: Use prefill observation-window importance and calibrated distortion tables to assign token or channel widths, including zero-bit eviction, under one KV cap.
  - endpoint: LongBench macro score in points across the paper's normalized cache budgets from 64L to 1,024L, §4 and Table 1. Comparators include eviction, channel pruning and SnapKV plus ZipCache.
  - open: Appendix K explicitly freezes allocation after prefill. It leaves changes in attention during generation and matched-runtime-memory long-output performance open.
  - contradicts: No direct contradiction. The tight-budget result favors integrated width selection over the evaluated composition of SnapKV and ZipCache in this prefill-dominated setup.
- arXiv:2604.12374 (2026-04) Nemotron 3 Super
  - result: Casting the SSM cache from FP32 to FP16 with RTN raises verbosity by up to 37%; SR before the cast fixes it (search snippet).
  - assumption: The failure is RTN bias accumulating over recurrent steps.
  - endpoint: Output length / verbosity.
  - open: Accuracy at matched memory; trading the freed bytes for KV.
  - contradicts: arXiv:2609.04098 (state error plateaus under overwrite) for Mamba-2 at 16 bits; agrees with arXiv:2611.12127
- arXiv:2603.08727 (2026-03) ARKV: Adaptive and Resource-Efficient KV Cache Management under Limited Memory Budget for Long-Context Inference in LLMs
  - result: The paper reports roughly 97% of full-cache LongBench score with a 4× reduction in KV footprint and up to 86% of baseline throughput on the evaluated Llama3/Qwen3 models.
  - assumption: Online token importance and layer sensitivity govern three actions under a cap: preserve BF16, demote to FP8 or evict. The recent window is protected.
  - endpoint: Relative LongBench quality, KV footprint ratio and generated tokens/s, §§IV–V. The compressed controls use BF16-only or FP8-only heavy hitters under a cap.
  - open: The setup leaves matched measured device memory against modern low-bit codecs and 8–16K natural-output reasoning unverified. Public implementation located at https://github.com/Large-scale-Sustainable-Computing-LSC/ARKV.
  - contradicts: No direct contradiction. The comparison supports mixing precisions against its restricted single-precision controls.
- arXiv:2510.26692 (2025-10) Kimi Linear: An Expressive, Efficient Attention Architecture
  - result: In the matched 1.4T-training-token comparison at 128K context, Kimi Linear scored 84.3 on RULER versus 81.3 for full MLA and 80.5 for GDN-H. On MRCR the scores were 29.6, 22.6 and 23.9. Kimi Linear trailed MLA on LongBench v2, 35.0 versus 36.1, and FRAMES, 58.8 versus 60.5.
  - assumption: The models share the controlled training-token budget. Kimi Linear combines Kimi Delta Attention with occasional full-attention layers. The RoPE variant is a separate architectural control.
  - endpoint: 128K benchmark scores by task. Figure 1 and Table 5. These numbers belong to the controlled comparison, separate from the later 5.7T-token checkpoint.
  - open: Whole-model rankings vary across tasks. Neither recurrent-state bit width nor an individual full-attention reader is manipulated in Table 5.
  - contradicts: The matched MLA rival loses on RULER and MRCR but wins on two other tasks. A general full-attention advantage, or a general hybrid advantage, would each misstate these results.
- ACL:2025.findings-acl.551 (2025-07) Q-Mamba: Towards more efficient Mamba models via post-training quantization
  - result: On Mamba2-2.7B with eight-bit weights and activations and four-bit state, Table 2 gives 56.52% mean accuracy versus 55.30% for the quantized baseline and 58.63% for full precision. The abstract reports a 50% reduction in memory consumption.
  - assumption: Separate state- and channel-dimension scales handle outliers. Block-wise reconstruction preserves selective behavior. This is a pure Mamba-2 model.
  - endpoint: Six-task zero-shot mean accuracy in Table 2. The printed cells imply a 2.11-point loss at 2.7B. The abstract says 2.13%, which instead matches the 1.3B table-row difference.
  - open: The six-task average includes no long-context retrieval or long reasoning decode. The paper cannot establish a full-attention KV allocation because this model has no such layers.
  - contradicts: Later STEPQuant and PACE controls expose weaknesses when DSQ is transferred to GDN. PACE explicitly omits reconstruction training. Those controls do not overturn the original Mamba-2 table.

## Searches already made

- hybrid model full-attention layers KV cache quantization long context Qwen3-Next Nemotron-H 128K bit allocation 2026 -> No 128K KV bit allocation for Qwen3-Next or Nemotron-H attention layers
- linear attention hybrid LLM recurrent state forgetting horizon periodic rebuild state from recent tokens quantization drift GDN decode 2026 -> state horizon not used to set precision
- hybrid Qwen3.5 KV quantization corrupted attention reads persistent recurrent state transplant cache replay reasoning GDN quantization GGA 4B after:2026-11-01 -> The December intervention separates KV, recurrent state and convolution cache after image ingestion. It supplies the convolution-cache control for the proposed test. Its endpoint is visual question answering.
- progressive KV cache quantization PM-KVQ follow-up 2026 long reasoning re-quantization schedule equal memory -> no PM-KVQ follow-up on hybrids
- Gated DeltaNet state quantization per-head mixed precision decay heads fp32 2026 -> no per-head fp32 escape combined with a rounding rule; no cap-dependent exchange with KV
- hybrid linear attention model quantization error propagation between full-attention and Gated DeltaNet layers interaction KV cache recurrent state -> 상태 오차가 평탄한지(2609.04098) √n으로 자라는지(2611.38968 §4.2)에 대해 두 논문이 충돌한다. 둘 다 반복 재양자화와 충격 반감기를 같은 모델에서 비교하지 않았다.
- Gated DeltaNet hybrid KV compression recurrent state per-request adaptive budget serving 2026 -> per-request adaptivity on state rank only (Plane) or KV only (MetaKV); none joint
