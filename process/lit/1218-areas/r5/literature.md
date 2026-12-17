# Literature map: theory of linear-attention memory: associative memory capacity and interference of delta-rule / gated recurrences; error propagation and stability in recurrences (control / numerical analysis: rounding in dynamical systems, stochastic rounding, Lyapunov / contraction)

1 papers (newest 2026-06); showing 1. Ids listed here need not be searched again.

- arXiv:2606.15007 (2026-06) Nemotron 3 Ultra
  - result: Release stores the SSM cache in FP16 with stochastic rounding to avoid the recurrent RTN bias seen with naive FP16 (search snippet).
  - assumption: SR turns systematic drift into zero-mean noise at 16 bits.
  - endpoint: Model release / verbosity (not verified).
  - open: No KV compression, no per-sequence memory cap, no 4B-scale GDN hybrid.
  - contradicts: arXiv:2611.38968 (SR worst at 4-bit; different width)

## Searches already made

- recurrent state requantization stochastic rounding update below quantization step swamping linear attention decode -> whether rounding bias, rather than decay, sets per-layer sensitivity; allocation under unbiased rounding
- Gated DeltaNet state quantization temporal correlation rounding errors cancellation systematic bias stochastic rounding sign across writebacks LoReS STEPQuant grid locking -> The papers establish coherent rounding error, endogenous scale feedback, and horizon dependence. I could not verify a published explanation of the sign of E-0047's GGA-minus-uniform answer-NLL gap.
- recurrent state quantization error accumulation decode horizon stochastic rounding linear attention 2026 arXiv -> Disagreement on SR (helps: 2611.01864, 2611.12127; does not: 2609.38166, 2610.15139); no equal-MSE bias-vs-noise test
- deterministic rounding bias quantization increases generation length EOS termination stochastic rounding LLM -> rounding-bias-to-length shown only for recurrent state; untested for Transformer weight/KV RTN and for abstention
- error feedback vs stochastic rounding recurrent state quantization equal memory -> No comparison of EF and SR at equal bytes. No model of where SR beats RTN.
- "Lost in Rounding" bf16 recurrent state hybrid reasoning stochastic rounding think longer -> bias inferred from SR contrast; no integer-width GDN test; EF not compared
- recurrent state quantization rounding bias versus noise swamping small updates error feedback stochastic rounding crossover linear attention -> no width/horizon crossover model tested on GDN; no EF vs unbiased rounding at equal bytes
- KV cache quantization zero rounding small values deletes signal versus noise retrieval dithering stochastic rounding 2026 -> no test of dither / energy-matched noise vs deletion on attention-KV retrieval
- Mamba quantization long context state feedback Weyl stochastic rounding PACE Qwen3.5 rotation weight outliers retrieval Fisher state precision -> Deterministic dither already has a published discrepancy account. E-0063's small Weyl-versus-feedback development comparison does not establish a new mechanism.
- stochastic rounding vs error feedback recurrent state quantization SSM low bits variance accumulation -> No matched-byte comparison of stochastic rounding vs error feedback with the residual counted
- Mamba SSM state quantization stochastic rounding error feedback hidden state -> sigma-delta / error feedback is not benchmarked against dither at equal bytes; no task-accuracy test of dither on GDN hybrids
- stochastic rounding error feedback quantized recurrent state Mamba SSM state stagnation rounding bias -> No paper compares EF, SR, dither and direction-preserving rounding under one model, or across bit widths.
- noise shaping sigma-delta error feedback recurrent state quantization decay transfer function stochastic rounding variance linear attention SSM cache 2026 -> No paper combines a zero-byte debiasing dither with persistent scaling, or tests whether bias and scale feedback are separable causes in GDN states
- KV cache quantization stochastic rounding dither near-duplicate keys distinct tokens same code retrieval failure -> no study of key collisions or erasure of target-competitor differences by KV rounding; dither is used for isotropy, not tested on retrieval identity
- arXiv 2611.12127 stochastic rounding recurrent state bf16 -> bias account shown at bf16 width only; no model of when bias dominates variance at int4/int8
- stochastic rounding vs round-to-nearest recurrent state low bit variance accumulation contraction time constant crossover dither hurts 4-bit -> no bit-width or time-constant crossover model; ReplaySSM appendix: RTN drives FP8/NVFP4 GDN state non-finite by 128K/64K, SR stays finite
- recurrent state quantization int4 int8 write erasure stochastic rounding Gated DeltaNet reasoning length loops -> Every method protects heads by decay rate or gradient; none tests write erasure under integer steps on delta-rule state
- LLM inference self consistency shared prefix KV quantization independent cache realizations correlated majority vote conditional on problem difficulty quantized ensembles stochastic rounding output answer voting same model -> The first study measures vote accuracy under memory constraints. The second measures which changed responses become wrong after a shared-block perturbation. Neither retrieved passage links independently re-encoded prefixes to an allocation reversal with a single deployed encoding.
- leak decay recurrent state quantization error accumulation bounded linear attention Qwen3.5 forced forgetting stochastic rounding INT4 state -> decay is read to allocate precision, not imposed to bound error
- December 2026 hybrid recurrent state quantization stochastic rounding decay write erase Gated DeltaNet long reasoning error feedback -> No 2612 paper found that supersedes the frontier on this gap; stochastic rounding conflict stands. 2609.30950 was not opened and should be checked for the decay account
- stochastic rounding replicates; systematic vs random item flips in post-training quantization -> no per-item flip persistence across rounding draws on LLM benchmarks
- dithering / stochastic rounding of KV keys, reasoning accuracy -> No unbiased-key test on LLM reasoning found.
- KV cache quantization dithering OR stochastic rounding keys values bias correlated error long generation -> dither tested only on recurrent state, not on attention KV
- KV cache quantization rounding bias correlated error softmax long context length scaling dither stochastic rounding keys 2026 -> Jensen bias of key noise shown only for video diffusion; no length dependence measured; no dither for attention KV
- recurrent state quantization hybrid reasoning output length stochastic rounding Qwen3.5 long generation rounding AIME; ReplaySSM reasoning length capped hybrid replay state -> The papers measure different endpoints: free-running completion, checkpoint feedback, and divergence on matched prefixes.
- Lost in Rounding stochastic rounding long generation recurrent state arXiv 2611.12127 -> whether SR's bias repair holds below 8 bits; whether timing of rounding errors matters
- 2611.01909 2611.40077 2611.12127 recurrent query construction memory decay stochastic rounding -> 질의 구성, 기억 감쇠, 반올림 편향은 각각 선행 근거가 있다. 이들 설명과 과거 KV의 독립적인 기여를 같은 생성 이력에서 구별할 필요가 있다.
- "Qwen3.5" GDN "FP8" stochastic rounding state long reasoning LeapQuant 4B checkpoint quantization Qwen3.5-4B 2026 arxiv -> 공용 FP8+SR이 가장 저렴한 유력 대조군이다. W4·KIVI g128·16K cap에서 동일 피크의 결과가 필요하다.
- site:arxiv.org Gated DeltaNet running state FP8 stochastic rounding 4B long generation limits scaling after:2026-12-09 -> frontier 갱신일 이후 이 정책 비교를 직접 해결한 추가 논문을 찾지 못했다.
- stochastic rounding recurrent state quantization long generation Gated DeltaNet 4-bit vs deterministic arxiv 2026 -> SR의 효과를 놓고 논문 간 결론이 갈린다. 4-6비트 상태에서 생성 정답률과 cap hit로 판정한 연구는 없다.
- low-bit recurrent state rounding bias repetition loops long reasoning hybrid model INT8 INT4 stochastic rounding generation accuracy December 2026 -> dither/SR과 RTN의 순위는 NLL이나 근접도로만 비교됐다. 저비트에서 생성 정답률, cap hit, KV와의 공동 상한 비교는 없다.
- vLLM mamba_ssm_cache_dtype stochastic rounding bf16 SSM state Nemotron 3 verbosity -> Production SR for fp16 SSM cache was validated without KV compression or per-sequence caps. Its hardware path needs CC 10.0.
- bf16 recurrent state stochastic rounding Qwen3.5 KV cache quantization memory budget long reasoning after:2026-11-15 -> No source tests 16-bit SR state together with KV quantization under one memory budget on long reasoning.
- Lost in Rounding stochastic rounding recurrent state linear attention long generation -> fp16 SR and sub-16-bit SR untested; Qwen3.5 head localization not established; no memory-cap allocation
- LoReS recurrent state quantization github code Nazari Rusch stochastic rounding vLLM -> no LoReS repository; no vLLM SR implementation for the GDN state located
- arXiv 2610.15139 stochastic rounding recurrent state INT4 -> SR measured by NLL across scaling policies; no generation accuracy, no 16-bit protected heads under a joint KV cap
