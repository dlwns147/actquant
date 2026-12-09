# Candidates (anonymous, random order)

## K1
```yaml
- title: Does recurrent-state error grow with tokens or with requantization count, and does that decide whether an allocation
    transfers across lengths?
  root_question: In a hybrid, is attention-KV error driven by the number of distractor keys, and recurrent-state error by
    the number of requantizations (prefill chunk write-backs plus decode steps) rather than by tokens? If so, does a KV/state
    byte split chosen at one length transfer to another exactly when both of these counts are preserved?
  contribution: 'If it wins: ''Length transfer of hybrid cache allocations is predicted by two counts, distractor count for
    KV and requantization count for the state, not by context length.'' This tells practitioners when an allocation calibrated
    at 8K is valid at 128K.'
  source_type: bridge (E-0047 x 2611.38968 / 2610.15139 / 2609.30950)
  source: 'E-0047 (ours): 2-bit KV wrong records 0.050 / 0.085, rising to 0.197 at 16K, against 4-bit state 0.030 / 0.005.
    All errors are whole wrong records. Removing it removes the KV side''s length growth on our units. | arXiv:2611.38968:
    retrieval with 4-bit state is 0.96 / 1.00 at 4K / 16K; the KV penalty is flat in decode length; the state penalty grows
    256 -> 1,024 decode tokens. Removing it removes the task-determined, independent-allocation rival. | arXiv:2610.15139:
    group INT4 equals the zero-state control at 32K exposure (gap 1.23 -> 0.00 nats from 2K to 32K). Removing it removes evidence
    that state error grows with the number of quantized steps. | arXiv:2609.30950: the gain shrinks as write-back interval
    C goes 1 -> 64. Removing it removes evidence that requantization count, not tokens, is the clock.'
  first_pass: Stage-1 entry 3. Stage 2 changed the state clock from decode length to requantization count, because 2610.15139
    shows growth with quantized exposure and 2609.30950 uses chunked prefill write-back.
  thesis: T-3 (length transfer) with T-4
  hypothesis: Holding the requantization count n fixed (e.g. 8K with C = 64 vs 32K with C = 256), state excess NLL is the
    same within 0.01 nats while context length differs 4x. Holding context length fixed, KV wrong-record rate rises with distractor
    count N. Consequently the equal-byte best KV/state split moves with (N, n), and transfers between lengths only when both
    are preserved.
  rival: '2611.38968: the errors are nearly independent and the binding memory is set by task type, so the best split is constant
    per task across lengths. 2609.04098: GDN noise plateaus over 32K, so state error is length-independent whatever n is.'
  estimand: 'The difference in state excess NLL between (8K, C = 64) and (32K, C = 256) at matched n and 4-bit state. Secondary:
    slope of KV wrong-record rate against log N at fixed 16K.'
  poc: Qwen3.5-2B, 200 synthetic lookups with N in {16, 64, 256} records at fixed 16K, plus 100 prose documents at 8K / 32K
    with C in {64, 256}, 4-bit state, KV in {2, 4} bits. About 25 GPU-h.
  win_kill: 'WIN: the matched-n difference has |diff| <= 0.01 nats while the matched-length/different-n difference is >= 0.05,
    and the KV slope is > 0. Allocation length transfer is then keyed to (N, n). KILL: the state difference tracks tokens
    rather than n. The token-clock picture stands, and transfer must be calibrated at the target length.'
```

## K2
```yaml
- title: When should the recurrent state use round-to-nearest, stochastic rounding or error feedback? A model that reconciles
    conflicting papers
  root_question: 'Published fixes for recurrent-state rounding disagree in sign: SR restores accuracy at bf16/FP16/INT8 (2611.12127,
    Nemotron 3 Super, LoReS), but costs about 5x RTN at INT4-6 (2611.38968, 2610.15139). Is there a per-unit ratio, measurable
    before deployment, that predicts which rounding mode wins for each head and bit width?'
  contribution: 'If it wins: ''The best rounding mode for a recurrent state is set per head by the ratio of RTN''s coherent
    lost-update error to SR''s accumulated variance over the head''s retention horizon. Assigning the mode per head beats
    every uniform mode (RTN+EF, SR, golden-ratio dither) at matched stored bytes.'' Serving stacks (vLLM/SGLang state caches)
    and hybrid-quantization papers would stop choosing one global rounding mode.'
  source_type: lit-lit (with a bridge to E-0050)
  source: 'arXiv:2611.12127 Abstract: bf16 RTN state, 6 hybrids, 590 math items. Qwen3.5-9B accuracy 85.6 -> 70.8, cap hits
    118 -> 223. Same-width SR restores 87.6%. In the Nemotron-Nano-v2 lineage, SR on an intermediate-decay band of 25% of
    heads is enough. Removing it leaves no paper in which SR wins in a hybrid, so the question collapses to ''RTN+EF is always
    best'' (2611.38968). | arXiv:2611.38968 §7.3: SR is worst at 4/6 bits (+5.248 / +0.851). RTN is idempotent: the RMS-matched
    Gaussian noise control costs 10.03 vs 1.105 nats. EF fixes freezing but needs a 16|S|-bit buffer. Removing it removes
    the low-bit side of the sign flip and the EF arm. | arXiv:2610.15139 html: SR +6.71 nats on yoked INT4, 0.62 at INT8.
    This is a second, independent low-bit SR failure, and it locates the crossover near INT6-8. Removing it weakens the crossover
    prediction but leaves the question standing. | E-0050 (ours): an allocation by share of lost/reversed updates (DIR) loses
    to GGA (4-bit accuracy .050 vs .190), and removing reversals at fixed error norm does nothing. This constrains the model:
    it must use the magnitude of lost updates, not their count. Removing it changes only the form of the ratio.'
  first_pass: Stage-1 entry 2 (EF at matched bytes). Stage 2 found SR already tested and failing at low bits in 2611.38968
    / 2610.15139, but winning at bf16 in 2611.12127. The question became where the sign flips and why.
  thesis: T-4 (hybrid state quantizer choice; charter §2a survey of per-component quantizers)
  hypothesis: Per head h and bit width b, measure on calibration text the per-step update delta_t and the quantization step
    q, and take H_eff = 1/(1 - mean effective contraction), where the contraction is decay times delta-rule erasure. RTN loses
    the sub-half-step update mass coherently, with error ~ (H_eff * E[|delta| 1{|delta| < q/2}])^2. SR injects variance ~
    H_eff * q * E|delta|. Define kappa_h,b as their ratio. SR beats RTN iff kappa > 1. Most heads cross over between INT6
    and INT8 (so SR wins at bf16 and INT8, as published), but the crossover bit width differs across heads by more than 1
    bit. A per-head mode assignment (SR where kappa > 1, RTN elsewhere, EF only where its residual bytes pay off) therefore
    beats the best uniform mode at matched bytes.
  rival: '(a) 2611.12127 / Nemotron 3 / LoReS: SR is the unbiased fix, so SR <= RTN in every cell. (b) 2611.38968: deterministic
    RTN+EF is ''the right combination'' at every width, so EF dominates. Neither predicts a per-head sign map, and neither
    predicts that a mixed assignment beats the best uniform mode at equal bytes.'
  estimand: 'Excess trace NLL (vs FP32 state) of per-head kappa-assigned rounding minus the best uniform mode (RTN, SR, RTN+EF
    with the residual counted in bytes, golden-ratio dither 2609.39185), at matched total stored state bytes, at 6 bits. Secondary:
    sign agreement between predicted and measured (SR − RTN) per layer x bit cell.'
  poc: 'Qwen3.5-2B. Units: 200 MATH-500 thinking traces, 4K decode, teacher-forced for NLL; 100 greedy runs to a 16K cap for
    accuracy and cap-hit rate (2611.12127''s endpoint). Sign map: about 18 GDN layers x b in {4, 6, 8, bf16} x {RTN, SR},
    single-layer interventions on 64 traces. Arms at matched bytes: RTN, SR, RTN+EF (residual at 4 bits so bytes match), dither,
    kappa-mixed. Paired bootstrap over traces. 6-bit SE about 0.002 nats, based on E-0049''s interval widths at n = 200. About
    30 GPU-h on L40S.'
  win_kill: 'WIN: kappa-mixed beats the best uniform mode by <= −0.01 nats with the 95% upper bound below 0, AND sign agreement
    >= 75% of cells. This changes the hybrid stack''s state quantizer and gives a mechanism for SR''s success at bf16 and
    failure at INT4. KILL: sign agreement <= 60%, or kappa-mixed is not below the best uniform mode. In that case the rounding
    choice is a global bit-width property, and we adopt the winning uniform mode. If uniform RTN+EF with its residual counted
    loses to plain (b+4)-bit RTN, the EF lossless claims of 2611.38968 are a byte-accounting effect.'
```

## K3
```yaml
- title: Why the shortest-half-life GDN layer carries most of the state-quantization damage
  root_question: Two papers find the first GDN layer carries 63–80% of state-quantization damage although it has one of the
    shortest half-lives. Is that because of depth (its error is amplified by every downstream layer), resolution (its state
    has a poor range-to-typical ratio for a group quantizer), or RTN freezing?
  contribution: 'If resolution or freezing wins: ''First-layer dominance is a quantizer artefact. Fixing the layer-0 quantizer
    (per-row scales, rotation, or EF) at the same bits removes it, and spending bits on layer 0 is the wrong method.'' Allocation
    methods (2610.15139''s protect-first-layers rule, the Gramian, GGA, STEPQuant) would change their unit of protection.'
  source_type: lit-lit
  source: 'arXiv:2611.38968 §per-layer: layer 0 is 80% (4B) / 38% (0.8B) of summed single-layer damage. Half-life does not
    predict sensitivity; Prop. 1 fails. Removing it loses the failed decay account, which is what makes this a contradiction
    rather than an observation. | arXiv:2610.15139 html: first layer 63–78% at H = 2048; learned allocation reduces to protecting
    the first 3 layers; reconstruction-MSE protection loses. Removing it leaves one paper, and the ''trivial rule'' rival
    goes away. | arXiv:2609.30950: decay-weighted Gramian allocation gains 3.3–27.9x at C = 1, but only ties at C = 64. Removing
    it loses the evidence that persistence weighting helps only under frequent requantization.'
  first_pass: Rebuilt from stage-1 entry 1. 2610.15139's H = 2048 first-layer result killed the persistence-late prediction.
    What remains is the unexplained cause of first-layer dominance.
  thesis: T-4 (hybrid state allocation)
  hypothesis: 'Resolution/freezing account: layer 0 sees raw embedding-scale inputs with a high max-to-typical ratio per group,
    so q is coarse relative to the typical update and RTN freezes a large share of its updates. Predictions: layer 0''s share
    of damage drops below 30% under per-row scales + Hadamard rotation at the same bits, and under EF. Under RMS-matched Gaussian
    noise injected into each layer, damage follows the output-Jacobian norm, not layer index.'
  rival: 'Depth account (implicit in ''protect the first layers'', 2610.15139; also the basis of gradient-weighted GGA): layer
    0''s error is amplified through all downstream layers. Its share stays >= 60% under every quantizer and under noise-matched
    injection, and bits are the right lever.'
  estimand: Layer-0 share of summed single-layer excess NLL at 4-bit state, under {per-group RTN, rotated per-row RTN, RTN+EF,
    RMS-matched Gaussian noise}.
  poc: Qwen3.5-2B, 128 traces with 2K decode, single-layer state quantization for each GDN layer (about 18) x 4 arms, about
    72 configurations. Bootstrap over traces gives an SE of about 3 pp on the share. About 12 GPU-h.
  win_kill: Resolution/freezing wins if the share drops by >= 30 pp under rotation or EF and the noise-matched share is <=
    40%. Allocation methods then stop protecting layer 0 with bits and fix its quantizer instead. Depth wins if the share
    is >= 60% in all arms. The protect-first-layers rule then stands, and gradient-weighted allocation (GGA) is the principled
    form of it.
```
