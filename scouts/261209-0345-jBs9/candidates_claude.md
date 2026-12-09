# Candidates (anonymous)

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

