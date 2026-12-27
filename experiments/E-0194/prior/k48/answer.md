# Codex: GO
```text
VERDICT: GO — Whether length-dependent damage estimates improve the next state-versus-KV precision cut over independently calibrated policies at equal peak bytes remains unmeasured; size unknown.

Steps
1. Estimate future prediction damage from actual candidate rounding errors in each recurrent head.
2. Do likewise separately for each attention head’s K and V.
3. Fix within-memory precision rankings offline.
4. During decoding, compare marginal damage per byte released at the current length and choose the next cut across memories.

Closest works

Joint KV-Cache and Recurrent-State Quantization (2026-11)
https://arxiv.org/html/2611.38968v1
§4.4: “The frontier at long context therefore shows how the memory axis moves, not how the loss changes with T.”
Eq.14 already formulates the shared budget. §6.7 measures longer decoding separately. Uniform widths and static frontiers leave step 4 open.

GGA+PW (2026-10)
https://arxiv.org/html/2610.39931v1
§4: “GGA determines head bit widths and FP16 pivots offline”
§3.1 measures subsequent prediction KL after individual state perturbations. Eq.8 weights actual candidate residuals by future-loss gradients. Covers step 1 directly.

RateQuant (2026-05)
https://arxiv.org/html/2605.06675v1
§3.4: “Algorithm 1 applies directly with 2N components, each with its own sensitivity and distortion model.”
Covers separate K/V head allocation using calibrated distortion and gradient sensitivity. Static KV budget.

Downshift (2026-12)
https://arxiv.org/html/2612.18060v1
Fig.11 discussion: “Downshift demotes layers in the order of an offline damage profile”
Under pressure it releases packed KV bits during decoding. Profiled ordering adds 37–79% less KL than random ordering. No recurrent alternative.

Geodesia-KV (2026-08)
https://arxiv.org/html/2608.23599v1
§3.2: “Once a block exits the recent window (regulated via a retire_after parameter), its assigned precision becomes immutable.”
Causal rate-distortion allocation and irreversible demotion, using KV blocks and attention-based proxies.

File IDs — full text inspected
2611.38968 | part | shared budget, static widths
2610.39931 | part | recurrent future-loss allocation
2605.06675 | part | independent K/V head allocation
2612.18060 | part | online profiled KV demotion
2608.23599 | part | monotone KV allocation

File IDs — supplied listings only
2611.07552 | part | recurrent head projection
2611.01864 | part | temporal rounding interactions
2610.15709 | part | recurrent write preservation
2610.15139 | part | recurrent scale feedback
NeurIPS2026-LCFM-173810 | part | same scale-feedback study
NeurIPS2026:173810 | part | same scale-feedback study
2609.38169 | part | recurrent error propagation and allocation
2609.30950 | part | Gramian-weighted recurrent allocation
2608.27513 | part | decay-based recurrent precision
2610.36617 | part | recurrent spectral rank allocation
2610.29545 | different | periodic state encoding
2609.38166 | different | buffered recurrent writes
2612.07603 | part | active versus resting state precision
2603.08727 | part | online KV actions under cap
2609.07966 | part | prompt-level configuration selection
2609.02029 | part | hybrid KV head residency
OpenReview:b47jrUdTcU | part | hybrid KV retention
2610.14754 | part | head-specific KV caps
2610.19605 | part | key-only mixed precision
2612.21564 | part | coupled residual codec allocation
ACL:2026.findings-acl.1314 | part | asymmetric K/V precision
2505.18610 | part | progressive KV quantization
2505.18610v2 | part | progressive block allocation
2502.04420 | part | layerwise K/V sensitivity search
2506.08018 | part | gradient-ranked KV layers
2610.18642 | part | offline layer/token budget split
2605.08317 | part | eviction and quantization allocation
2610.06479 | part | future-logit KL for eviction
2610.25431 | different | adaptive KV dictionary
2610.25431 | different | dictionary reconstruction rather than bit cuts
2610.37921 | part | decoder-layer cache allocation
2611.29497 | part | constant-budget KV utility
2611.10096 | part | multi-agent KV precision allocation
2606.08635 | part | token precision for KV transfer
2608.28911 | part | semantic KV precision
2612.22714 | part | query-calibrated key distortion
2605.03562 | part | model-visible key distortion
2606.24033 | part | RoPE-aware key allocation
2512.19206 | part | query-aware KV precision
2609.24298 | part | KV bit/rank optimization
2605.20868 | part | online head error fallback
2612.14202 | part | runtime mixed-precision KV policies
2612.17776 | different | joint prefix reuse and recomputation
2607.23047 | part | weight-conditioned KV allocation
2607.16184 | part | runtime weight precision under pressure
2611.35589 | part | Fisher-based weight budget allocation
2609.25916 | part | candidate distortion and interaction-aware allocation
2605.18475 | part | global weight bit allocation
OpenReview:yjr2jX41qO | part | channel-level KV precision
OpenReview:Ha1JYBbjAn | part | per-head K/V sensitivity and scale timing; PDF blocked by browser verification

Need and decisive comparison

Hybrid inference operators face a real tradeoff. Joint Quantization §6.7 reports Qwen3.5-4B six-bit state excess NLL rising from 0.088 to 0.116 nats with longer decoding, while four-bit KV remains at 0.001. Error feedback nearly eliminates that growth (0.037 to 0.038). Thus dynamic damage estimation may buy little with better codecs.

Compare against GGA+PW plus RateQuant, using the joint paper’s length-dependent byte constraint and Downshift-style demotion. Charge scales, queues, residuals and conversion peaks. First measure how often the preferred cut reverses with length, then free-running accuracy gained over the best static-damage schedule at identical measured peak memory.
```

# Claude: GO
```
VERDICT: GO
Remaining open decision: does a cut schedule that depends on token count and is set per head across
recurrent state and attention K/V beat the best static joint allocation at equal peak memory?
Size unknown: nobody has measured it, so this comparison is the first measurement.

Closest works (full text opened unless marked)
- arXiv:2610.39931 GGA+PW (2026-10, HTML). §4.2.2 Eq.8 builds a per-head cost from a squared
  writeback adjoint times the codec's own rounding residual. Shares the step "estimate damage per head from the deployed codec".
  Differs: GDN state heads only ("full-attention KV caches" excluded, App. B.5). Allocation is
  static: "frozen table" (§4.2.3, B.3). Budget is a mean bit width, not a memory cap. 4B Table 1:
  GGA@44+PW 69.83 vs FP32 75.54. §6 says joint optimisation is future work.
- arXiv:2611.38968 Joint KV/state quant (2026-11, HTML). Eq.14: "b_kv|KV|(T) + b_s|S| ≤ B" is a
  shared cap that depends on T. Differs: two global widths, "uniform group quantization within
  each memory" (§2), set by grid search. The loss is "held at its 512-token value" (§4.4).
  §3.3 says no single policy is optimal across lengths, but no adaptive scheme is built.
  KV4+S8: ΔNLL +0.003. The 4B crossover is about 768 tokens.
- arXiv:2505.18610v2 PM-KVQ (ICLR 2026, HTML). §3.1: "Once the memory budget is fully utilized,
  we apply a bit-width shrinking strategy" (16→8→4→2). Eq.5 is a gradient-weighted sensitivity per
  block. Shares: cuts during decoding under a cap, ranked by estimated damage. Differs: dense
  transformers, one bit choice for each block's K and V together, no recurrent memory, ranking is static.
- arXiv:2609.30950 Low-Bit Recurrent States (HTML). Per-head GDN widths from an observability Gramian,
  recomputed online with an EMA (§3). Layer-mean budget. No KV. Not on file.

Ids from the files
2610.39931 part (static; state only) | 2611.38968 part (per memory, not per head; static) |
2505.18610v2 part (online cuts; dense; per block) | 2608.27513 DAMP part (state only; listing only) |
2609.02029 HeadWiseKV part (per-head windows, static, native state) | 2605.08317 RDKV part (KV only; "streaming re-budgeting" open) |
2608.23599 Geodesia-KV part (one-way page demotion; KV only) | 2603.08727 ARKV part (online BF16/FP8/evict; no state) |
2609.07966 MetaKV part (chosen once at admission) | findings-acl.201 HqeKV part (offline KV search) |
2610.19605 PN-Mix part (keys only) | 2611.07552 SPARE part (static ranks; state) | 2612.28739 FastRebase part (static ranks) |
2612.21564 LoopDelta part (KV codec bits; no state) | 2612.07603 different (active state stays FP32) |
2510.10964 different (dense; strategy level) | 2610.15139, 2611.12127, 2612.29580 different (diagnose damage; no allocation).
None of these is the same: none ranks state heads and K/V heads separately under one cap with cuts
that depend on token count.

Is the need real?
Yes. In 2611.38968 the dominant memory switches at about 768 tokens on 4B, and §3.3 states that a static
policy is suboptimal. Today people fix the widths offline: GGA (+PW) for state, uniform K4 for KV,
or a 2-width grid. Serving engines keep state in BF16. The loss from staying static at 8–16K generated
tokens has not been measured anywhere.

Baseline a plan must beat
GGA+PW per-head state allocation combined with the best static K/V widths from a (b_kv, b_s) grid
(2611.38968). Both are matched at equal packed peak memory over the full generation. PM-KVQ-style
shrink-on-full is the online control.

Not seen in full: DAMP, STEPQuant 2609.38169 (search listing only). The PDF links would not
open; the HTML versions did.
```

