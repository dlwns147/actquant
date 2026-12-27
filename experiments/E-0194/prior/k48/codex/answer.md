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