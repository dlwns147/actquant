```text
VERDICT: GO — Whether ranking active requests’ recurrent-state and KV precision cuts by remaining prediction damage per reclaimed byte improves correct completions under shared memory pressure remains unmeasured. Size unknown.

Decision sequence
1. Observe a shared-pool shortfall during decoding.
2. Enumerate feasible state and KV demotions across active requests.
3. Estimate each cut’s remaining prediction loss and physically reclaimable bytes.
4. Execute the lowest-loss-per-byte cut and reassess.

Closest full texts

Downshift, 2026-12, §3.4
https://arxiv.org/pdf/2612.18060
“it demotes the requests that free the most blocks until the shortfall is covered.”
Already reclaims live KV across requests. Selection prioritizes capacity, without estimating prediction damage.

COMIXKV, 2026-11, p.7
https://arxiv.org/pdf/2611.10096
“Each quantized block retains its stored width and codes, so later assignments affect only newly quantized blocks.”
Coordinates sensitivity and bytes across resident agents. Cannot reclaim existing blocks this way.

Joint KV-Cache and Recurrent-State Quantization, 2026-11, §4.5
https://arxiv.org/pdf/2611.38968
“measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”
Already solves the joint split for prescribed lengths. No live cross-request choice.

GGA+PW, 2026-10, §4
https://arxiv.org/pdf/2610.39931
“Gradients and candidate costs are used only for offline calibration”
Estimates future prediction damage from state perturbations. Deployment freezes allocations.

Gossamer, 2026-11, §III-D
https://arxiv.org/pdf/2611.29497v1
“the one that minimizes the damage to the model’s future predictive capabilities.”
Compares eviction, merging and quantization after selecting one KV candidate. No global state-versus-KV exchange.

Need and decisive comparison

Serving engines face real pressure. Downshift §4 reports 1% versus 27% agentic SLO misses against FP8 offloading. Joint §6 reports Qwen3.5-4B GSM8K accuracy of 60% baseline, 59.5% KV4, 34.5% state8. Neither measures this proposal’s gain.

Compare against Downshift’s reclamation rule with GGA+PW and progressive KV, plus COMIXKV-style coordinated sensitivity and a calibrated joint frontier. Match measured packed peak, arrivals and codecs. Measure naturally completed correct answers across concurrent mixed-length requests. The described per-item caps alone cannot establish the cross-request contribution.

Settings
Weights — PM-KVQ uses BF16, W4 effect unknown.
Items — Joint uses 200 GSM8K problems without the stated completion filter. Selection effect unknown.
Sampling, inherited — GGA and Joint match 1/.95/20. Engine inheritance unverified.
Cap — GGA Appendix B.5 reports 5.784 actual bits/value at nominal 4+PW.
Exact window — PM-KVQ protects first and recent 128 tokens. Isolated effect unknown.
KV code — PM-KVQ Table 4 equivalent versus direct shift gains 26.25 points.
State codec, inherited — GGA uses eight FP8 writes and 32 FP16 pivots. Clip/lambda unverified.
Forgetting — κ=2 shortens MATH-500 thinking 11.7–18.6% (2611.40077).
PM-KVQ — 16/8/4/2, positional interpolation adds 1.66 points (Table 5, https://arxiv.org/pdf/2505.18610).
GGA — 69.83 versus STEP+PW 63.67, state-only.
S — Joint §6 feedback raises S6 accuracy 10.5→56%, costs 16 extra bits/value.
Metric — Joint reports 48.5% baseline budget exhaustion at 4096 tokens.

IDs screened (listing unless discussed above or marked opened)
arXiv:2612.18060 | part | live KV reclamation by capacity
arXiv:2611.10096 | part | coordinated prospective KV widths
arXiv:2611.38968 | part | static joint precision frontier
arXiv:2610.39931 | part | offline future-loss state allocation
arXiv:2611.29497 | part | single-candidate action utility
arXiv:2505.18610v2 | part | progressive KV demotion
arXiv:2505.18610 | part | same PM-KVQ work
arXiv:2609.33536 | part | pressure-dependent KV fidelity, opened
arXiv:2605.08317 | part | post-prefill distortion allocation, opened
arXiv:2605.06675 | part | rate-distortion KV allocation
arXiv:2610.18642 | part | gradient-weighted KV budget
arXiv:2603.08727 | part | online KV demotion and eviction
arXiv:2609.07966 | part | admission-time quality prediction
arXiv:2612.14202 | part | mixed-precision serving backend
arXiv:2607.16184 | part | runtime expert-versus-KV tradeoff
arXiv:2612.07603 | part | compress resting recurrent slots
arXiv:2612.17776 | different | prefix reuse and recomputation
arXiv:2611.26153 | different | exact migration scheduling
arXiv:2612.16206 | different | reusable prefix residency
arXiv:2610.41508 | different | hybrid prefix management
arXiv:2611.40264 | different | checkpoint compression
arXiv:2607.16892 | part | uncertain request-length reservation
arXiv:2607.05316 | part | remaining-length prediction
arXiv:2603.10335 | part | reasoning-length prediction
arXiv:2609.38169 | part | recurrent error propagation
arXiv:2608.27513 | part | decay-based state precision
arXiv:2609.30950 | part | future state readout distortion
arXiv:2612.12939 | part | horizon-corrected state sensitivity
arXiv:2612.29580 | part | vulnerable recurrent heads
arXiv:2611.07552 | part | state projection allocation
arXiv:2612.28739 | part | recurrent head rank selection
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2609.38166 | different | buffered recurrent writes
arXiv:2608.30386 | different | checkpoint decay compression
arXiv:2611.40077 | different | changes forgetting, opened
arXiv:2610.06479 | part | future-logit eviction loss
arXiv:2610.07643 | part | sampled future KV utility
arXiv:2609.02029 | part | fixed hybrid KV residency
arXiv:2610.25431 | part | layer eviction budget search
arXiv:2509.08315 | part | offline layer allocation
arXiv:2502.04420 | part | calibrated KV mixed precision
arXiv:2506.08018 | part | gradient-based KV allocation
arXiv:2512.19206 | part | query-aware KV precision
arXiv:2612.22714 | part | query-calibrated distortion
arXiv:2606.24033 | part | key distortion allocation
arXiv:2608.28911 | part | semantic KV precision
arXiv:2610.19605 | part | key norm allocation
arXiv:2609.24298 | part | KV bit-rank allocation
arXiv:2609.37988 | part | trained compression selection
arXiv:2610.11245 | different | read precision rather than reclaimed storage
arXiv:2610.14754 | part | recurrent signal for KV selection
arXiv:2610.14754v2 | part | revised recurrent-guided KV selection
arXiv:2609.27470 | part | state-guided KV retrieval
arXiv:2606.08635 | part | KV transfer precision
arXiv:2611.25433 | part | online uncertainty-guided pruning
arXiv:2606.03928 | part | value-aware KV eviction
arXiv:2608.05326 | part | recoverable quantized eviction
arXiv:2610.22130 | part | output perturbation eviction
arXiv:2610.03007 | part | payload-aware eviction
arXiv:2605.23200 | part | attention-based compression budget
arXiv:2510.01290 | part | thought-adaptive KV compression
arXiv:2510.08525 | part | rollout-trained head allocation
2026.findings-acl.201 | part | joint KV eviction and quantization
ACL:2026.findings-acl.201 | part | same HqeKV work
acl:2026.findings-acl.201 | part | same HqeKV work
OpenReview:Ha1JYBbjAn | part | equal-cost KV head sensitivity
arXiv:2605.18475 | part | global model bit allocation
arXiv:2611.35589 | part | Fisher compression-rate allocation
arXiv:2611.07946 | different | indirect rate-distortion coding
arXiv:2612.21564 | different | loop residual precision
arXiv:2512.01953 | part | static model/cache frontier
2026.eacl-industry.9 | part | static model/cache frontier
ACL:2026.eacl-industry.9 | part | same frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | same frontier
rStation:kv_cache_pareto_frontier/1 | part | equal-byte page upgrades
rStation:kv_cache_pareto_frontier/9 | different | decode cost and concurrency

Access — Gossamer’s unversioned PDF failed, its v1 full text opened. No claim of measured cross-request accuracy gain.
```