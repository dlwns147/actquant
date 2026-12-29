```text
VERDICT: GO
Whether duration-weighted fixed-plan damage selects a better joint state/KV schedule than directly searching feasible allocations remains unresolved — size unknown.

STEPS
1. Measure next-token distribution shifts under fixed joint precision plans.
2. Estimate schedule damage by weighting those shifts by residence time.
3. Fit a gradient-informed Bayesian model of width costs.
4. Draw posterior samples, greedily cut precision under the evolving cap, measure candidates, refit and select among tested schedules.

CLOSEST WORKS

Joint KV-Cache and Recurrent-State Quantization, Nov 2026
https://arxiv.org/html/2611.38968v1
§4.5: “We answer it by measuring ℒ on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier of memory against loss”
Already poses the joint optimization. §4.4 measures loss at 512 tokens and extrapolates storage. Fixed pairs throughout.

PM-KVQ, Jul 2026 revision
https://arxiv.org/html/2505.18610v2
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
§3.2 optimizes gradient-based block costs. Appendix C.8 explains the early-precision benefit qualitatively. No duration-weighted schedule estimator or state allocation.

GGA+PW, Oct 2026
https://arxiv.org/html/2610.39931v1
§4.2.3: “Both stages are solved by global dynamic programming”
Squared writeback gradients price head widths. Appendix B.1 freezes plans. Table 1 gives 69.83 versus STEP+PW 63.67 on 4B at nominal four bits.

MultiAlloc, Oct 2026
https://arxiv.org/html/2610.18642v1
§4.5: “During inference, the policy is directly applied to incoming KV caches without additional allocation search.”
Combines additive layer and token costs. Table 1 beats PM-KVQ 46.35 versus 44.95 at 423 MB on Llama-3-8B.

KVSteer, Dec 2026
https://arxiv.org/html/2612.40477v1
§4.4: “Each measured loss updates the predicted score and lower bound.”
Searches whole configurations using output KL and budget-preserving swaps. Appendix C.2 finds sign reversals across backgrounds. Its scheduling concerns evaluation inputs.

NEED AND DECISIVE TEST
Hybrid reasoning operators genuinely face this choice. Joint §6.6 reports 4B GSM8K accuracy falling from 60.0% to 34.5% with eight-bit state despite only +0.004 nats NLL.

Compare against KVSteer-style direct schedule search with equal calibration compute, alongside remeasured joint grids, GGA+PW and PM-KVQ. First measure predicted versus actual switched-trajectory KL, ranking regret and naturally completed accuracy at matched measured peak. Earlier rounding can persist after switching, invalidating residence-time averaging.

SETTINGS
Weights — PM-KVQ and GGA use BF16. W4 transfer effect unknown.
Items — Joint §6.6 uses 200 GSM8K problems, one seed, 4096 tokens. Conditioning on successful reference termination remains unvalidated.
Sampling, inherited — GGA §5.1 matches 1/.95/20. Engine settings unverified.
Cap — Joint Fig. 4 excludes feedback residual from plotted storage. Active feedback adds 16 bits/state value.
Exact window — PM-KVQ §4.1.2 preserves first and latest 128 tokens in INT16. Isolated effect unknown.
KV codec and PM-KVQ — §4.4.1 Table 4 gives 38.33 versus 12.08 pass@1 across shrinking implementations. The 4→3→2 port changes this intervention.
State and GGA — Appendix B.1 uses 32 FP16 pivots. Table 1 gives 50.92→69.83 adding PW at four bits. Inherited correction clip .5 and λ .05 unverified.
Joint baseline — §6.6 KV4/S6 accuracy .100→.555 with feedback. Refit without feedback and with PW.
Forgetting — https://arxiv.org/html/2611.40077v1 Table 3, κ=2 shortens MATH-500 thinking 11.7–18.6%.
Metric — Joint §6.6 reports 48.5% reference budget exhaustion. Natural termination materially affects eligibility.

FILE SCREEN
IDs below are listing-only unless opened above. No closest full text failed to open.

arXiv:2611.38968 | part | jointly measured fixed widths
arXiv:2505.18610v2 | part | progressive KV cuts and gradient allocation
arXiv:2505.18610 | part | same PM-KVQ record
arXiv:2610.39931 | part | gradient-priced state widths and DP
arXiv:2610.18642 | part | additive coupled KV allocation
arXiv:2610.25431 | part | iterative surrogate-guided cache search
arXiv:2609.07966 | part | predicted admission-time configuration choice
arXiv:2609.37988 | part | learned context-dependent compression choice
arXiv:2502.04420 | part | sensitivity screening and whole-plan search
arXiv:2506.08018 | part | gradient-ranked KV layers
arXiv:2608.23599 | part | irreversible online page demotion
arXiv:2603.08727 | part | online precision demotion and eviction
arXiv:2612.18060 | part | workload-triggered KV precision reduction
arXiv:2612.14202 | part | mixed-precision policy execution
arXiv:2607.16184 | part | runtime weight/KV budget exchange
arXiv:2611.07552 | part | heterogeneous recurrent rank allocation
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2608.27513 | part | decay-aware state precision
arXiv:2609.38169 | part | propagated state perturbation cost
arXiv:2609.30950 | part | Gramian-weighted state damage
arXiv:2612.07603 | different | compresses resting states
arXiv:2608.30386 | different | checkpoint compression
arXiv:2609.02029 | part | hybrid per-head KV residency
arXiv:2611.26153 | different | migration scheduling
arXiv:2611.40077 | different | changes forgetting rather than precision
arXiv:2605.08317 | part | joint eviction and precision optimization
arXiv:2605.06675 | part | rate-distortion KV allocation
arXiv:2606.24033 | part | separable RoPE-aware bit costs
arXiv:2609.24298 | part | KL-based bit/rank allocation
arXiv:2612.22714 | part | query-weighted KV distortion
arXiv:2610.19605 | part | key-channel precision assignment
arXiv:2608.28911 | part | semantic precision assignment
arXiv:2512.19206 | part | query-conditioned precision
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2612.21564 | part | coupled residual-codec bit costs
arXiv:2610.05685 | part | precision versus retained-token count
arXiv:2610.06479 | part | future-logit KL eviction scoring
arXiv:2610.11245 | different | adaptive reads from retained bits
arXiv:2509.08315 | part | evolutionary cache allocation
arXiv:2601.07891 | part | learned pruning surrogate
arXiv:2602.22268 | part | Bayesian refinement of weight/rank search
arXiv:2105.08195 | part | Bayesian acquisition under noisy observations
arXiv:1811.08886 | part | measured hardware-aware precision search
arXiv:2410.14649 | part | budget-preserving evolutionary proposals
arXiv:2509.12019 | part | whole-plan distribution divergence search
arXiv:2607.23047 | part | sensitivity conditioned on sampled plans
arXiv:2608.30564 | part | local proposals with global evaluation
arXiv:2611.35589 | part | Fisher-weighted additive width costs
arXiv:2605.18475 | part | reusable weight allocation preferences
arXiv:2611.23388 | part | measured KL and generation feedback
arXiv:2611.28318 | part | equal-byte genetic search
arXiv:2607.00908 | part | task-weighted additive precision costs
arXiv:2611.37751 | part | termination-aware Fisher allocation
arXiv:2604.13440 | part | forward-KL component sensitivity
OpenReview:34VlQmtqkM | part | composition of local damage estimates
OpenReview:Ha1JYBbjAn | part | interacting per-head KV costs
OpenReview:yjr2jX41qO | part | channel precision allocation
OpenReview:b6qQmQ2F13 | part | memory-constrained reasoning choices
2026.findings-acl.201 | part | joint KV eviction and quantization
ACL:2026.findings-acl.201 | part | duplicate HqeKV
acl:2026.findings-acl.201 | part | duplicate HqeKV
2026.eacl-industry.9 | part | peak-aware compression frontier
ACL:2026.eacl-industry.9 | part | duplicate KV Pareto
doi:10.18653/v1/2026.eacl-industry.9 | part | duplicate KV Pareto
rStation:kv_cache_pareto_frontier/1 | part | selective KV page upgrades
```
