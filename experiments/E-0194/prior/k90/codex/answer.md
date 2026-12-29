```text
VERDICT: GO
Whether learned joint switch times improve naturally completed correct answers over the best fixed split and progressive allocation at equal peak memory remains open. Size unknown.

The proposed steps are (1) measure whole-plan token-distribution divergence, (2) refit a damage predictor on selected plans, (3) optimize state and KV precision transitions under one growing-cache constraint, (4) evaluate candidates and repeat.

Closest full texts

AMQ, Sep 2025 https://arxiv.org/pdf/2509.12019
§3.5 “The quality predictor is retrained on this updated archive, and the search process is repeated for a fixed number of iterations.” JSD, RBF prediction and evolutionary search already cover 1,2,4 for weights. Appendix G reports 65.59 versus 61.35 one-shot at three bits.

MOSAIC, Oct 2026 https://arxiv.org/pdf/2610.25431
p.3 “an MLP classifier (two hidden layers of 32 units) is trained to separate the rank-1 configurations from the rest”. Iterative cache search predicts Pareto membership for eviction budgets.

Joint KV-State, Nov 2026 https://arxiv.org/pdf/2611.38968
§5 “measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”. Joint allocation uses constant widths.

PM-KVQ, May 2025, revised Jul 2026 https://arxiv.org/pdf/2505.18610v2
§3.1 “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. KV alone follows calibrated block priorities.

GGA+PW, Oct 2026 https://arxiv.org/pdf/2610.39931
§4 “Both stages are solved by global dynamic programming”. Frozen state allocations use gradient-weighted costs.

ID assessment (additional IDs below are listing-only unless cited elsewhere)

2509.12019 | part | 1,2,4 already implemented
2610.25431 | part | 2,4 eviction classifier
2611.38968 | part | 3 static joint frontier
2505.18610 | part | 3 progressive KV
2505.18610v2 | part | 3 progressive KV
2610.39931 | part | 3 state DP
2502.04420 | part | offline KV plan search
2609.07966 | part | predicted admission choice
2607.23047 | part | sampled upstream sensitivity
2609.02029 | part | hybrid KV residency
2611.07552 | part | recurrent projection allocation
2607.16892 | different | length reservation
2603.08727 | part | online KV management
2611.29497 | part | pressure-triggered KV actions
2610.19605 | part | key precision assignment
2026.findings-acl.201 | part | offline eviction and precision
ACL:2026.findings-acl.201 | part | same HqeKV search
acl:2026.findings-acl.201 | part | same HqeKV search
OpenReview:b6qQmQ2F13 | part | reasoning memory frontier
2510.10964 | part | precision versus reasoning budget
2512.01953 | part | weight/cache frontier
2026.eacl-industry.9 | part | same fixed frontier
ACL:2026.eacl-industry.9 | part | same fixed frontier
doi:10.18653/v1/2026.eacl-industry.9 | part | same fixed frontier
2609.33536 | part | runtime KV fidelity
2510.01290 | part | thought-dependent KV compression
2611.23388 | part | iterative quantization design
2609.37988 | part | learned KV selector
OpenReview:34VlQmtqkM | part | compositional damage prediction
2602.22268 | part | Bayesian weight/rank search
2509.08315 | part | evolutionary KV allocation
2611.28318 | part | equal-byte genetic search
2605.18475 | part | global weight allocation
2612.18060 | part | memory-pressure KV demotion
2609.33923 | part | static probe costs
2510.08525 | part | learned head compression
2611.35589 | part | analytical allocation
2611.14418 | part | decoding-time weight escalation
OpenReview:Ha1JYBbjAn | part | KV interactions and scale timing
2410.14649 | part | whole-model evolutionary evaluation
2607.16184 | part | runtime weight/KV trade
2609.24298 | part | KL bit/rank optimization
1811.08886 | part | hardware-aware policy search
2612.22714 | part | query-calibrated KV allocation
2609.30950 | part | recurrent distortion prediction
2610.18642 | part | static KV allocation
2605.08317 | part | joint KV eviction/precision
2609.38169 | part | state error propagation
2609.01587 | part | global restoration measurements
2609.38166 | different | periodic write buffering
2611.10096 | part | coordinated KV precision
2608.27513 | part | decay-based state allocation
2612.14202 | part | runtime KV policy execution
2506.08018 | part | gradient-based KV assignment
2604.13440 | part | divergence sensitivity
2610.05685 | part | precision/sample-count trade
2512.19206 | part | query-aware KV precision
2605.06675 | part | rate-distortion KV allocation
2606.24033 | part | positional bit allocation
2610.27393 | part | measured proxy correction
2105.08195 | part | iterative multiobjective acquisition
2610.00694 | different | divergence-to-flip analysis
2612.29580 | different | stopping failure diagnosis
2611.40077 | different | decay intervention
2402.02750 | different | underlying KV codec

Need and decisive comparison

Hybrid reasoning deployments face real losses. Joint §6 reports Qwen3.5-4B GSM8K accuracy .600→.345 with eight-bit state despite only +.004 NLL. Six-bit state hits the generation limit 99.5% versus 48.5%.

Compare AMQ search on the identical schedule menu, frozen versus refitted predictors, and directly evaluated schedules. Include joint-grid, GGA+PW and progressive KV combinations. MultiAlloc Table 1 https://arxiv.org/pdf/2610.18642 beats PM-KVQ 46.35 versus 44.95 at 423 MB on Llama-3-8B.

Settings

Weights — Joint §4 uses BF16. AWQ interaction unknown.
Items — Joint uses 200 fixed GSM8K problems, one seed. Completion-conditioned selection effect unknown.
Sampling inherited — Joint matches 1/.95/20, min-p zero. Engine unverified.
Cap — GGA Appendix B.5 charges 5.784 effective bits at @4+PW. Measure actual peak.
Exact window — PM-KVQ §2 preserves first token. Isolated effect unknown.
KV code — PM-KVQ Table 4 equivalent versus direct shift gives 38.33 versus 12.08 AIME pass@1.
State inherited — PW8 adds 1.03125 bits/value. Correction .5/.05 unverified.
Forgetting — κ=2 shortens MATH-500 thinking 11.7–18.6% https://arxiv.org/pdf/2611.40077
N — Published 16→8→4→2 includes channel reparameterization. Port penalty unknown.
G — FP16 pivots included. Table 1 GGA@4 rises 50.92→69.83 with PW8.
S — Joint §6 KV4/S6 feedback raises .100→.555 but costs another 16 state bits. Refit grid with PW.
Metric — GGA §5 permits repetition stops and 100K tokens. Natural-end effect unknown.

All five closest PDFs opened. No engine files inspected.
```