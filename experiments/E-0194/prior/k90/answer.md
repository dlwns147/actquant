# Codex: GO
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

# Claude: STOP
```
VERDICT: STOP
The core loop is already published. AMQ refits a JSD-trained surrogate on the plans its own search picks, then searches again. PM-KVQ lowers bits once the memory budget fills. 2611.38968 sets state and KV widths jointly on a hybrid. Combining the three is a new domain for the loop, not a new method. The only evidence on what the refit adds is small: AMQ Tab. 10 shows 9.10→9.03 C4 PPL from 100 to 200 iterations, with "negligible" gains after that. It is also not theory-grounded, which the goal asks for.

Closest works (full text opened):
- AMQ, arXiv 2509.12019 (2025-09), §3.5: candidates are "evaluated to obtain their true quality scores, which are used to update the archive… The quality predictor is retrained on this updated archive, and the search process is repeated." Shares steps 1–4 (measure JSD against the original, refit, search, repeat). Differs at the plan space: static weight bits, no KV/state, no time axis. Nobody tested a refit against a frozen predictor.
- PM-KVQ, arXiv 2505.18610 (2025-05, v2 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy… 16, 8, 4, and 2." Shares the "lower precision as the cache fills" step. Differs in that its targets come from first-order sensitivity and an integer program, with no refit from measurements and no state.
- 2611.38968 (2026-11), §4.5: "measuring ℒ on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier." Shares joint state+KV widths on Qwen3.5-4B. Differs in that widths are fixed for the whole generation and there is no predictor.
- MOSAIC, 2610.25431 (2026-10), §3.1: "After each evaluation… an MLP classifier… is trained." The same refit loop, but over token budgets on task score, not precision.
- I2LP, NeurIPS 2026 poster 151893 (listing/abstract only): "surrogates can suffer from surrogate-task mismatch, especially when many layers [change]." Already names the failure that refitting is meant to fix.

Ids:
2509.12019 same (steps 1–4) | 2505.18610(v2) part (schedule) | 2611.38968 part (joint widths) | 2610.25431 part (refit loop, eviction) | 2609.07966 part (whole-config predictor, one pick) | 2502.04420 part (KV pair search) | 2509.08315, 2410.14649 part (evolutionary search) | 2603.08727, 2612.18060, 2611.29497 part (runtime demotion under a cap, no learned predictor) | 2611.28318, 2612.21564, 2610.18642, OpenReview:34VlQmtqkM part (the proxy/predictor fails on accuracy) | 2605.18475, 2611.23388, 2602.22268 part (learned or closed-loop precision choice, weights) | 2610.15139, 2610.15709, 2607.16892, 2610.00694, remaining ids different (no plan search).

Is the need real: yes, but it is met as a search engineering step. People who allocate runtime memory today run AMQ-style search (archive, surrogate, NSGA-II) or PM-KVQ's shrink order. What decides the outcome is the proxy, not the refit: LoopDelta found equal-storage KL gains "did not consistently improve reasoning accuracy". 2611.28318 found NLL gains turned into an ARC-C loss. Refitting on token divergence inherits that problem.

Strongest comparison: AMQ's loop applied to the same time-indexed plans, plus PM-KVQ's progressive shrink and the 2611.38968 grid (i.e. your arms N and S), at the same ledger cap.

Settings: no `Settings:` first line, so not judged one by one. Inherited lines (sampling, clip/λ) stay OPEN as marked.
Seen only in a listing or abstract: I2LP, the AutoQuant KV pages. The last 21K characters of MOSAIC were not read.
```

One open item that is not about novelty: nobody has measured how much a time-varying joint state/KV schedule beats a fixed joint plan at the same cap. That is a measurement on the arms you already have, not a reason to build the refit loop.

Sources:
- [AMQ, arXiv 2509.12019](https://arxiv.org/html/2509.12019)
- [PM-KVQ, arXiv 2505.18610](https://arxiv.org/html/2505.18610)
- [Joint KV-Cache and Recurrent-State Quantization, arXiv 2611.38968](https://arxiv.org/html/2611.38968)
- [MOSAIC, arXiv 2610.25431](https://arxiv.org/html/2610.25431)
- [I2LP, NeurIPS 2026 poster 151893](https://neurips.cc/virtual/2026/poster/151893)
- [AutoQuant KV, NVIDIA Model Optimizer](https://nvidia.github.io/Model-Optimizer/announcements/autoquant-kv.html)
- [KVTuner, arXiv 2502.04420](https://ar5iv.labs.arxiv.org/html/2502.04420)

