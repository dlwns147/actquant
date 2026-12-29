```text
VERDICT: GO — Whether weighting future damage by dependence on distant context improves recall over long-calibrated, unweighted joint allocation remains open, size unknown. question.md measures the existing deficit against no cuts at 0.7 [0.3,1.1] errors/100 accesses overall and 2.5 [1.1,4.1] beyond 32 lines.

DECISION STEPS
1. On uncompressed calibration text, measure each token’s full-minus-128-token log probability.
2. Estimate each candidate head downgrade’s squared first-order effect on future log probabilities.
3. Weight those effects by step 1.
4. Rank state and KV downgrades together by incremental damage per byte freed.

CLOSEST FULL TEXTS
October 2024, LongCE https://arxiv.org/pdf/2410.23771
§3 Eq.2 “LSDθ(xi) = log Pθ(xi|li) − log Pθ(xi|si).” Steps 1 and 3 already exist for training loss. Eq.7 uses bounded reweighting, without memory allocation.

October 2026, GGA+PW https://arxiv.org/pdf/2610.39931
§4.2 Eq.8, contribution summary “weighting squared candidate quantization residuals coordinatewise with squared gradients.” Step 2 uses aggregate future-loss adjoints and diagonal risk, then state-only dynamic programming.

December 2026, Beyond the Calibration Window https://arxiv.org/pdf/2612.12939
§5 Table 5 “increasing the calibration window from 2K to 32K improves average retrieval accuracy from 35.22 to 37.64”. Corrected 2K GGA reaches 36.63. Head lifetime supplies the correction, without token-specific dependence.

May 2026, RateQuant https://arxiv.org/pdf/2605.06675
§3.2 “We estimate per-head importance via squared gradient norms of the KV projection outputs.” §3.3 greedily adds bits by marginal distortion reduction. KV only.

November 2026, Joint KV-Cache and Recurrent-State Quantization https://arxiv.org/pdf/2611.38968
§4 “measuring L on a grid of (bkv,bs) pairs”. Shared cap, one width per memory. §6 reports 4B retrieval falling from 100% to 92% at 16K with KV2.

NEED AND COMPARATOR
Hybrid inference operators face a demonstrated retrieval/reasoning tradeoff. Compare against the identical unweighted queue with 32K calibration, corrected GGA+PW and independently calibrated RateQuant K/V curves, optimizing their budget split. Measure paired distant-recall errors first. Specify treatment of negative log-probability differences before testing.

SETTINGS
Sampling inherited — GGA §5 matches 1/.95/20, engine unverified.
State codec — GGA retains 32 FP16 pivots and {2,4,6,8}. PW8 raises 4B average 50.92→69.83. Inherited clip/.05 unverified.
Cap — Joint §4 charges feedback storage. S6 feedback raises GSM8K .105→.560.
Weights/items/metric — Joint uses BF16, 200 GSM8K items, 4096 output limit, 48.5% hit it. Selection effect unknown.
Exact window/PM — https://arxiv.org/pdf/2505.18610 §§2–3 preserves first token and uses 16→8→4→2. Isolated effect unknown.
KV codec — RateQuant §4 KIVI 2.5-bit joint versus separate K/V calibration 73.1→14.9 PPL.
Forgetting — https://arxiv.org/pdf/2611.40077 Table 3 κ=2 shortens MATH-500 by 11.7–18.6%.
Remaining settings lack isolated evidence.

IDS — † listing only. No selected PDF failed to open.
arXiv:2610.39931 | part | 2, state-only DP
arXiv:2612.12939 | part | 3, head lifetime correction
arXiv:2611.38968 | part | 4, memory-wide grid
arXiv:2605.06675 | part | 2/4, KV marginal allocation
arXiv:2505.18610 | part | 4, progressive KV layers
arXiv:2505.18610v2 | part | 4, same PM-KVQ
arXiv:2611.40077 | different | changes recurrence itself
arXiv:2609.38169† | part | 2, propagated readout error
arXiv:2609.30950† | part | 2, Gramian readout MSE
arXiv:2608.27513† | part | 2, decay-based state allocation
arXiv:2610.36617† | part | 4, state rank allocation
arXiv:2611.07552† | part | 4, heterogeneous state ranks
arXiv:2612.28739† | part | 4, spectral head ranks
arXiv:2608.30386† | part | 3, decay horizon
arXiv:2610.18642† | part | 2/4, gradient-weighted KV L1
arXiv:2506.08018† | part | 2, KV layer gradients
arXiv:2605.08317† | part | 4, KV eviction and precision
arXiv:2606.24033† | part | 4, RoPE key allocation
arXiv:2609.24298† | part | 4, KV bit/rank optimization
arXiv:2502.04420† | part | 4, layer sensitivity search
arXiv:2612.22714† | part | 2, query-weighted score error
arXiv:2608.04074† | part | 2, query covariance
arXiv:2512.19206† | part | 3, query-aware KV
arXiv:2610.19605† | part | 4, key pair norms
arXiv:2611.10096† | part | 2, recent-window KV proxy
arXiv:2608.23599† | part | 4, KV rate-distortion
arXiv:2608.28911† | part | 4, semantic KV precision
arXiv:2609.02029† | part | 4, KV head residency
arXiv:2603.08727† | part | 4, online KV demotion
arXiv:2610.25431† | part | 4, layer cache search
arXiv:2611.29497† | part | 4, KV utility
arXiv:2602.02599† | part | 2, Fisher channel pruning
arXiv:2602.02599v4† | part | 2, same RAP
arXiv:2611.35589† | part | 2/4, weight Fisher allocation
arXiv:2609.25916† | part | 2, weight Hessian risk
arXiv:2605.18475† | part | 4, global weight allocation
arXiv:2611.37751† | part | 3, termination-sensitive experts
arXiv:2612.13325† | part | 1, far-context gain
arXiv:2612.01782† | part | 2, future-use block selection
arXiv:2612.23920† | different | memory intervention diagnosis
arXiv:2609.01587† | different | weight restoration
OpenReview:Ha1JYBbjAn† | part | 4, KV head precision
OpenReview:yjr2jX41qO† | part | 3, retrieval channels
Choi:WarpQuant† | part | 2, output Fisher weights
release:WarpQuant† | part | 2, same estimator
rStation:kv_cache_pareto_frontier/1† | part | 4, question-guided KV pages
```