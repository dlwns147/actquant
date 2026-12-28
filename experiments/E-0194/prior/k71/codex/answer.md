```text
VERDICT: GO — Whether correcting gradient scores from joint replay improves naturally completed accuracy over direct configuration search at equal runtime bytes remains open; size unknown. Measure that first.

Method decomposed
1. Estimate gradient costs for recurrent heads and KV layers.
2. Perturb costs and greedily construct feasible joint plans across budgets.
3. Replay model-generated trajectories and measure next-token distribution changes.
4. Fit corrections to discrepancies between predicted and measured costs.
5. Reallocate both memories using corrected costs.

Closest full texts

Shin, November 2026 https://arxiv.org/pdf/2611.38968
§5, p.6 “measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”
Already solves joint budgeting with uniform widths. No heterogeneous score correction.

GGA+PW, October 2026 https://arxiv.org/pdf/2610.39931
§4.2 “Both stages are solved by global dynamic programming”
Gradient-weighted state allocation from unquantized trajectories. No joint replay. Table 7 gives 69.83 versus STEP+PW 63.67 on 4B.

KVSteer, December 2026 https://arxiv.org/pdf/2612.40477
§4.4 “KVSteer therefore measures the functional response of the complete swap relative to the current center.”
Closest feedback mechanism. Fixed-trajectory KL guides KV swaps and scheduling, without revising joint gradient costs. Figure 9 discussion reports 12.10% lower macro KL than LS.

AMQ, September 2025 https://arxiv.org/pdf/2509.12019
§3.5 “The quality predictor is retrained on this updated archive”
Already learns from sampled complete configurations across budgets. Weight-only evolutionary search.

PM-KVQ, July 2026 revision https://arxiv.org/pdf/2505.18610
§3.1 “decreasing them in the order of 16, 8, 4, and 2 bits.”
Progressive KV allocation without state or replay correction.

Candidate IDs (arXiv unless specified; † listing only)
2611.38968 | part | joint uniform grid
2610.39931 | part | gradient state DP
2505.18610v2 | part | progressive KV cuts
2505.18610 | part | earlier PM-KVQ
2509.12019 | part | retrained configuration predictor
2607.23047 | part | averages randomized upstream weight contexts
2610.18642 | part | additive gradient KV costs
2612.21564† | part | coupled KV codec KL allocation
2502.04420† | part | KV configuration search
2506.08018† | part | static gradient KV ranking
2609.25916† | part | Hessian allocation and end-to-end local search
2410.14649† | part | evolutionary compression search
1811.08886† | part | hardware-reward precision policy
2610.25431† | part | learned Pareto cache eviction
2509.08315† | part | evolutionary eviction allocation
2611.28318† | part | equal-byte genetic search
2605.18475† | part | reusable weight preferences
2611.35589† | part | Fisher-weighted knapsack
2609.33923† | part | randomized weight sensitivity
2611.07217† | part | gradient tile selection
2604.13440† | part | forward KL sensitivity
OpenReview:34VlQmtqkM† | part | compressed accuracy prediction
OpenReview:Ha1JYBbjAn† | part | interacting KV precisions
2610.06479† | part | KL-based eviction
2608.27513† | part | decay-based state widths
2609.30950† | part | Gramian state costs
2609.38169† | part | propagated state distortion
2611.07552† | part | heterogeneous state ranks
2610.36617† | part | spectral state ranks
2605.06675† | part | separable KV rate-distortion
2605.08317† | part | joint eviction and KV quantization
2609.24298† | part | KV bit-rank optimization
2608.23599† | part | KV rate allocation
2606.24033† | part | RoPE key allocation
2612.22714† | part | query-weighted KV allocation
2610.19605† | part | pair-norm key precision
2608.28911† | part | semantic KV precision
2611.10096† | part | multi-agent KV allocation
2609.37988† | part | learned cache compression choices
2510.08525† | part | rollout-based head selection
2603.08727† | part | adaptive KV budgeting
2609.02029† | part | hybrid KV residency
2612.14202† | different | serving infrastructure
2609.38166† | different | buffered state writes
2608.30310† | different | prefix reconstruction
2607.28495† | different | replay diagnosis
2611.40077 | different | changes forgetting
2402.02750 | different | KV codec

Need and comparison
Hybrid deployers face a real tradeoff. Shin §6.6 finds 4B GSM8K accuracy .600 BF16, .595 KV4, .345 state8 and .030 jointly KV2/state8. Compare against KVSteer-style joint swaps initialized by GGA plus MultiAlloc, equal replay compute, alongside uncorrected joint allocation and a freshly evaluated uniform grid.

Settings (effects from their original experiments)
Weights — GGA §5.1 BF16 versus AWQ4, transfer unknown.
Items — GGA random fixed problems, 2–5 responses, selection effect unknown.
Sampling inherited — GGA and Shin match 1/.95/20, engine unverified.
Cap — Shin extrapolates footprint from 512-token loss. Peak effect unknown.
Exact window — PM-KVQ additionally preserves first token, effect unknown.
KV codec — https://arxiv.org/pdf/2402.02750 Table 5, group32→128 costs 3.48 GSM8K points; residual128→64 costs .91.
State inherited — GGA retains 32 FP16 heads; PW8 raises 50.92→69.83. Clip/.05 provenance unresolved.
Forgetting — https://arxiv.org/pdf/2611.40077 Table 3, κ2 shortens MATH500 by 11.7–18.6%.
PM-KVQ — Table 5 positional scaling 1→4 gains 1.66 points; omitted scaling effect unknown.
GGA — published DP includes pivots, port effect unknown.
S — Shin §6.6 feedback raises KV4/S6 .100→.555, costs 16 extra state bits.
Metric — GGA allows 100K and repetition stops; target-length effect unknown.

All five principal PDFs opened. No failed principal full texts.
```