```text
VERDICT: GO — Whether one calibration at period 9 can guide joint state and KV reductions as generation progresses remains open. The accuracy lost by using existing allocation methods at the same peak memory is size unknown.

What is proposed
1. Measure each recurrent head’s damage at candidate widths once, at P=9.
2. Predict other periods by multiplying by √(9/P).
3. During generation, choose the next reduction across state widths, write-buffer slots and KV widths under one cap.

Closest published work

PACE, October 2026
https://arxiv.org/html/2610.29545v1
§3.2, Eq. 5: “E_h=e_h/(1-a_h^{2dP}).”
§5.3: “The ranking is computed once per checkpoint on eight held-out windows of 2,048 tokens.”
This nearly supplies steps 1–2. For slow decay, its retained RMS error scales approximately as 1/√P. That approximation need not hold for faster decay or downstream loss. PACE fixes the allocation.

GGA+PW, October 2026
https://arxiv.org/html/2610.39931v1
§4.2.3: “deployment directly uses the frozen pivot set and bit-width table, without backpropagation.”
It prices heads and allocates globally. Its rolling queue still requantizes history every step. Eight slots do not establish a nine-token rounding period.

Joint KV-Cache and Recurrent-State Quantization, November 2026
https://arxiv.org/html/2611.38968v1
§4: “measuring L on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier”.
It answers where to spend memory using uniform widths, without online head decisions.

PM-KVQ, July 2026 revision
https://arxiv.org/html/2505.18610v2
§3.4: “gradually lowering the bit-width from 16-bit to the allocated Fbit”.
Progressive reductions follow predetermined block targets.

Geodesia-KV, August 2026
https://arxiv.org/html/2608.23599v1
§3.2: “Once a block exits the recent window (regulated via a retire_after parameter), its assigned precision becomes immutable.”
It prices irreversible KV reductions without recurrent-state competition.

Need and strongest comparison

Hybrid-model operators face a real trade-off. PACE Appendix A, Table 3a, reports Qwen3.5-4B INT4 averages of 76.7, 84.1 and 86.0 at periods 1, 8 and 32, costing 4.60, 5.28 and 7.64 resident bits respectively.

Compare against PACE’s decay-aware prices, GGA+PW plus progressive KV, and direct calibration at every period using the identical online allocator. First measure ranking errors and naturally completed accuracy on fresh prompts at equal measured peak bytes.

Settings

Weights — GGA and PM-KVQ use BF16. W4 transfer unknown.
Items — GGA §5.1 samples before evaluation. Completion-selection bias unknown.
Sampling — inherited 1/20/.95 matches GGA. Engine unverified.
Cap — PACE Appendix F measures 5.32 versus 5.28 predicted bits.
Exact window — PM-KVQ §4.1 retains first and latest 128 tokens in INT16. Isolated effect unknown.
KV code — PM-KVQ Table 5 positional calibration gains 1.66 points. Shared-code transfer unknown.
State codec — GGA §5.2 PW-S8 adds 18.92 points at 4B. Inherited clip .5 and lambda .05 unverified.
Forgetting — https://arxiv.org/html/2611.40077v1 Table 3, κ=2 shortens MATH-500 thinking 11.7–18.6%.
PM-KVQ — published final choices {2,4} or {4,8}. Port effect unknown.
GGA — retains 32 FP16 heads. Removing them unmeasured.
S — joint paper §4.3 charges 16 residual bits. GSM8K KV4/S6 rises .100→.555 with feedback.
Metric — joint paper reports 48.5% BF16 budget exhaustion at 4096 tokens. Natural-end scoring effect unknown.

IDs reviewed in full or methods
2610.29545 | part | decay-dependent period pricing and fixed head allocation
2610.39931 | part | frozen state prices and rolling writes
2611.38968 | part | joint static width grid
2505.18610 | part | progressive KV reductions
2505.18610v2 | part | predetermined block targets
2608.23599 | part | irreversible KV demotion
2605.08317 | part | rate-distortion allocation frozen after prefill, §6
2610.18642 | part | static layer and token allocation, §3
2611.40077 | different | changes decay directly

Remaining candidates seen only in supplied listings
2610.15709 | part | periodic low-rank write merging
2612.28739 | part | calibrated state ranks
2609.33051 | different | sketches state reads
2610.15139 | different | scale feedback
2611.07552 | part | heterogeneous state ranks
2608.27513 | part | decay-based state precision
2609.30950 | part | propagated state error
2608.30386 | part | decay-based compression
2612.12939 | part | extrapolated pruning sensitivity
2610.36617 | part | spectral state allocation
2612.07603 | different | running versus resting state
2610.13778 | different | replay replaces stored state
2611.14246 | different | online state factorization
2610.19605 | part | mixed key precision
2609.07966 | part | prompt-level budget choice
2610.25431 | part | decoder cache search
2609.02029 | part | per-head retention
2610.14754 | part | state predicts KV eviction
2610.14754v2 | part | state predicts KV eviction
2609.24298 | part | KV bit-rank exchange
OpenReview:Ha1JYBbjAn | part | per-head KV pricing
2605.06675 | part | rate-distortion KV allocation
2610.05685 | part | precision versus token count
2611.10096 | part | coordinated KV precision
2612.22714 | part | query-weighted KV prices
2502.04420 | part | layer sensitivity search
2506.08018 | part | gradient-based KV widths
2512.19206 | part | query-aware KV widths
2606.24033 | part | rotary-aware KV allocation
2608.28911 | part | semantic KV widths
2608.05326 | part | reversible KV precision
2612.14202 | part | serving mixed KV policies
2611.35589 | part | Fisher-based rate allocation
2605.18475 | part | global bit allocation
2609.33923 | part | single-probe pricing
2602.22268 | different | weights and adapters
2611.07946 | different | classification rate-distortion
2208.11580 | part | calibrated discrete allocation
1901.06588 | different | accumulator precision scaling
2402.02750 | different | underlying KV codec

No full-text access failure among the five closest works.
```