```text
VERDICT: GO — The gain in naturally completed correct answers from reallocating bytes among state precision, recent writes and KV during generation versus the best fixed allocation remains unmeasured (size unknown).

Steps
1. Estimate future read distortion for each head × width × queue length.
2. At the shared cap, rank feasible changes by predicted damage per net byte freed.
3. Permit lower state precision to finance longer write retention.
4. Repeat during generation and measure completed-answer accuracy.

Closest full texts

GGA+PW, 2026-10 https://arxiv.org/pdf/2610.39931
Appendix B.5: “both the window length and the bit width of every head are frozen.” Already demonstrates step 3 globally. §5.3 reports @4+PW8 beating @5 by 2.61/0.41 points on 4B/9B, costing 0.10–0.11 extra bits/value. No adaptive exchange.

Joint quantization, 2026-11 https://arxiv.org/pdf/2611.38968
§4.5: “measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier”. Shared budget, uniform widths, fixed-length optimization. Table 1 reaches +0.003 nats at 40% memory with KV4/S8.

STEPQuant, 2026-09, revised November https://arxiv.org/pdf/2609.38169
Appendix A.2: “an isolated quantization error Z produces cumulative squared output error”. Supplies step 1’s mathematical foundation without queue-dependent repeated errors.

Gossamer, 2026-11 https://arxiv.org/pdf/2611.29497
§III-D, Eq. 2: “A = {Evict, Merge, Quantize}”. Online utility comparison under pressure, confined to KV.

PM-KVQ, 2025-05, revised 2026-07 https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. KV alone follows predetermined precision reductions.

Candidate IDs
arXiv:2610.39931 | part | fixed global width/window exchange.
arXiv:2611.38968 | part | static joint frontier.
arXiv:2609.38169 | part | propagated read distortion.
arXiv:2609.30950 | part | observability-weighted distortion.
arXiv:2608.27513 | part | decay-based state precision.
arXiv:2611.29497 | part | online KV action utility.
arXiv:2505.18610 | part | progressive KV shrinking.
arXiv:2505.18610v2 | part | same revised method.
arXiv:2605.08317 | part | KV eviction/precision rate-distortion.
arXiv:2610.18642 | part | offline KV allocation.
arXiv:2611.40077 | different | changes forgetting directly.

Remaining IDs below inspected through supplied listings only.
arXiv:2609.38166 | part | periodic buffered updates.
arXiv:2610.29545 | part | periodic state encoding.
arXiv:2610.15709 | part | buffered update preservation.
arXiv:2611.07552 | part | head-specific projection ranks.
arXiv:2612.28739 | part | fixed ranks with online basis changes.
arXiv:2612.02307 | part | adaptive residual representation.
arXiv:2610.36617 | part | spectral state-rank allocation.
arXiv:2608.30386 | different | checkpoint compression.
arXiv:2611.36893 | different | checkpoint update coding.
arXiv:2612.07603 | different | inactive state slots.
arXiv:2612.29580 | part | selectively protects slow heads.
arXiv:2610.15139 | part | diagnoses accumulated state error.
arXiv:2611.01864 | part | temporal error correlations.
arXiv:2609.39185 | different | rounding intervention.
arXiv:2603.08727 | part | online KV actions.
arXiv:2609.02029 | part | hybrid KV residency.
arXiv:2609.07966 | part | prompt-level configuration choice.
arXiv:2612.18060 | part | dynamic KV reclamation.
arXiv:2612.14202 | part | mixed-precision serving policies.
arXiv:2610.05685 | part | KV count/precision exchange.
arXiv:2609.24298 | part | KV rank/bit exchange.
arXiv:2605.06675 | part | static rate-distortion allocation.
arXiv:2608.23599 | part | graded KV precision.
arXiv:2612.22714 | part | query-weighted KV distortion.
arXiv:2610.11245 | different | read bandwidth.
arXiv:2610.14754 | different | recurrent signals guide KV eviction.
arXiv:2610.14754v2 | different | same eviction mechanism.
arXiv:2609.27470 | different | state-guided KV eviction.
OpenReview:b47jrUdTcU | different | state-guided retention.
OpenReview:Ha1JYBbjAn | part | head-specific KV precision.
arXiv:2502.04420 | part | offline KV sensitivity search.
arXiv:2506.08018 | part | gradient-based KV allocation.
arXiv:2610.25431 | part | layerwise cache search.
arXiv:2609.37988 | part | learned cache configuration.
arXiv:2612.21564 | part | residual-codec precision allocation.
arXiv:2611.35589 | part | Fisher-weighted budget optimization.
arXiv:2605.18475 | part | global weight-bit allocation.
arXiv:2402.02750 | different | KV codec and residual window.
No closest PDF failed to open.

Need and comparator
Hybrid serving operators face growing KV alongside persistent recurrent state. Compare against a validation-tuned joint frontier combining GGA+PW, multiple fixed queue lengths and progressive KV, plus MultiAlloc (https://arxiv.org/pdf/2610.18642 Table 1, 46.35 versus PM-KVQ 44.95 at 423 MB). First measure paired accuracy at identical packed peak bytes.

Settings
Weights — GGA §5.1 BF16. STEPQuant Table 3 AWQ4 Qwen3.8-27B averages 79.32→78.98 with four-bit state.
Items — GGA uses fixed unfiltered task lists, two/five responses. Selection effect unknown.
Sampling inherited — GGA matches 1/.95/20. Engine unverified.
Cap — GGA Table 3 charges 5.784 bits/value for nominal four-bit PW8.
Exact window — PM §4.1 protects first and recent 128 tokens. Effect unknown.
KV code — PM uses asymmetric groups 128. Rotation effect unknown.
State — GGA retains 32 FP16 pivots. PW8 raises 4B @4 from 50.92 to 69.83. Fixing PW8 everywhere prevents testing step 3.
Inherited clip .5 and λ .05 — unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 κ=2 shortens MATH-500 thinking 11.7–18.6%.
N — PM uses 16→8→4→2. Port effect unknown.
G — sweep KV splits and queue lengths.
S — joint §6 feedback raises KV4/S6 GSM8K .100→.555, costs 16 additional state bits/value.
Metric — joint uses 4096 tokens, 48.5% of BF16 generations hit limit. GGA allows 100000.
```