```text
VERDICT: GO — Whether accounting for signed interactions across repeated writes changes the optimal state/KV precision schedule and improves generated answers at identical peak bytes remains unmeasured; size unknown.

THE DECISION

1. During calibration, obtain downstream prediction gradients for recurrent writes and KV entries together.
2. For each head, width and lowering time, sum signed gradient–rounding-error inner products over subsequent writes, then square and average. Retain temporal cross terms.
3. Price KV demotions in the same units.
4. Jointly optimize discrete widths and demotion times under the runtime byte cap.

CLOSEST FULL TEXTS

Huang et al., GGA (Oct 2026)
https://arxiv.org/pdf/2610.39931
§4.2.2, Eq. 8: “Equation (8) uses diagonal sensitivity weighting on the reference trajectory”. Already prices candidate state residuals using downstream gradients and solves discrete allocation by dynamic programming. Squares before aggregating writes. Appendix D, Table 7: GGA+PW scores 69.83 versus STEP+PW 63.67 at 5.784 versus 5.790 bits/value.

Nazari et al. (Nov 2026)
https://arxiv.org/pdf/2611.01864
§4.3, Proposition 3, Fig. 3d: “Under SR, these interactions vanish in expectation.” Demonstrates positive temporal reinforcement under nearest rounding. Measures accumulated state error rather than prediction-sensitive allocation costs.

Lee et al., Corrected Fisher (Dec 2026)
https://arxiv.org/pdf/2612.12939
§3.2, Eqs. 5–6: “Computing Fh,j(W) requires one forward and backward pass per calibration sequence.” Already sums signed contributions across time before squaring and allocates recurrent capacity across heads. Perturbation is shared channel removal, not candidate write rounding.

Shin (Nov 2026)
https://arxiv.org/pdf/2611.38968
Eq. 14: “Given a total memory budget B (in bits) for the two caches at context length T”. Jointly evaluates two global widths at fixed length. §6.6 reports joint KV4/S6 GSM8K accuracy rising from 0.100 to 0.555 with error feedback.

PM-KVQ (May 2025)
https://arxiv.org/pdf/2505.18610
§3.1: “Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”. §3.2, Eqs. 7–8 optimize block widths by integer programming. Demotion follows prescribed thresholds; recurrent memory is absent.

NEED AND FIRST TEST

Hybrid serving engines genuinely face this tradeoff. Compare GGA+PW combined with PM-KVQ and an empirically optimized joint split, including feedback storage. Hold solver, codecs and peak bytes fixed. Compare diagonal, within-write squared inner product, and full temporal scores against replayed loss and generated accuracy. Include stochastic rounding as a negative control. Exact optimization of additive prices still omits interactions between heads and memories.

ID AUDIT
Full texts above and STEPQuant opened. L denotes listing/notes only, P partial inspection. No closest PDF failed.

arXiv:2610.39931 | part | diagonal write costs, global state DP
arXiv:2611.01864 | part | temporal cross terms in state error
arXiv:2612.12939 | part | temporal Fisher for channel pruning
arXiv:2611.38968 | part | fixed-length joint width sweep
arXiv:2505.18610 | part | progressive KV and integer allocation
arXiv:2505.18610v2 | part | same PM-KVQ work
arXiv:2609.38169 | part | lifetime allocation, single-injection replay
arXiv:2609.30950 | part | P, readout Gramian
arXiv:2610.18642 | part | P, additive KV gradient costs
arXiv:2612.14202 | part | P, heterogeneous KV serving
arXiv:2608.27513 | part | L, decay-based state widths
arXiv:2611.07552 | part | L, heterogeneous state ranks
arXiv:2610.36617 | part | L, spectral state rank allocation
arXiv:2608.30386 | different | L, checkpoint compression
arXiv:2610.15709 | different | L, write preservation
arXiv:2609.39185 | part | L, temporal rounding dependence
arXiv:2610.29545 | different | L, periodic re-encoding
arXiv:2609.04490 | part | L, repeated writeback feedback
arXiv:2611.12127 | part | L, recurrent rounding failure
arXiv:2612.29580 | part | L, nearest-rounding stalls
arXiv:2611.35589 | part | L, Fisher weight knapsack
arXiv:2609.25916 | part | L, structured curvature allocation
arXiv:2607.17568 | part | L, cross-module Fisher interactions
OpenReview:34VlQmtqkM | part | L, compositional margin prediction
arXiv:2605.18475 | part | L, arbitrary-budget weight allocation
arXiv:2611.07217 | different | L, weight tiles
arXiv:2506.08018 | part | L, gradient KV allocation
arXiv:2605.06675 | part | L, KV rate-distortion allocation
arXiv:2605.08317 | part | L, KV eviction and precision
arXiv:2609.24298 | part | L, KV bit/rank allocation
arXiv:2502.04420 | part | L, layerwise KV precision
OpenReview:Ha1JYBbjAn | part | L, KV head interactions and timing
arXiv:2612.22714 | part | L, query-weighted KV distortion
arXiv:2611.10096 | part | L, multi-agent KV allocation
arXiv:2606.24033 | part | L, position-sensitive KV bits
arXiv:2608.28911 | part | L, semantic KV precision
arXiv:2610.19605 | part | L, pair-norm key precision
arXiv:2606.08635 | different | L, KV transfer precision
arXiv:2610.11245 | different | L, read precision
arXiv:2610.25431 | part | L, decoder cache search
arXiv:2609.02029 | part | L, hybrid KV residency
OpenReview:b47jrUdTcU | part | L, temporal hybrid KV retention
arXiv:2608.07855 | part | L, lifecycle demotion
arXiv:2611.29497 | part | L, constant-budget KV utility
arXiv:2512.01953 | different | L, weight/KV frontier
2026.eacl-industry.9 | different | L, same frontier
ACL:2026.eacl-industry.9 | different | L, same frontier
doi:10.18653/v1/2026.eacl-industry.9 | different | L, same frontier
github:tomalmog/carrykernel | different | L, feedback implementation
```