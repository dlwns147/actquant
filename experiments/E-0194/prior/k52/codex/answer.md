```text
VERDICT: GO — Whether dynamically exchanging recurrent-state precision for KV precision improves generated-answer accuracy over a length-conditioned, separately optimized split at equal peak memory remains unmeasured (size unknown).

Steps
1. Estimate remaining damage for each head and candidate width.
2. Retain efficient state transitions on the lower convex hull.
3. On memory pressure, price each transition using fixed state bytes or current-length KV bytes.
4. Demote the cheapest eligible transition across both memories, repeating until feasible. State widths emerge from these decisions.

Closest full texts

Shin, November 2026
https://arxiv.org/pdf/2611.38968
§2: “We therefore use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Eq. 14 already formulates the shared length-dependent budget. §4.4 extrapolates 4K/32K memory while holding 512-token loss constant. No live head exchanges.

Huang et al., October 2026
https://arxiv.org/pdf/2610.39931
§4.2.3: “Both stages are solved by global dynamic programming”
Appendix B.2 optimizes individual recurrent heads under a nominal state budget. State widths already emerge from optimization. KV never competes.

Zuo et al., May 2026, revised June
https://arxiv.org/pdf/2605.06675
§3.3: “maintain a max-heap sorted by marginal gain”
Separate K/V head allocation already uses greedy marginal distortion. Appendix B.3 proves optimality for equal-cost bit increments.

Zhou et al., December 2026
https://arxiv.org/pdf/2612.18060
§4.3, Fig. 9: “A demotion frees the same 1.2 GB in place in about 4 ms and needs no extra memory.”
Downshift implements live KV demotion using profiled layer order. No recurrent competition.

Li, January 2000
https://www.microsoft.com/en-us/research/wp-content/uploads/2016/12/msri_jpeg.pdf
PDF p.20: “Once the R-D convex hull is calculated, the optimal R-D optimization becomes simply the search of a global R-D slope”
JPEG2000 already supplies the cross-component allocation principle.

Need and decisive comparison

Serving operators face real reclamation costs. Downshift measures 2.8 seconds of recomputation stall at 32K. Shin reports Qwen3.5-4B KV4/S6 with feedback at 55.5% GSM8K versus 60% BF16. Neither measures the proposed gain.

Compare against Shin’s length-conditioned frontier composed with GGA+PW and RateQuant, plus Downshift-style physical reclamation. Measure paired free-running accuracy, packed peak bytes including temporary buffers, and latency across crossover lengths.

Also compare exact discrete optimization. To free four bytes, a ten-byte step costing five damage beats a four-byte step costing three by ratio but loses in total damage. Convex hulls alone cannot guarantee integer optimality.

IDs — F means full text inspected, P partial text, L listing only, X browser verification blocked.

arXiv:2611.38968 | part | F — joint length-dependent split, uniform widths.
arXiv:2610.39931 | part | F — global recurrent-head allocation.
arXiv:2605.06675 | part | F — marginal K/V heap.
arXiv:2612.18060 | part | F — pressure-triggered KV demotion.
arXiv:2605.08317 | part | F — post-prefill per-head water-filling, equal K/V budgets.
arXiv:2610.18642 | part | P — offline KV budget dynamic programming.
arXiv:2609.38169 | part | P — lifetime-aware state allocation.
arXiv:2611.29497 | part | P — online KV compression utilities.
arXiv:2608.30386 | part | P — state demotion, separate KV allocation.
arXiv:2612.07603 | part | P — cached-state value per byte, active states exact.
OpenReview:Ha1JYBbjAn | part | X — K/V head sensitivity and scale timing.
OpenReview:b47jrUdTcU | different | X — hybrid KV retention.
arXiv:2608.27513 | part | L — decay-aware state precision.
arXiv:2609.30950 | part | L — propagated state distortion.
arXiv:2611.07552 | part | L — heterogeneous state-head ranks.
arXiv:2610.36617 | part | L — spectral state-rank allocation.
arXiv:2612.28739 | part | L — online state compression.
arXiv:2611.14246 | part | L — online state rank compression.
arXiv:2612.02307 | part | L — adaptive state residual.
arXiv:2610.15709 | part | L — state update preservation.
arXiv:2610.15139 | part | L — recurrent damage dynamics.
arXiv:2609.38166 | part | L — periodic state requantization.
arXiv:2612.21564 | part | L — residual KV bit allocation.
arXiv:2609.24298 | part | L — key bit/rank optimization.
arXiv:2609.02029 | part | L — hybrid KV-head residency, native state.
arXiv:2603.08727 | part | L — online KV demotion and eviction.
arXiv:2609.07966 | part | L — admission-time compression selection.
arXiv:2609.37988 | part | L — learned contextual KV choices.
arXiv:2610.25431 | part | L — layer eviction budget search.
arXiv:2509.08315 | part | L — evolutionary KV allocation.
arXiv:2502.04420 | part | L — layerwise K/V precision search.
arXiv:2506.08018 | part | L — gradient-ranked KV precision.
arXiv:2505.18610 | part | L — progressive KV quantization.
arXiv:2505.18610v2 | part | L — progressive block allocation.
arXiv:2512.19206 | part | L — query-sensitive KV precision.
arXiv:2510.01290 | part | L — thought-dependent KV precision.
arXiv:2608.23599 | part | L — graded KV rate-distortion allocation.
arXiv:2606.24033 | part | L — key distortion allocation.
arXiv:2608.14191 | part | L — transform-coding KV distortion.
arXiv:2612.22714 | part | L — calibrated key precision, fixed values.
arXiv:2611.10096 | part | L — coordinated KV precision.
arXiv:2608.28911 | part | L — semantic KV precision allocation.
arXiv:2609.33536 | part | L — runtime KV fidelity changes.
arXiv:2612.14202 | part | L — mixed-precision KV execution.
arXiv:2610.05685 | part | L — precision versus retained entries.
arXiv:2610.03007 | part | L — future-read eviction damage.
arXiv:2612.16389 | part | L — heterogeneous streaming KV coding.
arXiv:2610.19605 | part | L — mixed-precision keys.
OpenReview:yjr2jX41qO | part | L — channel-level precision.
arXiv:2606.08635 | different | L — transfer precision.
arXiv:2610.14754v2 | different | L — state predicts KV eviction.
arXiv:2612.17776 | part | L — joint prefix-cache resource decisions.
arXiv:2610.41508 | different | L — checkpoint placement.
arXiv:2611.26153 | different | L — migration scheduling.
arXiv:2612.06276 | part | L — joint state/KV element accounting.
arXiv:2512.01953 | part | L — weight versus KV memory frontier.
2026.eacl-industry.9 | part | L — same systems frontier.
ACL:2026.eacl-industry.9 | part | L — same systems frontier.
doi:10.18653/v1/2026.eacl-industry.9 | part | L — same systems frontier.
arXiv:2605.18475 | part | L — arbitrary-budget weight allocation.
arXiv:2611.35589 | part | L — sensitivity-based compression rates.
arXiv:2609.33923 | part | L — budget-targeted sensitivity allocation.
arXiv:2608.30564 | part | L — hierarchical weight allocation.
arXiv:2611.28318 | part | L — equal-byte weight selection.
arXiv:1811.08886 | part | L — hardware-constrained precision search.
rStation:kv_cache_pareto_frontier/1 | part | L — selective KV page upgrades.
rStation:kv_cache_pareto_frontier/4 | different | L — sparse reads.
rStation:kv_cache_pareto_frontier/8 | part | L — hybrid memory frontier.
rStation:kv_cache_pareto_frontier/9 | part | L — recurrent crossover cost measurement.
```