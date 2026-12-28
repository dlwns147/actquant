```text
VERDICT: GO — Whether ranking state and KV cuts together by replay damage per byte improves naturally completed correct answers over the best feasible allocation remains unmeasured, size unknown.

The steps are (1) generate complete reference trajectories, (2) replay isolated cuts on identical prefixes, (3) accumulate distributional damage, comparing confidence loss and escape from sampler support, (4) rank both memories by marginal damage per byte, (5) execute cuts only under pressure.

Closest works, full text checked

Kotlar, October 2026, https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“priority = added calibration KL / bytes saved” (Allocating precision under a calibration budget). Already does isolated output-distribution scoring and greedy marginal allocation. Fixed corpus windows, KV alone, offline distortion constraint.

He et al., December 2026, https://arxiv.org/pdf/2612.40477
“SF allocates precision by individual promotion gains, leaving interactions among jointly promoted groups out of the ranking.” (§5.3). Fixed trajectories and output KL. Joint configuration search reduces average KL another 5.82% over this ranking. KV alone.

Shin, November 2026, https://arxiv.org/pdf/2611.38968
“bits should be removed from the KV cache first and the state should keep its bits.” (§8). Already answers the long-context allocation question for its grid. At 512 tokens, KV4/S8 reaches 40% of BF16 storage versus 70% for either memory alone (§6.3). No progressive heterogeneous competition.

Huang et al., October 2026, https://arxiv.org/pdf/2610.39931
“Both stages are solved by global dynamic programming” (§4.2.3). Gradient-weighted state-head risk and delayed writes, frozen assignments without KV competition.

Liu et al., May 2025, https://arxiv.org/pdf/2505.18610
“Once the memory budget is fully utilized, we apply a bit-width shrinking strategy” (§3.1). Same trigger, offline Taylor sensitivity and integer programming for KV alone.

The need is real for hybrid reasoning servers. Shin §8 reports GSM8K falling from 60.0% to 34.5% at eight-bit state without feedback. That establishes exposure, not the proposed allocator’s gain. Its feedback residual must count against total runtime memory.

First measurement: paired held-out natural-end accuracy at identical measured peak bytes, including queues and metadata. Compare against the best feasible joint grid, PM-KVQ plus GGA/PW, Kotlar-style ordinary KL across both memories, and KVSteer-style configuration swaps. Hold trigger and codecs fixed to isolate the new scores. Report cap hits separately. The greedy KL-per-byte principle itself is published.

On-file IDs (listing only unless full text identified above; 2610.06479 and 2610.18642 methods also opened; no failed full-text opens)

2611.38968 | part | joint grid, no progressive ranking
2610.39931 | part | state gradient risk and DP
2505.18610v2 | part | pressure-triggered KV cuts
2505.18610 | part | same progressive method
2610.06479 | part | predictive KL for eviction
2610.18642 | part | gradient-weighted KV allocation
2612.21564 | part | KL-ranked coupled residual widths
2612.29580 | part | identical-prefix stopping-confidence replay
2607.28495 | part | fixed-prefix precision intervention
2610.29378 | part | self-generated replay for distillation
2604.13440 | part | isolated forward-KL sensitivity
2610.00694 | part | shared-prefix distributional decision damage
2609.01587 | part | isolated weight restoration
2609.25916 | part | configuration interactions and local search
2509.12019 | part | distributional weight allocation search
2511.06516 | part | task-conditioned weight precision
2605.18475 | part | teacher-forced weight allocation
2611.35589 | part | Fisher compression allocation
2611.37751 | part | termination-sensitive expert weights
2609.38169 | part | recurrent error propagation and allocation
2608.27513 | part | decay-ranked state precision
2610.36617 | part | state spectral rank allocation
2612.07603 | different | compresses resting state
2611.12127 | part | state rounding and termination
2611.40077 | different | changes forgetting
2610.19605 | part | key pair-norm sensitivity
2502.04420 | part | layerwise KV search
2506.08018 | part | gradient-ranked KV
2501.19392 | part | adaptive KV precision
2512.19206 | part | query-conditioned KV precision
2605.06675 | part | separable rate-distortion allocation
2605.08317 | part | eviction and precision allocation
2608.23599 | part | one-way page demotion
2609.24298 | part | KL-based key bit-rank allocation
2606.24033 | part | rotary key bit allocation
2612.22714 | part | query-weighted score distortion
2608.28911 | part | fractional KV quality frontier
2611.10096 | part | coordinated KV precision
OpenReview:Ha1JYBbjAn | part | per-head precision interactions
OpenReview:yjr2jX41qO | part | channel precision selection
2610.25431 | part | task-scored layer budget search
2509.08315 | part | evolutionary KV allocation
2609.02029 | part | hybrid head residency
2603.08727 | part | online KV action selection
2611.29497 | part | pressure-triggered utility comparison
2612.18060 | part | online KV precision reclaim
2612.14202 | part | mixed-precision KV serving
2609.37988 | part | learned compression choice
2609.07966 | part | predicted within-limit correctness
2610.05685 | part | byte-matched precision versus retention
2610.03007 | part | future deletion damage
2610.11245 | different | read precision, unchanged storage
2609.36526 | part | counterfactual continuation scoring
2606.00206 | part | divergence and reasoning completion
```