```text
VERDICT: GO — Whether jointly calibrated state/KV price changes improve naturally completed correct answers over direct schedule search at equal peak memory remains open, size unknown.

Steps
1. Perturb grouped precision prices in both directions.
2. Replay induced schedules and measure next-token divergence.
3. Combine consistently beneficial directions and validate jointly on unseen texts.
4. Apply the calibrated priorities as shared memory fills.

Closest works, full texts opened

KVSteer, Dec 2026, §4, Appendix E, Table 13
https://arxiv.org/pdf/2612.40477
“KVSteer therefore measures the functional response of the complete swap relative to the current center.”
Shares 2–3. Paired comparisons, certified stopping and held-out evaluation already exist. Static Q4/Q8 KV swaps. Held-out regret falls from 0.03034 to 0.02458.

Joint KV-Cache and Recurrent-State Quantization, Nov 2026, §§5–6
https://arxiv.org/pdf/2611.38968
“measuring L on a grid of (bkv,bs) pairs and reading off the Pareto frontier of memory against loss”
Shares both memories and empirical selection. Uniform precision pairs at given lengths.

GGA+PW, Oct 2026, §§3–4, Appendix C
https://arxiv.org/pdf/2610.39931
“hold subsequent token inputs fixed, and measure the KL divergence between subsequent output distributions and the unquantized reference.”
Shares 2 diagnostically. Gradient-weighted dynamic programming determines state widths.

PM-KVQ, Jul 2026 revision, §3.1
https://arxiv.org/pdf/2505.18610
“gradually decreasing them in the order of 16, 8, 4, and 2 bits.”
Shares 4 for KV alone.

Augmented Random Search, Mar 2018, Algorithm 2
https://arxiv.org/pdf/1803.07055
“These versions of ARS can drop perturbation directions that yield the least improvement of the reward.”
Already supplies 1–3’s paired perturbation and aggregation principle for control policies.

Need and comparator
Hybrid serving is a real need. Joint quantization §6 reports Qwen3.5-4B S8 near-lossless NLL yet GSM8K accuracy falling from 60% to 34.5%. First compare against KVSteer adapted to complete feasible joint schedules, equal replay compute and measured peak bytes, alongside N/G/S. Report paired completion accuracy and divergence on locked items.

Settings
Weights — GGA §5.1 uses BF16. W4 interaction unknown.
Items — Joint §5 samples 200 fixed GSM8K problems without completion filtering. Selection effect unknown.
Sampling inherited — GGA §5.1 matches 1/.95/20. Engine unverified.
Cap/metric — GGA permits 100K tokens and repetition stops. Effect unknown.
Exact window — PM §2 additionally protects token one. Effect unknown.
KV codec — KIVI Table 5, https://arxiv.org/pdf/2402.02750, GSM8K 20.77→17.29 for groups 32→128.
State/G — GGA Tables 1,7 retains 32 FP16 heads, @4+PW costs 5.784 bits/value, scores 69.83 versus 50.92 without PW.
Inherited clip/.05 — provenance and effect unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 §5, κ=2 shortens held-out MATH-500 thinking 11.7–18.6%.
N — PM Table 4, equivalent versus direct shrinking 38.33 versus 12.08. Port effect unknown.
S — Joint §6 KV4/S6 feedback raises .100→.555, costs 16 extra state bits. Recalibrate with PW.

IDs — part/different indicate the deciding step. † listing only. No closest PDF failed.

arXiv:2609.02029 | part | 3 sequential KV residency calibration †
arXiv:2610.15629 | part | 2 separate distortion prediction †
arXiv:2610.11245 | part | 4 adaptive reads, fixed storage †
arXiv:2607.28495 | part | 2 fixed-prefix replay †
arXiv:2612.21564 | part | 2–3 coupled residual KV allocation †
arXiv:2509.08315 | part | 1–3 evolutionary grouped eviction †
arXiv:2611.07552 | part | 3 recurrent rank allocation †
rStation:kv_cache_pareto_frontier/1 | part | 4 page upgrades †
arXiv:2610.19605 | part | 3 key-channel salience †
arXiv:2609.07966 | part | 3 admission-time configuration selection †
OpenReview:b6qQmQ2F13 | different | 4 weights versus reasoning budget †
arXiv:2611.28318 | part | 2–3 equal-byte weight search †
arXiv:2610.25431 | part | 1–3 evolutionary retention search †
arXiv:2510.01290 | part | 4 thought-dependent KV precision †
arXiv:2505.18610v2 | part | 4 progressive KV cuts
arXiv:2502.04420 | part | 2–3 layerwise KV search †
arXiv:2609.37988 | part | 3 trained precision selector †
arXiv:2611.38968 | part | 2–3 joint fixed grid
arXiv:2512.01953 | part | 3 static weight/KV frontier †
HF:Jakevin/kev-d3-paper-v9.1 | part | 2–3 measured weight allocation †
OpenReview:yjr2jX41qO | part | 3 channel precision allocation †
arXiv:2611.35589 | part | 3 Fisher allocation †
arXiv:2603.08727 | part | 4 online KV management †
arXiv:2609.30950 | part | 2 state distortion proxy †
arXiv:2609.01587 | part | 2 isolated layer restoration †
arXiv:2608.28911 | part | 3 semantic KV precision †
arXiv:2607.23047 | part | 2 upstream-plan averaging †
arXiv:2609.33923 | part | 2 random weight sensitivity probe †
arXiv:2611.07217 | part | 3 weight tile allocation †
2026.eacl-industry.9 | part | 3 static systems frontier †
arXiv:2402.02750 | different | 4 fixed codec
arXiv:2611.37751 | part | 3 termination-sensitive weights †
doi:10.18653/v1/2026.eacl-industry.9 | part | 3 static frontier †
arXiv:1811.08886 | part | 1–3 learned precision policy †
OpenReview:34VlQmtqkM | part | 2 composable marginal scores †
arXiv:2602.22268 | part | 3 joint weight/rank search †
arXiv:2612.12939 | part | 2 length-adjusted Fisher †
2026.findings-acl.201 | part | 3 KV eviction/precision search †
arXiv:2606.08635 | part | 4 transfer precision †
arXiv:2605.18475 | part | 3 reconstruction allocation †
arXiv:2510.08525 | part | 3 rollout-trained retention †
ACL:2026.findings-acl.201 | part | 3 KV-only search †
arXiv:2612.18060 | part | 4 physical KV reclamation †
arXiv:2611.23388 | part | 2–3 whole-model KL recipe search †
arXiv:2610.36617 | part | 3 recurrent rank allocation †
arXiv:2609.24298 | part | 3 joint key bits/rank †
arXiv:2612.07603 | different | 4 idle-state compression †
OpenReview:Ha1JYBbjAn | part | 2 interacting KV precision effects †
arXiv:2612.22714 | part | 3 query-weighted precision †
arXiv:2608.30564 | part | 2–3 global candidate evaluation †
arXiv:2611.10096 | part | 4 coordinated agent KV precision
arXiv:2611.40077 | different | changes forgetting
arXiv:2509.12019 | part | 2–3 divergence-based weight search †
ACL:2026.eacl-industry.9 | part | 3 systems frontier †
arXiv:2608.27513 | part | 3 decay-based recurrent precision †
arXiv:2609.25916 | part | 2–3 cross-layer loss search †
acl:2026.findings-acl.201 | part | 3 KV-only search †
arXiv:2610.06479 | part | 2 future-logit KL eviction †
arXiv:2506.08018 | part | 3 gradient-based KV precision †
arXiv:2512.19206 | part | 3 query-conditioned KV precision †
arXiv:2609.38169 | part | 2 recurrent readout sensitivity †
arXiv:2610.39931 | part | 2 diagnostic KL, 3 state DP
arXiv:2410.14649 | part | 2–3 evolutionary KL search
arXiv:2605.08317 | part | 3 rate-distortion KV allocation †
arXiv:2505.18610 | part | 4 progressive KV cuts
arXiv:2610.18642 | part | 3 static profiled KV allocation
arXiv:2605.06675 | part | 3 separable rate allocation †
arXiv:2609.34866 | part | 2–3 role-adjusted sensitivity †
arXiv:2610.05685 | part | 3 precision/count tradeoff †
arXiv:2608.04074 | part | 3 query-covariance allocation †
arXiv:2607.00908 | part | 3 task-sensitive weight allocation †
arXiv:2606.24033 | part | 3 RoPE-based allocation †
arXiv:2607.17568 | part | 2 cross-module interaction proxy †
arXiv:2612.14202 | part | 4 mixed-precision KV execution †
arXiv:2610.27393 | part | 2 exact intervention calibration †
```