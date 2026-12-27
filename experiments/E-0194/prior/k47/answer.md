# Codex: GO
```text
VERDICT: GO — Whether exchanging individual recurrent-head and KV precision cuts during decoding beats separately optimized allocations at equal peak memory remains unmeasured. Size unknown.

The proposed steps
1. Measure how actual rounding perturbations affect later predictions, separately for recurrent heads and attention-layer keys and values.
2. Take root-mean-square effects and calibrate the two memory types separately.
3. Rank individual precision reductions across both memories and execute them as the cache grows under one cap.

Closest full texts

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), 2026-11, §4. “We answer it by measuring L on a grid of (bkv,bs) pairs”. Already solves the shared-budget question at uniform widths. Figure 4 reports Qwen3.5-4B KV4/S8 at 40% of BF16 storage with +0.003 nats at 512 tokens. No individual cut schedule.

[GGA+PW](https://arxiv.org/pdf/2610.39931), 2026-10, §4, Eq. 8–11. “deployment directly uses the frozen pivot set and bit-width table”. Squared downstream gradient-weighted writeback errors already determine global recurrent-head allocation. No competing KV cuts.

[RateQuant](https://arxiv.org/pdf/2605.06675), 2026-05, p.4. “We estimate per-head importance via squared gradient norms of the KV projection outputs.” Fits codec distortion and optimizes K/V separately. Table 33 gives KIVI 3.32/2.68 at three average bits. Static, cache-only.

[MultiAlloc](https://arxiv.org/pdf/2610.18642), 2026-10, p.4. “static policy is directly applied during online inference without additional allocation search.” Combines layer and token precision demands under one KV budget. No recurrent competition.

[Downshift](https://arxiv.org/pdf/2612.18060), 2026-12, §5.2, Figure 11. “the profiled order adds 37–79% less divergence on top of the INT4 cache than random orders.” Already executes sensitivity-ordered precision cuts under runtime pressure. KV only.

Need and decisive comparison

Hybrid serving operators face a real trade-off, especially near the state/cache size crossover. At 32K, the joint study finds cutting state from 16 to six bits saves only about 5% with KV4. Existing practice therefore favors protecting state at long context.

Compare against the best static joint frontier and GGA+PW combined with RateQuant or MultiAlloc and Downshift-style demotion. Charge packed peak bytes, residuals and transition workspace. Measure free-running accuracy and latency across crossover lengths. Ablate squared versus root scoring and separate calibration. A square root alone preserves individual score ordering, so demonstrate changed marginal decisions and actual gains.

IDs (listing only unless marked full text)

arXiv:2611.38968 | part | full text, shared grid, uniform widths
arXiv:2610.39931 | part | full text, frozen recurrent-head allocation
arXiv:2605.06675 | part | full text, calibrated KV distortion allocation
arXiv:2610.18642 | part | full text, static multigranularity KV allocation
arXiv:2612.18060 | part | full text, online profiled KV demotion
arXiv:2609.38169 | part | propagated recurrent readout error
arXiv:2609.30950 | part | recurrent error Gramian
arXiv:2608.27513 | part | decay-based recurrent precision
arXiv:2611.07552 | part | heterogeneous recurrent ranks
arXiv:2610.36617 | part | spectral state rank allocation
arXiv:2612.12939 | part | horizon-corrected recurrent Fisher pruning
arXiv:2611.01864 | part | correlated rounding errors across time
arXiv:2610.15139 | part | recurrent scale feedback
NeurIPS2026-LCFM-173810 | part | recurrent scale feedback
NeurIPS2026:173810 | part | recurrent scale feedback
arXiv:2610.15709 | different | write preservation rather than allocation
arXiv:2612.23920 | part | later KV-mediated prediction effects
arXiv:2610.14754v2 | different | recurrent signals guide KV eviction
arXiv:2603.08727 | part | online KV demotion and eviction
arXiv:2505.18610v2 | part | progressive KV precision allocation
arXiv:2505.18610 | part | progressive KV precision allocation
arXiv:2502.04420 | part | layer-specific K/V precision search
arXiv:2506.08018 | part | gradient-ranked KV layers
OpenReview:Ha1JYBbjAn | part | per-head K/V precision interactions
arXiv:2608.23599 | part | distortion-driven one-way KV demotions
arXiv:2605.08317 | part | rate-distortion KV allocation
arXiv:2609.24298 | part | KL-driven key bit/rank allocation
arXiv:2606.24033 | part | separable key distortion allocation
arXiv:2612.21564 | part | coupled residual cache bit allocation
arXiv:2610.06479 | part | future-logit KL for eviction
arXiv:2611.29497 | part | online cache action selection
arXiv:2609.37988 | part | learned context-specific precision
arXiv:2609.02029 | part | hybrid per-head cache residency
arXiv:2609.07966 | part | whole-policy budget selection
arXiv:2610.25431 | part | layer cache budget search
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2612.14202 | part | mixed KV policy execution
arXiv:2612.22714 | part | query-weighted key distortion
arXiv:2610.19605 | part | key channel precision
arXiv:2512.19206 | part | query-aware KV precision
OpenReview:yjr2jX41qO | part | sensitive-channel precision
arXiv:2608.28911 | part | semantic KV precision
arXiv:2612.16389 | part | streaming KV dimension selection
arXiv:2606.08635 | different | transfer precision
arXiv:2610.11245 | different | read precision, retained storage unchanged
arXiv:2611.28171 | different | selective precision reads
2026.findings-acl.201 | part | offline KV eviction/precision search
ACL:2026.findings-acl.201 | part | same offline search
acl:2026.findings-acl.201 | part | same offline search
ACL:2026.findings-acl.1314 | part | asymmetric K/V precision
arXiv:2611.35589 | part | Fisher-weighted distortion knapsack for weights
arXiv:2609.33923 | part | perturbation-based mixed precision
arXiv:2605.18475 | part | arbitrary-budget module allocation
arXiv:2609.25916 | part | limitations of scalar allocation costs
OpenReview:34VlQmtqkM | part | composing local perturbation effects
arXiv:2608.30564 | part | local candidates and global allocation
arXiv:2512.01953 | different | static systems frontier
2026.eacl-industry.9 | different | static systems frontier
doi:10.18653/v1/2026.eacl-industry.9 | different | static systems frontier
ACL:2026.eacl-industry.9 | different | static systems frontier
arXiv:2510.10964 | different | whole-strategy memory comparison
OpenReview:b6qQmQ2F13 | different | whole-strategy memory comparison
rStation:kv_cache_pareto_frontier/1 | part | hybrid KV page upgrades

All five selected full texts opened. No selected full-text access failures.
```

# Claude: GO
```
VERDICT: GO — no published work sets per-head recurrent-state and per-layer KV precision cuts during generation under one shared memory cap. Every allocator I opened is fixed offline, covers only the state, or uses one uniform width per memory. The loss against the best static plan at equal packed peak has not been measured (size unknown), so measuring it comes first.

Closest works (full text read via arXiv HTML; PDFs would not open):
- arXiv:2610.39931 GGA+PW (2026-10). §4.2.2 Eq. 8: C = (1/2N)Σ‖G^wb ⊙ ΔS^(b)‖²_F, "weighting squared candidate quantization residuals coordinatewise with squared gradients". Shares the gradient-weighted squared effect per head and bit width. Differs at three steps: App. B.5 leaves "full-attention KV caches" out of the budget; the bit table is fixed offline; there is no square root and no state/KV scale factors. Table 1, 4B: GGA@44+PW 69.83 vs STEP 63.67.
- arXiv:2611.38968 Joint KV/state quantization (2026-11). Shares one memory budget for KV and state. §2: "uniform group quantization within each memory and leave … intra-memory schemes to future work." Bit widths are constant per run (Alg. 1); §7.1 finds a small super-additive interaction; §8 says "bits should be removed from the KV cache first." Differs: no per-head choice, no schedule.
- arXiv:2609.38169 STEPQuant (2026-09). Allocates per head by lifetime-weighted reconstruction error (Eq. 7–8). No gradient; allocation fixed (§3.2); KV not in the budget.
- arXiv:2608.27513 DAMP (2026-08). Per-head channel choice by decay-weighted error (Eq. 15); "remain fixed throughout inference"; budget is state-only.
- arXiv:2608.30386 dasc (2026-08). Keeps or drops whole heads by decay horizon; "KV allocation remains separate" (§4.4).
- Seen only in a listing: LeapQuant 2609.38166.

Ids from the files:
- 2610.39931: part (score same; joint cap and schedule differ)
- 2611.38968: part (shared budget; static and uniform)
- 2610.15139 / NeurIPS-173810: part (learned per-layer allocation collapses; questions whether allocation pays)
- 2505.18610 PM-KVQ: part (progressive demotion during decode; KV only)
- 2608.23599 Geodesia-KV: part (one-way page demotion; KV only, no gradient)
- 2612.18060 Downshift: part (runtime KV precision; no state)
- 2603.08727 ARKV: part (online demotion under a cap; KV only)
- 2502.04420 KVTuner, 2506.08018 KVmix: part (layer KV sensitivity; static)
- 2611.35589: part (Fisher knapsack for weights)
- 2611.07552 SPARE, 2612.28739 FastRebase: part (per-head state rank; static, state-only)
- 2612.07603: different (whole-state precision tiers)
- 2609.15545, 2612.23920: different (mechanism studies)

Is the need real: yes. Serving hybrids holds KV and state in one pool. In a long generation the KV keeps growing while the state stays fixed (2611.38968 §3.3: the KV becomes the larger memory beyond 768 tokens on 4B). Today people choose one static setting (KV4 + S6/S8 with error feedback) or GGA+PW for the state with the KV left alone. Neither re-plans as the KV grows.

Risks:
- If errors are close to additive (2611.38968 §7.1), "cut KV first, then GGA-ranked state heads" may already capture most of the gain.
- 2610.15139 found allocation worth little at matched rate.

Strongest comparator: GGA+PW (Eq. 8 table plus pure-write window) for the state, combined with uniform KV4 and the §8 cut-KV-first rule, under the same measured packed peak. Add a static joint GGA-plus-KV knapsack as a second baseline.
```

Sources:
- [arXiv:2610.39931 GGA+PW](https://arxiv.org/html/2610.39931)
- [arXiv:2611.38968 Joint KV/state](https://arxiv.org/html/2611.38968)
- [arXiv:2609.38169 STEPQuant](https://arxiv.org/html/2609.38169)
- [arXiv:2608.27513 DAMP](https://arxiv.org/html/2608.27513)
- [arXiv:2608.30386 dasc](https://arxiv.org/html/2608.30386)
- [LeapQuant (listing only)](https://arxiv.org/pdf/2609.38166)

