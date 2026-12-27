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
