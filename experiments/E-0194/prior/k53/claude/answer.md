```
VERDICT: GO. Nobody has measured how much the one per-head queue over both memories, scored against the tokens still expected, gains over the best practice of today. That practice is GGA-cost state widths, per-head gradient-weighted KV widths, and a one-dimensional grid over how the bytes split between the two memories. Size unknown, so measuring it is the first step. The one related number: correcting only the horizon of a state-head Fisher raised RULER-16K from 63.3 to 67.6 (arXiv:2612.12939 Table 3).

Closest works (all full text read as HTML unless marked)
- arXiv:2610.39931 (GGA+PW, 2026-10). §4.2.1 Eq. 6 carries the state gradient backward with G_{t-1}=A_t^T J_t. Eq. 8 sets C_{u,b}=(1/2N)Σ‖G⊙ΔS^(b)‖². This is the "error carried by decay and overwrite over remaining writes" step, in second-order diagonal form. It differs on three steps. The horizon is "the calibration segment", with nothing at runtime. App. B.5 excludes "full-attention KV caches" from the budget. Costs are normalised by the median cost, not per byte.
- arXiv:2611.38968 (Joint KV/state quantization, 2026-11). §4.5: "measuring L on a grid of (b_kv,b_s) pairs and reading off the Pareto frontier". §2: "uniform group quantization within each memory". The errors add almost exactly: 4-bit KV costs ≤0.03 nats, 4-bit state 0.3–1.8 nats. So the split works per memory. It differs in having no per-head scores and no common score.
- arXiv:2605.06675 (RateQuant, 2026-05). §3.2: the weight is E‖∂L/∂K_{l,h,t}‖². Eq. 2 is reverse water-filling. This is the "KV error stays as stored and is read again" step. It covers KV only: dense models, a fixed offline table, and §5 leaves dynamic allocation open.
- arXiv:2612.12939 (Corrected Fisher, 2026-12). Eq. 8 corrects each head's Fisher for memory length against the calibration window (τ_h=1/(1−ᾱ_h)). The KV cache is outside its budget: "we prune only the GDN layers".
- arXiv:2608.27513 (DAMP, 2026-08). Eq. 15: e·(1+Σ_{j≤256}Π a²). That is a decay-retention weight with no gradient, on state channels only.
- arXiv:2609.38169 (STEPQuant). Eq. 7 lifetime times distortion, per head under a budget. "We focus on quantizing persistent recurrent states". The PDF would not open; the HTML did.

Ids from the files
- NeurIPS2026-LCFM-173810 / 2610.15139: part. Allocation per layer; at 32K it is worth no more than dropping the state.
- 2611.38968: part. Joint split, uniform within each memory.
- 2611.35589: part. Fisher knapsack, weights only.
- 2612.12939: part. Horizon-corrected Fisher, state only.
- 2610.39931 (web, not on file): part. Adjoint cost, no KV.
- Ha1JYBbjAn: part. Per-head KV only.
- 2605.08317 RDKV, 2609.24298 KV-COBRA: part. KV-only rate-distortion.
- 2609.25916 CASA, 2607.17568 CoCurve: part. Curvature knapsack for weights or pruning.
- 2610.15709, 2612.28739, 2611.07552, 2610.36617, 2602.04852: different. State codecs or ranks, no shared budget.
- 2608.30386 DASC: part. Decay horizon is a heuristic (seen only in a listing).
- 2609.04098, 2611.01864: different. Error mechanism only.
- 2603.08727 ARKV, 2609.02029 HeadWiseKV, 2612.21564 LoopDelta: different. KV only, or state left native.
- 1901.06588: different. Accumulation without decay.

Is the need real? Yes. Hybrid serving with a hard memory cap meets it. Today people keep the state at bf16/fp32 or use GGA/STEP on the state alone, run KV at K4/FP8, and pick the split by grid (2611.38968). No paper I opened allocates per head across both memories.

Baseline a plan must beat at matched packed peak: GGA(+PW) state widths, plus RateQuant-style per-head KV widths, plus the best point of a 1-D (b_kv,b_s) grid. Add one offline variant with the horizon corrected per 2612.12939. Because the errors add, a separable grid may already reach the single-multiplier optimum. The new queue has to win on the runtime-horizon step or the head-level step, not on the absence of an exchange rate.

Seen only in a search listing: GateSight, PrefixChain, the attribution of GGA to Huang et al.
```
