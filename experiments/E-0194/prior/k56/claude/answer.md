```
VERDICT: GO
What remains: no one ranks heads by the full byte change (bytes freed now minus the KV of extra generated tokens) under an accuracy constraint. Inflation is large and measured: quantization-only ThinKV runs up to 5.1× longer, which "negates most of the compression gains" (arXiv:2510.01290 §6.3, Fig.10d). A 6-bit uniform state hits a 4,096 cap in 99.5% vs 48.5% of runs (2611.38968 §6.6). How much a length-aware head ranking saves over a distortion-ranked one at an equal cap is size unknown; that is the first measurement.

Closest works:
- STEPQuant arxiv.org/abs/2609.38169 (2026-09, v2 HTML opened). Shares per-head state bits under a budget. §3.2 Eq.8 minimizes Σ L_u·d_u(b_u), lifetime-weighted distortion, under an average-bit constraint. Length is only an outcome: "maintains output lengths close to those of the FP32-state model" (§5.4). Differs at the decision step: no bytes, no KV, no length term.
- ThinKV arxiv.org/abs/2510.01290 (2025-10, HTML opened to about 100K chars). §2: footprint ∝ (I + b·L_gen); "aggressive quantization inflates L_gen, eroding memory savings." At runtime it uses a fixed eviction budget k. L_gen never enters its precision choice.
- Joint KV/state quantization arxiv.org/abs/2611.38968 (2026-11, HTML opened). Grid search over the KV/state split at fixed T=512. "the loss is held at its 512-token value" (§4.4). Widths are uniform, and per-head mixed precision is left to future work (§7.2).
- MetaKV arxiv.org/abs/2609.07966 (2026-09, HTML opened). Picks one whole configuration per prompt from predicted peak KV and correctness (§2.3). It never says whether peak includes decoded tokens. Not per head.

Ids from files:
2604.12374 part (length inflation seen; no allocation) | 2611.12127 part (state RTN → ×1.265 length; no ranking) | 2612.29580 part (fp32 on slowest heads removes 88% of budget hits; heads chosen by decay, not bytes) | 2611.38968 part (split at fixed T) | 2510.01290 part (formula has L_gen; decision does not) | 2608.04771 part (length +38.8%; memory-time net left open) | 2609.07966 part (whole-config choice) | 2611.37751 part (termination experts pinned, then knapsack; weights only) | 2510.10964 part (memory accounting at the reasoning-strategy level, not per head) | 2612.07603 part (state precision vs MATH; no allocation) | 2606.25519 different (measures inflation) | 2607.16892, 2603.10335, 2607.05316 different (length prediction, not precision) | 2606.00206, 2612.12635, 2612.12491, 2605.05561 different (decode-time length control) | 2611.07552, 2612.28739, 2609.02029, 2610.25431, 2603.08727, 2610.05685 different (allocation without a length term).

Is the need real: yes, by what I opened. Serving a hybrid under a fixed memory cap pays for inflated traces in KV bytes. Today people protect heads by distortion or lifetime (STEPQuant), by decay (2612.29580), or keep the state at high precision (Nemotron uses SR FP16, snippet only). Inflation is then just reported.

Strongest baseline to beat: STEPQuant's lifetime-aware allocation with FP16 pivots, at equal measured peak bytes with the KV of real generated tokens counted. Add a uniform-width-plus-error-feedback arm (2611.38968).

Risk: per-trace length is chaotic under small perturbations. Per-head Δlength must first be shown to stand above batch-to-batch noise.

Seen only in a listing or snippet: AdaKVQ (NeurIPS 2026 poster abstract: "accuracy drop is accompanied by increased generation length"), 2612.29580 (abstract only), RTAQ (abstract only), Nemotron. The STEPQuant PDF would not parse; I read the HTML instead.
```
