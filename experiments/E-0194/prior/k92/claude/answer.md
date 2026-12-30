I checked the local notes and five full texts. No one fits an age-weighted predictor to measured divergence or uses one to rank precision schedules that change during generation, so the verdict is GO. How much accuracy that would gain is unmeasured.

```
VERDICT: GO — no published work fits a per-memory, age-weighted predictor of divergence to measured schedule replays and uses it to rank joint state/KV schedules that change during generation. Rivals choose by calibration proxy (PM-KVQ, STEPQuant), analytic decay (2609.30950) or a measured static grid (2611.38968). The accuracy this loses at a fixed cap is unmeasured (size unknown); measuring it is the first step.

Closest works (full text via arXiv HTML; the PDFs would not parse):
- STEPQuant, arxiv.org/abs/2609.38169 (2026-09). §3.1 Eq.7: "Lu = Σ_{j=0}^{H-1} exp(2jℓu)", i.e. "squared error decays by approximately exp(2jℓu)". §3.2: allocation "determined during offline calibration and fixed across requests". Shares the age weighting (state only). Differs: analytic not fitted, no KV, static widths.
- Low-Bit Recurrent States, arxiv.org/abs/2609.30950 (2026-09). Eq.2: Γᵢ is "a diagonal entry of the expected observability Gramian"; §2: "Proposition 1 is therefore a decoding heuristic". Shares the lag-summed weight. Differs: no fitting, no KV, no schedule.
- Joint KV/State Quantization, arxiv.org/abs/2611.38968 (2026-11). §4.2: KV errors "independent across tokens"; state errors damped with half-life ln.5/ln ᾱ. Widths are picked by "measuring ℒ on a grid… rather than by solving". Layer-damage vs half-life Spearman is −0.08 (0.8B) and +0.13 (4B), not significant, so analytic decay does not rank layers. Differs: fixed widths, no predictor.
- PM-KVQ, arxiv.org/abs/2505.18610 (2025-05). §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy". The sensitivity is static first-order Taylor; no age term, KV only.

Ids from the files:
2609.38169 part (step: analytic and static, not fitted to replays)
2609.30950 part (same)
2608.27513 DAMP part (decay-weighted, static; notes only)
2611.38968 part (grid, fixed widths)
2505.18610 / v2 PM-KVQ part (the schedule exists; no age-weighted fitted predictor)
2610.39931 GGA+PW part (static DP on state; notes only)
2610.18642 MultiAlloc different (additive surrogate, static KV)
2610.25431 MOSAIC part (learned predictor proposes configs; eviction, static)
2509.08315 EvolKV different (search, static)
2609.07966 MetaKV part (predictor at admission, no reselection during generation)
OpenReview:34VlQmtqkM different (composes block accuracies, no time)
2611.29497, 2603.08727, 2609.33536 different (online demotion heuristics, no fitted predictor)
2610.15139, 2611.01864, 2609.04098, 2608.30386, chao-dyn/9606014 different (error-growth theory, no allocator)

Need: real. vLLM/SGLang users with a fixed HBM cap and long outputs. Today they use FP8 KV, a fixed state width or PM-KVQ-style progressive KV demotion.

Strongest comparison: the user's GGA+PW static DP plus a PM-KVQ schedule on the same budget. Also STEPQuant lifetime weighting (Eq.8) as the analytic, unfitted version of the same predictor.

Settings that published work sets otherwise or shows to matter:
- Error feedback (S arm leaves it out): 2611.38968 shows GSM8K 4B, 8-bit state .345 → .600 with EF; S's grid losses were measured without PW. Inherited.
- PM-KVQ widths: paper ladder 16>8>4>2 vs our 4>3>2. Its App. C.3 says it "occupies more memory than KIVI before" the final width, so the trigger point matters. Inherited from the user.
- Calibration: STEPQuant uses 32×2048 WikiText-2 segments, PM-KVQ a calibration set; ours uses dev items. Our choice.
- Exact window, KIVI g128 and Hadamard KV code: inherited. The PM-KVQ first-token exact is not applied.
- Other settings (W4 AWQ, items, cap ledger, sampling still OPEN, metric): no published work sets them otherwise.
Seen only in a listing: DAMP, GGA+PW, MOSAIC, MetaKV (notes). Would not open: PDFs of 2609.38169 and 2609.30950 (HTML used); the 2609.38169 HTML past 100k characters was not read.
```

Sources:
- [STEPQuant 2609.38169](https://arxiv.org/html/2609.38169)
- [Low-Bit Recurrent States 2609.30950](https://arxiv.org/html/2609.30950)
- [Joint KV/State 2611.38968](https://arxiv.org/html/2611.38968)
- [PM-KVQ 2505.18610](https://arxiv.org/html/2505.18610)
- [KVarN 2606.03458](https://arxiv.org/pdf/2606.03458)
- [HeadQ 2605.03562](https://arxiv.org/pdf/2605.03562)
