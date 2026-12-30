# Codex: GO
```text
VERDICT: GO — Whether separately learning the delayed effects of state and KV precision cuts improves schedule selection and naturally completed correct answers under a shared cap remains unmeasured; size unknown.

The proposed sequence
1. Replay feasible joint precision schedules as memory fills.
2. Measure reference-relative prediction divergence over successive token blocks.
3. Fit separate lag-response curves for state and KV cuts.
4. Refit after evaluating candidates and use predictions to guide further search.

Closest full texts

Joint KV-Cache and Recurrent-State Quantization, Nov 2026
https://arxiv.org/html/2611.38968
§4.5, Eq.14 — “measuring ... on a grid of ... pairs and reading off the Pareto frontier of memory against loss”. Shares the joint budget. Static widths. §6 finds interaction around 3% of joint loss at small scale, vanishing at 9B. This supports testing separability but leaves temporal effects unresolved.

GGA+PW, Oct 2026
https://arxiv.org/html/2610.39931
Appendix C.2, Eq.30 — “mean predictive distribution divergence over the subsequent 256 steps”. Nearly identical replay diagnostic after one head intervention. Appendix B — “both the window length and the bit width of every head are frozen.” Allocation uses gradients, without fitting intervention histories.

STEPQuant, Sep 2026
https://arxiv.org/html/2609.38169
§3.2 — “The pivot selection and bit allocation are determined during offline calibration and fixed across requests.” Models error persistence analytically for recurrent states.

PM-KVQ, Jul 2026 revision
https://arxiv.org/html/2505.18610v2
§3.1 — “gradually decreasing them in the order of 16, 8, 4, and 2 bits.” Shares budget-triggered precision reduction. KV alone, predetermined progression.

MOSAIC, Oct 2026
https://arxiv.org/html/2610.25431
§3 — “an MLP classifier ... is trained to separate the rank-1 configurations from the rest”. Refits after evaluations and proposes candidates through differential evolution. Searches layer eviction budgets without temporal damage curves.

Need and decisive comparison

Hybrid reasoning deployments face a real allocation problem. Joint Quantization §6 reports Qwen3.5-4B GSM8K falling from 60.0% to 34.5% with INT8 state despite only 0.004 extra NLL. Divergence alone may misrank schedules.

Compare against progressive KV plus GGA+PW with an optimized static budget split, and equally funded MOSAIC-style search over identical schedules. GGA Table 7 reports 69.83 versus STEP+PW 63.67 at nearly identical storage.

First measure held-out ranking regret and paired natural-end accuracy at measured peak bytes, against direct search, age-independent and shared-curve predictors. Charge feedback storage. Existing results establish neither the proposed gain nor its sign.

ID audit — full texts above; remaining entries listing/notes only. All five selected texts opened.

arXiv:2611.38968 | part | joint static allocation
arXiv:2610.39931 | part | single-cut replay and future-sensitive allocation
arXiv:2609.38169 | part | recurrent error lifetime
arXiv:2505.18610v2 | part | progressive KV cuts
arXiv:2505.18610 | part | original progressive KV method
arXiv:2610.25431 | part | iterative learned allocation search
OpenReview:34VlQmtqkM | part | composes compression effects without temporal schedules
arXiv:2609.07966 | part | learned whole-prompt configuration ranking
arXiv:2601.07891 | part | learned eviction score
arXiv:2610.15139 | part | recurrent error feedback dynamics
OpenReview:b47jrUdTcU | part | temporal hybrid KV compression
arXiv:2609.02029 | part | hybrid KV residency allocation
arXiv:2612.29580 | part | fixed-prefix replay and head protection
arXiv:2512.01953 | part | static model/cache frontier
arXiv:2612.23920 | different | causal memory transfer without allocation
arXiv:2608.30310 | different | prefix reconstruction replay
arXiv:2609.36654 | different | curvature replay for weight quantization
arXiv:2612.21548 | different | memory roles rather than schedule optimization
arXiv:2610.00694 | part | divergence-to-decision relationship
arXiv:2609.37988 | part | learned context-dependent KV choices
arXiv:2603.08727 | part | constrained adaptive KV management
arXiv:2611.29497 | part | online KV compression utility
arXiv:2610.14754v2 | part | recurrent signals guide eviction
arXiv:2610.14754 | part | recurrent signals guide eviction
arXiv:2510.01290 | part | thought-dependent KV compression
arXiv:2611.01864 | part | temporal state-error interaction
arXiv:2611.35589 | part | analytic compression allocation
arXiv:2612.21564 | part | KL-based residual-code allocation
arXiv:2607.28495 | part | cache intervention replay
arXiv:2610.19605 | part | long-output key precision allocation
arXiv:2607.23047 | part | sampled configuration sensitivity
arXiv:2509.12019 | part | iterative divergence-based weight search
arXiv:2502.04420 | part | offline mixed-precision KV search
arXiv:2501.19392 | part | adaptive KV quantization
arXiv:2612.18060 | part | pressure-triggered KV precision changes
arXiv:1811.08886 | part | learned mixed-precision policy
arXiv:2605.23200 | part | adaptive reasoning-cache allocation
arXiv:2609.24298 | part | calibrated KV bit/rank allocation
arXiv:2607.16184 | part | runtime weight/cache exchange
arXiv:2611.28318 | part | equal-byte evolutionary selection
arXiv:2612.22714 | part | query-weighted KV distortion
arXiv:2609.30950 | part | propagated recurrent readout distortion
arXiv:2605.18475 | part | global mixed-precision allocation
arXiv:2608.30386 | part | decay-aware checkpoint compression
arXiv:2608.05326 | part | reversible KV precision decisions
arXiv:2611.10096 | part | coordinated KV precision
arXiv:2611.40077 | different | changes forgetting directly
arXiv:2410.14649 | part | evolutionary compression search
arXiv:2610.18642 | part | additive sensitivity-based KV allocation
arXiv:2605.08317 | part | joint KV eviction/quantization
arXiv:2506.08018 | part | gradient-based KV allocation
OpenReview:Ha1JYBbjAn | part | head interactions and scale timing
arXiv:2610.29545 | part | recurrent rounding schedule
arXiv:2610.05685 | part | decode-time precision/count trade-off
arXiv:2512.19206 | part | query-aware KV allocation
arXiv:2608.27513 | part | decay-weighted state precision
arXiv:2606.03458 | part | KV error accumulation
arXiv:2605.06675 | part | separable rate-distortion allocation
arXiv:2612.14202 | part | dynamic KV policy execution
arXiv:2609.36526 | part | counterfactual continuation evaluation
arXiv:2509.08315 | part | evolutionary KV allocation
arXiv:2611.23388 | part | closed-loop quantization design
arXiv:2608.30564 | part | global candidate ranking
arXiv:2604.13440 | part | reference KL sensitivity
arXiv:2610.06479 | part | future-logit divergence for eviction
arXiv:2607.17568 | part | composition of intervention responses
arXiv:2105.08195 | part | sequential surrogate-guided acquisition
arXiv:2611.26153 | different | migration scheduling
github:tomalmog/carrykernel | different | recurrent residual correction

Additional web listing
arXiv:2612.40477 | part | configuration-dependent KV allocation using functional loss
```

# Claude: GO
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

