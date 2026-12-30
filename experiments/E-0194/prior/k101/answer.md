# Codex: GO
```text
VERDICT: GO — Whether pricing accumulated read errors buys more correct, naturally completed answers than direct single-head KL pricing or separate state and KV allocation at equal peak memory remains unmeasured; size unknown.

The proposed steps
1. Replay each candidate codec recursively and collect stored-minus-exact head reads.
2. Inject independently signed errors at two Gauss–Legendre points and integrate their inner products with output-KL gradients.
3. Price each precision reduction by incremental damage per byte freed.
4. As generation grows, demote recurrent and KV heads from one queue under a fixed cap.

Closest published work

Kotlar, October 2026, community article
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget
“priority = added calibration KL / bytes saved” (Allocating precision). Step 3 already exists. Measures isolated KV interventions directly and fixes the resulting plan. Held-out KL 0.001528 at 2.71× compression.

GGA+PW, October 2026
https://arxiv.org/html/2610.39931v1
“Both stages are solved by global dynamic programming” (§4.2.3). Equations 7–8 weight isolated state snapshot residuals by squared writeback gradients. Appendix C.1 intervenes once. No recursive read pricing or KV competition.

Joint KV/state quantization, November 2026
https://arxiv.org/html/2611.38968v1
“the state should be the last memory to lose bits at long context, and the KV cache the first” (§6.3). Answers the broad allocation question through uniform grids, leaving individual exchanges open.

Xiang et al., March 2026
https://arxiv.org/html/2603.17809v1
“we instead explain the output gap between the full-precision model and the quantized model” (§3.3, Eq. 3). Integrates quantization differences to weight token reconstruction during scale optimization.

EAP-IG, March 2024
https://arxiv.org/html/2403.17806v1
“EAP-IG uses blended inputs, for which the gradient is non-zero” (§3, Eq. 3). Already combines activation differences, integrated gradients and KL for circuit discovery.

File IDs — part means a shared step. * indicates project listing or notes only.

2611.38968 | part | 1,4 uniform joint grid
2610.39931 | part | 1–3 snapshot gradients and state DP
2609.30950* | part | 1 propagated readout distortion
2609.38169 | part | 1,3 lifetime-weighted state error
2608.27513* | part | 3 decay-based state widths
2611.01864* | part | 1 accumulated rounding errors
2612.12939* | part | 2 memory-adjusted Fisher pruning
2612.28739* | part | 3 fixed head ranks
2610.36617* | part | 3 spectral state allocation
2610.15709* | different | 1 changes write codec
2609.38166* | different | 1 delays requantization
2610.15139* | part | 1 recursive scale feedback
2609.04490* | part | 1 writeback damage
2612.18060* | part | 4 request-level pressure demotion
2505.18610 | part | 3–4 progressive KV block reductions
2610.18642 | part | 2–3 gradient-weighted KV allocation
https://huggingface.co/blog/kotlarmilos/kv-cache-kl-budget | part | 3 direct head KL per byte
2611.04137* | part | 3 isolated KL and knapsack
2612.40477* | part | 3 direct joint swap evaluation
2612.21564* | part | 3 residual-codec KL allocation
2611.10096* | part | 4 shared agent KV budget
2611.29497* | part | 4 online KV action utilities
2603.08727* | part | 4 token demotion and eviction
2510.01290* | part | 4 thought-dependent KV compression
2607.12550* | part | 3 marginal distortion per byte
2605.18856* | part | 3 token/head marginal values
2605.06675* | part | 3 rate-distortion KV widths
2605.08317* | part | 3 joint eviction and precision
2609.24298* | part | 3 KV bit/rank optimization
2608.23599* | part | 3 equal marginal distortion
2609.02029* | part | 4 hybrid KV residency
2610.06479* | part | 2 estimated future KL for eviction
2610.22130* | part | 1 residual-output perturbation
2612.27765* | part | 3 future-sensitive KV distortion
2612.22714* | part | 1 query-weighted KV distortion
2605.03562* | part | 1 model-visible KV distortion
2506.08018* | part | 2 layer gradient sensitivity
2502.04420* | part | 3 layer precision search
OpenReview:Ha1JYBbjAn* | part | 3 interacting head choices
2610.25431* | part | 3 layer cache search
2609.07966* | different | 4 admission-only selection
2610.11245* | different | 4 read bandwidth allocation
2612.17776* | part | 4 hybrid recomputation value per byte
2604.13440* | part | 2 component KL sensitivity
2606.09899* | part | 2 integrated patch effects
2610.27393* | part | 2 exact intervention corrections
2607.17568* | part | 2–3 finite responses and Fisher interactions
2609.33923* | part | 2 random sensitivity probe
2602.17698* | part | 2–3 repricing quantized weights
2307.05657* | part | 3 interacting allocation costs
2508.03002* | part | 3 Shapley precision allocation
2605.18475* | part | 3 global bit allocation
2611.35589* | part | 3 Fisher rate allocation
2609.25916* | part | 3 curvature-aware allocation
2611.28318* | part | 3 equal-byte search
2607.00686* | part | 2 adjoint-weighted residuals
2611.26322* | part | 2 signed goal-error estimation

The need is real. Hybrid reasoning deployments must preserve completion while memory fills. Joint quantization §6.6 reports GSM8K accuracy falling from 60.0% to 34.5% with eight-bit state, versus 59.5% with four-bit KV. Those figures establish sensitivity, not the proposed gain.

The strongest test is Kotlar-style direct KL extended to both memories in the identical queue, alongside GGA+PW with progressive PM-KVQ and the best feasible uniform grid. Charge actual peak bytes, including feedback. First verify signed estimates against real demotions. Random signs change the integration endpoint and can cancel interactions. Then measure paired natural-end accuracy on fresh items.
```

# Claude: GO
I've finished the search and full-text reads; here is the answer.

```
VERDICT: GO. Nobody has published pricing a state or KV head by a
path-integrated KL change under its own real codec error, nor one damage-per-byte
queue over both memories; the gain over GGA+PW/PM-KVQ at an equal cap is size
unknown, so measuring X vs G/N accuracy at that cap comes first.

Closest works (full text opened unless marked)
- GGA+PW, arxiv.org/html/2610.39931 (2026-10). §4.2.1: gradients come "on an
  unquantized calibration trajectory ... next-token language-model loss". Eq. 7:
  ΔS = Q_b(S^FP) − S^FP. Shares: gradient-weighted codec error, a DP over heads.
  Differs at observe (one-step error on FP snapshots, labels, gradient at exact
  point only, squared diagonal) and decide (App. B.5 leaves out the KV caches).
- PM-KVQ, arxiv.org/html/2505.18610v1 (2025-05). §3.2 Eq. 5:
  s = ‖G_K ⊙ (K − Q_b(K))‖₁ + ‖G_V ⊙ ...‖₁, "first-order Taylor". Shares:
  gradient × codec error with an IP under a budget. Differs: KV only, whole
  blocks, one evaluation point, no state.
- ScaleBITS, arxiv.org/html/2602.17698v1 (2026-02). §3.1: "we expand the loss
  around the quantized model". Fig. 3: the FP-point estimate "fails to produce
  meaningful rankings". Shares: moving the gradient point off the exact model.
  Differs: one endpoint, not a quadrature; weights; no runtime memory.
- When Attribution Patching Lies, arxiv.org/html/2606.09899 (2026-06). §4.1
  Table 1: IG (S=10) has 3.30 % top-5 error vs AP 18.07 % (GPT-2 IOI), and
  17.26 vs 22.34 on Pythia. Shares: path-integrated gradient·δ as the finite
  change. Differs: interpretability only, no codec, no bytes.
- 2611.38968 (2026-11). §4.5: one width per memory read off a grid. §7.2: "We
  leave a mixed-precision scheme to future work."

Ids from the files
2611.38968 part (grid, no per-head) | 2610.39931 part (observe step) | 2609.30950
part (Gramian, state only) | 2612.18060 different | 2612.29580 different |
2612.12939 part (Fisher horizon) | 2609.24298 part (KV only) | 2611.12127
different | 2610.39418 different | 2611.01864 different | 2612.07603 different |
2611.28318 different | 2610.05685 different | 2612.23920 different | 2603.08727
different | 2609.38169 part (decay price) | 2611.40077 different | 2610.15709
different | 2505.18610 part (KV, one point) | 2606.07560 different | 2605.06675
part (KV E‖∂L‖²) | 2510.01290 different | 2610.29545 different | 2610.15139
different | 2611.04137 part (measured KL, KV only) | 2611.29497 different |
2410.14649 part (KL fitness, weights) | 2608.27513 part (simulated error) |
2604.12374 different | 2611.07552 different | 2510.08525 different | 2610.16020
different | 2609.32663 different | 2610.18642 part (KV grad-L1) | 2609.07966
different | 2609.33759 different | 2610.14754 different | 2307.05657 part
(signed cross terms, weights) | rStation kv_pareto different | 2610.36950
different | 2606.09899 part (IG as the finite change; no quantization) |
2610.27393 part (AP correction, interpretability) | 2609.25916 part (Hessian
MCKP, weights)

Need: real. People serving hybrids under a cap today use FP32/BF16 state
(2612.07603), GGA+PW or a uniform grid (2611.38968), plus PM-KVQ/KIVI for KV.
The warning signs: proxies do not track accuracy (KV-COBRA §7: exact DP cut
surrogate distortion 12–16 % but PPL rose ≈0.5; 2611.28318). An
independent-noise model overstates the allocation gain 1.7–2.6×
(2609.30950 §2).

Strongest comparison: GGA+PW DP for the state, beside PM-KVQ-style KV widths,
with the state/KV byte split tuned by grid (arm G/N). Add a one-point ablation
(gradient at the exact point only, same queue) to isolate the path integral.

Settings
- Evaluation point: ScaleBITS sets it at the quantized point and shows the
  FP point misranks (size not numeric). Ours uses two GL points (inherited:
  none).
- Error source: 2609.30950 uses real accumulated error; GGA uses one-step
  snapshot error (both inherited by arms N/G).
- Loss: GGA uses next-token NLL with labels; ours uses KL to the FP model.
- The others (W4 AWQ, KIVI code, PW in all arms, cap ledger, metric): no
  published work sets them otherwise.

Seen only in listings: IGU-LoRA (2603.13792), SignRoundV2, InfoQ.
```

Sources: [GGA+PW](https://arxiv.org/html/2610.39931) · [PM-KVQ](https://arxiv.org/html/2505.18610v1) · [ScaleBITS](https://arxiv.org/html/2602.17698v1) · [When Attribution Patching Lies](https://arxiv.org/html/2606.09899) · [Joint KV/state quantization](https://arxiv.org/html/2611.38968) · [Low-bit recurrent states](https://arxiv.org/html/2609.30950) · [IGU-LoRA](https://arxiv.org/pdf/2603.13792) · [SignRoundV2](https://arxiv.org/pdf/2512.04746) · [InfoQ](https://arxiv.org/html/2508.04753v1)

