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
