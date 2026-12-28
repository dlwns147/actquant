```
VERDICT: GO — nobody has published a per-head cost that covers both recurrent state and KV and is measured from joint random lowering on the model's own long texts, so the gap to today's best plan is "size unknown". The first measurement is X against arm G (GGA+PW) at matched bytes: rank agreement of the costs and accuracy.

Closest works (opened in full unless marked):
- arXiv:2605.02404 (2026-05), Statistically-Lossless Quant. §3.3: "random permutations… average marginal contribution", KL/EAR, then an ILP knapsack. Same: joint sampled damage and KL. Differs at the unit step: weight groups only, no KV, no state. App. G.1, Table 19: Shapley vs linear KL 0.0196/0.0199 at 4.5 b, 0.0098/0.0091 at 6.5 b, for 10–100x the passes. So for weights, joint sampling buys almost nothing.
- arXiv:2607.12266 SaturQ (2026-07). App. B, Table 5: summed isolated sensitivities are 5.9x (30B) and 3.5x (32B) the Shapley values. §6: "Saturation is a property of activation quantization." For weight-only, summed sensitivities fit well. Differs: modules, not caches. Cache rounding is activation-like, which is the case for your step.
- arXiv:2610.39931 GGA+PW (2026-10). Eq. 8 is a gradient cost from FP snapshots of 32 WikiText 2K segments, solved by DP. App. B.5 "excludes… full-attention KV caches." §3.1 measures one head at a time, as a diagnostic only. 4B @4-bit: 69.83 vs FP16 74.27.
- arXiv:2611.38968 (2026-11). §4.5: "measuring ℒ on a grid"; uniform widths; "leave a mixed-precision scheme to future work". §7.1: KV×state excess ≈ +0.03 nats; "allocated almost independently".
- arXiv:2608.08684 RippleKV (2026-08): one layer at a time, KL, eviction budgets, not bits.

Ids:
2610.39931 part (cost source, no KV) | 2611.38968 part (uniform grid) | 2605.02404 part (weights) | 2607.12266 part (modules) | 2509.12019 AMQ part (surrogate, weights) | 2608.08684 different (one-at-a-time, eviction) | OpenReview:Ha1JYBbjAn part (KV-only per-head interactions; would not open) | 2609.24298 different (KV-only distortion) | 2502.04420 different (layer screen) | 2505.18610 different (layer, KV-only) | 2610.18642 different (additive gradient) | 2605.08317 different (KV rate-distortion) | 2608.27513 different (decay rule) | 2609.38169 different (analytic) | 2609.30950 different (Gramian) | 2610.15139/NeurIPS-173810 part (learned per-layer state allocation collapses) | 2611.07552 different (rank) | 2612.28739 different (rank) | 2611.28318 different (GA, weights) | 2610.25431 different (eviction search) | 2609.33923 different (weights probe) | 2605.18475 different (weights) | 2612.21564 different (Ouro KV) | 2609.02029 different (residency) | doi:10.1137/15M1048070 part (theory of joint attribution) | 2612.27765 AOD different (per-head KV knapsack; seen only in a listing)

Is the need real? Yes. A user of a hybrid model with a fixed memory today takes GGA+PW for state beside a fixed KV width, or the uniform grid from 2611.38968. Nobody prices state bytes against KV bytes per head. The weight-only evidence above says joint sampling adds little. The activation-like evidence (SaturQ) says it can add a lot, and recurrent state is activation-like.

Strongest comparator: GGA+PW cost plus DP at the bytes left beside the KV (arm G). Also an additive KL fit over the same random replays (SaturQ's "fit-add"), so the gain from interactions is isolated from the gain from replay data.

Settings:
- Exact window: PM-KVQ also keeps the first token exact (in the file notes, not opened).
- State codec PW: inherited from 2610.39931.
- Calibration: GGA uses WikiText 2K snapshots; ours replays self-generated full texts.
- Error feedback: 2611.38968 shows S6 GSM8K 0.105 → 0.560 with it; it is left out of arm S.
- Write correction clip/lambda: inherited.
- The others (weights W4, items, cap, KV code, metric) are not set otherwise by any published work. Sampling is OPEN.
```

The verdict is GO, but narrowly. The real open question is the state-versus-KV byte exchange per head, measured on your own texts. The case for joint random lowering over gradients is weak for weights and only plausible for caches. A cheap first check is how well additive and joint costs agree on rank on the replays you already have.

Sources:
- [arXiv:2605.02404](https://arxiv.org/html/2605.02404v2)
- [SaturQ arXiv:2607.12266](https://arxiv.org/html/2607.12266)
- [GGA+PW arXiv:2610.39931](https://arxiv.org/html/2610.39931)
- [arXiv:2611.38968](https://arxiv.org/html/2611.38968)
- [RippleKV arXiv:2608.08684](https://arxiv.org/html/2608.08684)
- [KL Lens arXiv:2604.13440](https://arxiv.org/abs/2604.13440) (abstract only)
- [AOD arXiv:2612.27765](https://arxiv.org/pdf/2612.27765v1) (search listing only)
- [KV-COBRA](https://arxiv.org/pdf/2609.24298) (search listing only)
