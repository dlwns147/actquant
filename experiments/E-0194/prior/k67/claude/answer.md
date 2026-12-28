```
VERDICT: GO — no one has published pricing per-head state/KV cuts by the rise in the model's own next-token entropy, or making zero-rise cuts eagerly in one joint queue; whether this ranks cuts differently from KL/gradient pricing, and whether that changes accuracy at the cap, is size unknown; the first measurement is the rank agreement between entropy rise and the arm-G/N costs on the same heads, then accuracy at the cap.

Closest works (opened):
- PM-KVQ, arXiv 2505.18610 (2025-05, rev. 2026-07), §3.1: "Once the memory budget is fully utilized, we apply a bit-width shrinking strategy" (16>8>4>2); §3.2 prices blocks by a first-order gradient-times-error term (Eq. 5) and solves an IP; calibration is RedPajama 512x2048. Shares: cut only when memory is full. Differs: price (gradient, labelled-style loss), whole blocks, KV only, no eager free cuts.
- GGA+PW, arXiv 2610.39931 (2026-10), Sec. 4.2.2 Eq. 8: squared-adjoint-weighted residual; App. B.5: "Inference uses the frozen bit widths"; the budget "excludes ... full-attention KV caches". Shares: per-head state widths, a DP per budget. Differs: price, static, no KV. (Last ~21K chars not read.)
- arXiv 2611.38968 (2026-11), Sec. 4.5: "a grid of (b_kv, b_s) pairs and reading off the Pareto frontier", teacher-forced ΔNLL; Sec. 2: uniform within each memory; no entropy anywhere. Shares: one budget over state + KV. Differs: uniform, static, NLL.
- ARKV, arXiv 2603.08727 (2026-03), §IV-F: tailoring "triggered when the KV cache reaches the limit"; layers ranked by attention entropy/variance/kurtosis. Shares: pressure-triggered demotion, an entropy signal. Differs: attention entropy, not output; tokens, not heads; no state.
- arXiv 2604.04722 (2026-04), Sec. 3.5: output entropy H_t is an input feature to a learned per-token controller, not a cost.

Ids:
2505.18610 part (when-to-cut step) | 2610.39931 part (per-head DP; price differs) | 2611.38968 part (joint budget; uniform) | 2603.08727 part (trigger) | 2604.04722 different (entropy as a feature) | 2611.14418 different (entropy gates weight bits per step; seen only on file, HTML 404) | 2605.02404 different (EAR fidelity metric, not allocation) | 2606.00206 different (high KL ≈ high entropy, correlational: supports the proxy) | 2606.51 "Displacement Is Not Direction" different (KLD silent zone, rho≈0: motive) | 2609.24298 different (KL/MSE allocation of KV only) | 2611.35589 different (Fisher knapsack, weights) | 2609.02029 different (residency, not width) | 2612.18060 part (runtime KV precision reclaim; no state) | 2609.07966 different (per-prompt config) | 2606.26875 different (token entropy for eviction) | Ha1JYBbjAn different (per-head KV, loss) | 2611.37751 different (termination experts, MoE)

Need: real. Hybrid serving at a hard per-sequence cap. Today they use static uniform or per-head gradient tables (GGA), or progressive KV shrink (PM-KVQ). Caveat: entropy is not a divergence. A cut can shift the distribution, or lower entropy (towards loops), with zero "rise", so the eager free-cut rule is the risky step.

Strongest comparator: GGA+PW DP extended to the joint state+KV ledger, plus PM-KVQ shrink-on-full (arms G and N).

Settings:
- PM-KVQ widths: paper starts at 16 bit and keeps a sink token exact; its positional calibration is left out ("up to 8%" full-method gain) — inherited from user.
- GGA: 32 WikiText-2 seqs, state only; arm G puts it beside 2-bit KV — inherited from user.
- 2611.38968: error feedback is part of its result (4-bit state .045→.345 GSM8K); grid losses measured without PW, at long T "bits removed from KV first".
- State precision matters: bf16 vs fp32 −7.9 pts (sglang#51531), BF16 running −11.1 (2612.07603).
- Added forgetting: kappa 2 cuts length 11.7–18.6 %, 2B 66.5→76.0 (2611.40077).
- Ledger vs peak: MetaKV §3 reports budget violations from predicted use.
- Others (AWQ W4, items, sampling, KIVI+Hadamard, metric): no published work sets them otherwise.
```

Sources: [PM-KVQ](https://arxiv.org/html/2505.18610) · [GGA+PW](https://arxiv.org/html/2610.39931) · [2611.38968](https://arxiv.org/html/2611.38968) · [ARKV](https://arxiv.org/html/2603.08727) · [Don't Waste Bits](https://arxiv.org/html/2604.04722) · [RateQuant](https://arxiv.org/pdf/2605.06675) · [TAQ-KL](https://arxiv.org/pdf/2511.06516) · [InfoQ](https://arxiv.org/pdf/2508.04753) · [2604.19884](https://arxiv.org/abs/2604.19884) · [2606.02011](https://arxiv.org/html/2606.02011)
