```
VERDICT: GO — no published method puts per-head state rank, state bit width and KV-head bit width into one damage-per-byte queue under a single cap. The best combination available today (GGA+PW state widths, uniform KV) gives up an amount nobody has measured (size unknown), so the first measurement is X vs G at equal ledger bytes.

Closest works
- SPARE, arXiv 2611.07552 (2026-11), §3.2: "greedily allocate additional dimensions to heads with the largest remaining spectral contributions" (Eq. 8: σ_j²/‖S‖²_F). Shared: fixed calibrated key-side basis, per-head rank, greedy. Differs at steps 1 and 3: the state stays FP32, there is no bit width, KV is not counted, and the ranking uses energy, not output damage. Table 1, OLMo 7B: heterogeneous ranks 61.55 vs uniform 60.02 at 12.656 MiB.
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2 Eqs. 8–11: a DP over per-head widths on a gradient-weighted residual cost. App. B.5 leaves "full-attention KV caches" out of storage. No rank or basis. Differs at steps 1 and 3.
- KV-COBRA, arXiv 2609.24298 (2026-09), §3.1–3.3: a joint (rank, bits) pair per head, "integer enumeration", then a damped cross-head update. KV only, no state. §7: exact DP "reduces ∑D⋆ by ∼12–16%" but "degrades PPL by ∼0.5". That is the warning for any surrogate damage queue.
- Joint KV+state quantization, arXiv 2611.38968 (2026-11), §4.5 Eq. 14 and §7.1: one KV width and one state width read off a grid. The errors are "only weakly super-additive, so the memories can be allocated almost independently". That supports summing costs in one queue. §8: per-head allocation is left open. No rank.
- HF forum post (2026-12-13, not reviewed): rank-8 SVD plus 8-bit on "slow-decay GDN heads" with K4V3 KV. It gives no allocation rule or cap.

Ids
2611.07552 part (step 1: rank only) | 2610.39931 part (bits only, no KV) | 2609.24298 part (bit+rank, KV only) | 2611.38968 part (uniform, no rank) | 2612.28739 FastRebase part (rank by energy) | 2610.36617 BASS/SPAR part (Mamba-2 rank) | 2611.14246 SinkState different (online SVD, ~12–20 bit) | 2612.02307 part (value basis + INT8; abstract only) | 2602.02195 different (removes heads) | 2603.08727 ARKV part (cap-triggered demotion, KV only) | 2612.18060 Downshift part (KV reclaim) | 2611.29497 Gossamer part (utility per action, KV) | 2608.23599 different | 2502.04420 KVTuner different | 2505.18610 PM-KVQ part (progressive KV widths, no state) | 2609.38169 STEPQuant different | 2609.30950 different | 2610.15139/NeurIPS 173810 different (learned per-layer allocation ≈ dropping state at 32K: a warning) | 2612.07603 different | 2609.33051 different | 2605.06675 RateQuant part (greedy marginal gain, KV; seen only in a listing).

The need is real. Hybrid serving under a memory cap has to pay for both state and KV. Today people pick uniform widths per memory (2611.38968) or DP state widths with KV excluded (2610.39931).

Strongest comparator: GGA+PW (arm G) plus a SPARE-H-style rank allocation, and the 2611.38968 grid with PW. The X−G gap must also beat the noise from cap-hit timing.

Settings
- Exact window / sinks: Kitty 2511.18643 finds the first 32 tokens in FP16 worth +8.28 points on average. PM-KVQ also keeps the first token exact. Our window is inherited.
- K vs V width: Quantize What Counts (ACL 2026 findings) reports K4V2 75.2 vs K2V4 54.7 on GSM8K. A single width per KV head hides this.
- Error feedback: 2611.38968 §6.6 finds it moves 8-bit state GSM8K 0.345→0.56 (6-bit). We leave it out. PW is inherited.
- W4 weights: KV Pareto 2512.01953 shows the chosen KV format changes with model size under AWQ-4 (K4V4 vs K8V8).
- Cap by ledger: KV Pareto (EACL industry) finds prefill chunking moves peak by 23% at 128K. The ledger understates peak.
- Sampling, items, natural-end metric: no published work sets them otherwise.
Seen only in a listing: RateQuant. Did not open: the KV-COBRA PDF (the HTML was read), the 2612.02307 full text.
```

Sources: [SPARE](https://arxiv.org/html/2611.07552) · [GGA+PW](https://arxiv.org/html/2610.39931) · [KV-COBRA](https://arxiv.org/html/2609.24298) · [Joint KV+state](https://arxiv.org/html/2611.38968) · [HF forum post](https://discuss.huggingface.co/t/fusing-int4-kv-dequantization-with-low-rank-gated-deltanet-recurrent-states-c-16-boundary-re-truncation-on-head-dim-256-sm120-gpus/193772) · [2612.02307](https://arxiv.org/abs/2612.02307) · [RateQuant](https://arxiv.org/pdf/2605.06675)
