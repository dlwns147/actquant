```
VERDICT: GO — nobody publishes a runtime queue that cuts a KV or state head by its signed read error summed over the tokens left until the memory is full, per byte freed; what that gains over the squared, fixed-horizon scores (GGA Eq. 8, DAMP Eq. 15, STEPQuant L_u) at the same cap is size unknown, so the first measurement is X vs G at the same cap, plus a signed-vs-squared swap inside X's own queue.

Steps: (1) measure each head's read error at each width along the live trace; (2) add it up signed over the tokens left until the cap; (3) divide by bytes freed; (4) when memory binds, cut the cheapest head next, KV and state in one queue.

Closest works (opened in full unless marked):
- GGA+PW, arXiv 2610.39931 (2026-10), §4.2.2: Eq. 8 = (1/2N)Σ‖G^wb⊙ΔS‖²_F; "uses diagonal sensitivity weighting"; §4.2.3 "frozen … bit-width table". Shares per-head state width from a backward adjoint. Differs at 2 (squared, calibration segment) and 4 (offline, no KV). Table 1, 4B: GGA@44+PW 69.83 vs FP32 75.54.
- DAMP, 2608.27513 (2026-08), §5.1 Eq. 15: C_u = E[e(1+Σ_{j≤H}Πa²)], e squared, H=256 fixed; "remain fixed throughout inference". Shares the decay-weighted finite horizon. Differs at 2 (squared, fixed H) and 4 (static, state only).
- STEPQuant, 2609.38169 (2026-09), Eq. 7: L_u = Σ_{j<H} exp(2jℓ_u); "determined during offline calibration and fixed". Differs at 2 and 4.
- Low-Bit Recurrent States, 2609.30950 (2026-09), §2: assumes noise "uncorrelated across rows and write-backs"; finds lag-one correlations up to 0.23, and the independent-noise model overestimates the allocation gain by 1.7–2.6×; names correlated rounding as "requir[ing] further study". This is the gap, measured in simulation only.
- He & Yu, 2612.27765 (2026-12, HTML; PDF would not parse): a multiple-choice knapsack over KV heads with a finite-horizon future distortion (sup norm); allocations are "identical … across all tested positive horizons" (§II). KV only, transformer only. This is counter-evidence that the horizon term changes decisions.

Need is real: anyone serving a W4 hybrid under a hard cap. Today they use static GGA+PW, uniform widths by 2611.38968's rule, or PM-KVQ's progressive KV cuts.
Strongest baseline: GGA+PW DP at the bytes left (arm G), with the 2611.38968 grid rule (S) and PM-KVQ (N) as secondaries.

Settings:
- KV groups of 128: KIVI Table 5 reports 32→128 costs 3.48 GSM8K points (from the file note, not opened).
- PM-KVQ port: the paper uses 16>8>4>2 with an integer program and keeps the first token exact; the port has neither, so N is weaker than published. The program alone is worth 0.84 % (file note).
- 2611.38968 without error feedback: feedback raised state-6 accuracy .105→.560 (file note). S is therefore weaker than published; charge the residual buffer instead of dropping it.
- Added forgetting: doubled decay shortens reasoning 11.7–18.6 % (2611.40077, file note). It changes how many items end before the cap and must be the same in all arms.
- Items chosen because the original ends them: this favours ending texts and interacts with the horizon term. A fresh locked set is owed.
- Inherited and open: sampling (card values, engine unread), clip .5 / λ .05, cap charged by ledger rather than peak.
- The rest (W4 AWQ, 128-token exact window, FP8 PW queue of 8 in every arm, natural-end metric) are not contradicted by anything opened.
```
Ids:
2610.39931 part (2,4) | 2608.27513 part (2,4) | 2609.38169 part (2,4) | 2609.30950 part (2: squared/independent, online state only) | 2612.27765 part (horizon+knapsack, KV only, static) | 2611.01864 part (shows coherent RTN cross-terms, no allocator) | 2612.12939 different (1, pruning) | 2611.38968 different (4, uniform) | 2612.29580 different (no bytes) | 2612.18060 part (4, bytes only) | 2505.18610 part (4, KV only, IP) | 2610.05685 different | 2611.37751 different | 2611.40077 different | 2605.06675 part (3, squared grad, KV) | 2609.02029 different | 2510.01290 different (2, length only) | 2611.12127 different | 2603.08727 part (4, KV tokens) | 2604.12374 different | 2610.15139 different | 2612.11620 different | 2612.07603 different | 2609.39185 different | 2611.29497 part (4, no per-byte) | 2610.29545 different | rStation:kv_cache_pareto_frontier/1 different | 2609.24298 part (3, KV DP) | 2611.28318 different | 2609.38166 different | 2402.02750 different | 2307.05657 different | 2611.07552 different | 2412.03131 part (4, thresholds) | 2609.33759 different | 2612.23920 different | 2610.24499 different | 2608.15797 different | 2610.15709 different (no width) | 2605.08317 part (3, KV) | 2611.06084 different | 2610.18642 part (2: signed Eq. 7, discards sign in Eq. 8, KV) | 2607.12550 part (3, offline) | 2607.17568 part (signed responses, pruning) | 2612.17776 part (3, recompute credit) | 2609.04098 different

Search listings only: [PM-KVQ](https://arxiv.org/pdf/2505.18610), [KVTuner](https://arxiv.org/pdf/2502.04420v1), [KV-AdaQuant](https://arxiv.org/html/2502.15075v1), [RoPE-Aware Bit Allocation](https://huggingface.co/papers/2606.24033.md), [MixKVQ](https://arxiv.org/pdf/2512.19206), [TriAxialKV](https://arxiv.org/pdf/2605.17170), [2610.15139](https://arxiv.org/html/2610.15139v2), [2610.15709](https://arxiv.org/pdf/2610.15709), [ACM MPQ survey](https://dl.acm.org/doi/10.1145/3848510), [2609.34866](https://arxiv.org/pdf/2609.34866), [2503.15568](https://arxiv.org/pdf/2503.15568).

Opened: [2610.39931](https://arxiv.org/html/2610.39931), [2608.27513](https://arxiv.org/html/2608.27513), [2609.38169](https://arxiv.org/html/2609.38169), [2609.30950](https://arxiv.org/html/2609.30950), [2612.27765](https://arxiv.org/html/2612.27765). Only the first 100K characters of GGA, STEPQuant and He & Yu were read.
