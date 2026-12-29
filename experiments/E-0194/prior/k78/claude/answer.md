```
VERDICT: GO — no one prices a low-bit state head by the error it leaves in the K/V rows written while that error lasts, or lowers the head once few rows that will be read are still to be written. How large this KV-borne share is has never been measured (size unknown), so that is the first measurement. The indirect evidence suggests it is small: 2611.38968 §7.1 finds the joint KV/state loss exceeds the sum of the two single losses by only +0.029 nats at 0.8B and "vanishes at 9B", and 2612.23920 §5 says a swapped state "rarely alters entries written for a subsequent answer-free suffix".

Closest works:
- arXiv:2611.38968 (2026-11), Joint KV/state quantization. Shares: one budget for KV and state. Step where it differs: one width per memory, "reading off the Pareto frontier" (§4.5); "We leave a mixed-precision scheme to future work" (§7.2). It only notes that attention "read[s] hidden states that were produced by GDN layers carrying" the error (§4.2).
- arXiv:2609.38169 STEPQuant (2026-09). Shares: per-head state widths priced by lifetime. Eq. 8 is min Σ L_u d_u(b_u), with lifetime taken from "gate retention alone" (Eq. 6). Differs: no KV term in the price. FP16 pivots on 1.39% of heads give +6.70 points at 4 bit (§5.3).
- arXiv:2609.30950 (2026-09). Shares: per-head Gramian widths. Differs: it assumes "inputs independent of quantization noise", and its §2 notes "teacher forcing does not eliminate cross-layer noise propagation". KV is not in its budget.
- arXiv:2612.23920 (2026-12). Shares: rows written under a changed state, tested by swap. Differs: it tests one swap, with no quantization and no pricing. The 0/120 count was seen only in the listing; the appendix did not open.
- arXiv:2611.12127 (2026-11). Shares: bf16 state damage in long generation. Differs: it never separates stored state error from rows written under that error.

Ids from the files:
- 2611.38968: part. Joint budget, but uniform widths and no KV-borne term.
- 2612.23920, 2608.11231, 2609.33093: part. Measure written-under-state KV, but use swaps, not rounding.
- 2609.30950, 2612.01267: part. Per-head state cost only.
- 2611.12127, 2612.29580, 2612.07603, 2610.15139, 2611.01864, 2610.15709, 2609.04098: part. State error only.
- 2505.18610 (PM-KVQ), 2512.01953, 2502.04420 (KVTuner): part. KV, or KV plus weights, allocation only.
- different (none measures the KV-borne share of state error): 2612.08134, 2611.06084, 2609.25053, rStation/9, rStation/1, rStation/4, 2612.28739, 2611.29497, 2508.04257, 2610.41480, Ha1JYBbjAn, 2510.26692, 2611.26857, 2610.24499, 2609.02029, 1751-8121/aebcda, 2509.08315, 2610.14754, 2505.11574, 2607.16248, 2610.20641, 2603.08727, 2610.19605, 2607.27275, 2609.26708, Jeevash23, 2612.01177, 2609.04971, 2609.33759, 2611.06397, 2609.24322, ACL2025.203, 2605.05561, 2611.07217, b47jrUdTcU, Q-Mamba.

Is the need real: yes. Anyone serving Qwen3.5 under a cap today uses uniform KV4/S6-8 with error feedback (2611.38968 §8), or lifetime-priced state widths (STEPQuant) with KV set separately.

Strongest method to compare with: STEPQuant's lifetime allocation (Eq. 8, with pivots) for the state, plus a jointly searched KV width. Against 2611.38968's grid, which is already the S arm.

Settings:
- State codec: published work shows two things matter. Error feedback raises 4-bit GSM8K from .045 to .345 (2611.38968). FP16 pivots add +6.70 points (STEPQuant). Neither is in the X arm, so the comparison could come out otherwise; the PW clip/lambda values stay marked inherited.
- Exact window: KIVI's 128-token tail is inherited; PM-KVQ also keeps the first token exact (not tested here).
- Rounding: same-width stochastic rounding (SR) restores bf16 accuracy (2611.12127); 2611.38968 advises against SR for the state.
- Other settings (weights, items, sampling, cap, metric): no published value found that differs. Sampling stays inherited/OPEN.

Seen only in listings: 2612.23920 Appendix E.3 and STEPQuant Appendix E.4. The STEPQuant PDF would not parse; I read its HTML instead.
```

Sources: [2611.38968](https://arxiv.org/html/2611.38968), [STEPQuant 2609.38169](https://arxiv.org/html/2609.38169), [2609.30950](https://arxiv.org/html/2609.30950), [2612.23920](https://arxiv.org/html/2612.23920), [2611.12127](https://arxiv.org/html/2611.12127), [KVTuner 2502.04420](https://arxiv.org/html/2502.04420v5), [KV-AdaQuant 2502.15075](https://arxiv.org/html/2502.15075v1)
