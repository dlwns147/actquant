# Codex: GO
```text
VERDICT: GO — Whether pricing future KV contamination changes which state heads to lower, and improves naturally completed answers at equal peak bytes, remains unmeasured; size unknown.

Steps
1. Inject head-specific rounding errors and measure their recurrent decay.
2. Isolate errors retained in subsequently written KV rows after restoring clean state.
3. Weight those errors by subsequent reads and remaining writes.
4. Repeatedly choose between state and KV precision cuts under one cap.

Closest full texts

Liang & Jha, Dec 2026 https://arxiv.org/pdf/2612.23920
p.7: “Keeping only the modified KV cache, with the state reset to SA (KV∗-only), preserves B’s answer in every pair.” Establishes step 2 during prefill. Crucially, Appendix E.3 finds 0/120 transferred answers and ≤0.005 nats margin shift after intermediate-state substitution. Repeated rounding during reasoning remains untested.

Huang et al., Oct 2026 https://arxiv.org/pdf/2610.39931
Appendix p.18: “both the window length and the bit width of every head are frozen.” Eq.6–8 already propagate downstream loss sensitivity, potentially including KV-mediated damage implicitly. No online exchange.

Shin, Nov 2026 https://arxiv.org/pdf/2611.38968
p.10: “the index at (KV4,S6) is +0.003”. Joint Qwen3.5-4B excess interaction in nats is small. This measures nonadditivity, whereas contaminated KV can already contribute to state-only loss. Uniform grid.

PM-KVQ, Jul 2026 revision https://arxiv.org/pdf/2505.18610
p.4: “During generation, we initially store the KV Cache in 16-bit format”. Progressive block cuts address step 4 within KV.

He & Yu, Dec 2026 https://arxiv.org/pdf/2612.27765
p.15: “improves the allocation of a fixed physical memory budget”. Future-sensitive KV distortion addresses step 3 without recurrent writes.

Need and comparison

Hybrid serving needs the split. Compare against jointly optimized, horizon-conditioned GGA+PW and progressive KV allocation using end-to-end calibration loss, plus an identical allocator omitting the measured KV pathway. First measure paired clean-state/dirty-KV replay and whether it reverses cut rankings.

Settings

Sampling inherited — https://arxiv.org/pdf/2611.40077 Appendix A also uses presence penalty 1.5; engine unknown.
Forgetting — same paper Table 3, κ=2 shortens MATH-500 thinking 11.7–18.6%.
KV groups — https://arxiv.org/pdf/2402.02750 Table 5, 32→128 lowers GSM8K 20.77→17.29.
Exact window — KIVI Table 5, residual 32→128 gains 0.15 points; PM-KVQ preserves first token.
PM-KVQ — 16→8→4→2, Table 4 equivalent versus direct shifting gains 26.25 points.
GGA+PW — Table 7, 5.784 effective bits versus 5.678 GGA-only gains 2.60 points.
S — Shin p.9, feedback raises joint GSM8K 10→55.5%, costing 16 extra state bits.
Inherited clip .5/λ .05 — unverified.
Other settings — W4, selected items, seeds, ratio cap, signs and natural-end scoring remain protocol-specific.

IDs (listing-only unless opened above; no failed full-text opens)

2612.08134 | part | separates stored memories after ingestion
2611.06084 | part | shallow computation writes deep memory
2609.25053 | part | transfers both memories
2612.28739 | part | head rank allocation
2610.15709 | part | preserves recurrent writes
2611.38968 | part | shared static grid
2611.29497 | part | constant-budget KV utility
2610.41480 | part | causal KV transplantation
OpenReview:Ha1JYBbjAn | part | head precision sensitivity
2609.02029 | part | per-head KV budgets
2610.14754v2 | part | recurrence predicts KV use
2610.14754 | part | same prediction
2603.08727 | part | adaptive KV allocation
github:Jeevash23/inside-deltanet-hybrids | part | recurrent decay intervention
2611.01864 | part | temporal rounding accumulation
2611.06397 | part | KV repair allocation
OpenReview:b47jrUdTcU | part | temporal KV compression
2026.findings-emnlp.2061 | part | memory ablation
2609.04434 | part | memory ablation
2612.29580 | part | slow-head precision and stopping
2612.23920 | part | directly isolates downstream writes
2610.25431 | part | inference cache allocation
2609.33051 | part | state read/write approximation
2505.18610v2 | part | progressive KV cuts
2505.18610 | part | same schedule
2611.07552 | part | heterogeneous recurrent compression
2607.28495 | part | precision-induced KV transplantation
2609.33477 | part | recurrent forgetting
2605.20315 | part | phase-dependent precision
2611.28318 | part | equal-byte mixed precision
2612.21548 | part | intervention reverses memory roles
2611.12127 | part | recurrent rounding changes stopping
2605.03562 | part | output-visible KV distortion
2611.01909 | different | recurrence builds read queries
2609.25916 | part | coupled allocation sensitivity
2502.04420 | part | layer KV sensitivity
2611.07946 | part | indirect rate-distortion
2607.23047 | part | adaptive mixed precision
2605.18475 | part | global bit allocation
2612.21564 | part | dependent residual bit pricing
2609.32942 | part | cross-memory causal handoff
2606.03928 | part | future KV eviction utility
2605.08317 | part | KV rate-distortion
2609.38169 | part | single-injection recurrent Gramian
2611.40486 | part | future attention prediction
2609.39185 | part | recurrent rounding mitigation
2609.30950 | part | recurrent readout Gramian
2612.12939 | part | horizon-corrected Fisher
2611.10096 | part | coordinated KV precision
2612.22714 | part | query-calibrated KV bits
2610.39931 | part | downstream gradient head allocation
OpenReview:aqq2yGKhmU | part | operator-transition sensitivity
2608.30386 | part | decay-based state compression
2610.36617 | part | state observability
2609.27470 | part | recurrent signals select KV
2510.00636 | part | forecast future reads
2402.02750 | different | KV codec
2608.27513 | part | decay-aware state bits
2506.08018 | part | gradient KV allocation
2612.20573 | part | separates retrieval pathways
2610.18642 | part | budgeted KV gradient allocation
2610.06479 | part | future-logit eviction cost
2612.01267 | part | hybrid memory roles and compression
2612.17776 | different | prefix reuse scheduling
2611.40077 | part | forgetting affects horizon
2609.04490 | part | temporal writeback error
2608.27265 | part | causal cache carriers
2612.14202 | part | mixed-precision KV policies
2607.00686 | part | goal-weighted temporal residuals
2605.06675 | part | optimal KV bit allocation
2611.14246 | part | online recurrent compression
2612.02307 | part | recurrent state compression
2611.26153 | different | exact migration scheduling
2611.36893 | different | checkpoint compression
2611.26322 | part | adjoint-weighted error attribution
2607.17568 | part | cross-module curvature
```

# Claude: GO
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

