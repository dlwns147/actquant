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