# Codex: GO
```text
VERDICT: GO — Whether protecting answer-writing layers improves correct completion over gradient-based allocation at equal memory and quantization damage remains unmeasured (size unknown).

The proposed decision
1. During calibration, intervene on recurrent computation to locate layers that write answers.
2. Determine which of those layers require persistent memory.
3. Estimate how candidate head widths affect forgetting, termination and prediction damage.
4. Freeze a per-head allocation that limits forgetting in protected layers and encourages termination elsewhere, subject to both budgets.

Closest published work

Compute, Commit, Retrieve (Dec 2026)
https://arxiv.org/pdf/2612.23920
§5, p.11 — “Replacing recurrent computation during prefill alters the representations from which attention writes its KV cache.”
Figure 7 protects deep KV layers. Appendix E.3 finds 0/120 transferred answers through subsequent suffix KV. Answer-writing importance alone therefore does not establish a need for persistent recurrent state.

Cannot Forget, Cannot Stop (Dec 2026)
https://arxiv.org/pdf/2612.29580
Table 6 — “Selective fp32 (slowest 10% of heads)”
On Qwen3.5-9B this reduces excess budget hits from 21.4 to 2.6 percentage points. Stochastic rounding removes the excess entirely. Direct precedent for selective precision targeting termination, without answer-conditioned protection.

Forget Faster, Think Shorter (Nov 2026)
https://arxiv.org/pdf/2611.40077
§3, p.6 — “one factor multiplies every rate in every head and layer”
Doubling decay shortens held-out MATH-500 thinking by 11.7–18.6% (Table 3). Changes gates globally, without allocating bits.

Low-Bit GDN Recurrent-State Quantization (Oct 2026)
https://arxiv.org/pdf/2610.39931
§4, Eq.11 — “Bit widths are allocated across the entire model”
Already solves frozen, budgeted head allocation using future-loss sensitivity. Appendix Table 7 reports GGA@4+PW-S8 at 5.784 bits/value, 69.83% macro accuracy and 29.07K mean tokens on 4B.

DAMP (Aug 2026)
https://arxiv.org/pdf/2608.27513
§5.1 — “The selected indices are determined independently for each layer and head and remain fixed throughout inference.”
Decay-weighted accumulated error determines protected channels. It minimizes retained error without distinguishing useful retention from excessive persistence.

The need is real, but narrow. GGA+PW already achieves 4.61% cap hits versus FP32’s 4.54%, despite a 5.71-point accuracy deficit (Tables 1, 8). That deficit cannot be attributed to forgetting yet.

First measurement — Compare GGA+PW against the proposed allocation, shuffled protected bands and protection-free termination optimization at matched packed peak bytes and damage. Measure paired answer retention, correct completion, cap hits and length. Establish that protecting the identified bands changes the accuracy–termination tradeoff.

ID audit — unmarked entries below were seen only in supplied listings. F denotes opened full text. No selected PDF failed to open.

arXiv:2612.23920 | part | F — answer-writing localization and KV protection
arXiv:2612.21548 | part | state transplant following retraining
arXiv:2611.38968 | part | uniform state widths and feedback
arXiv:2610.15139 | part | state-error amplification
NeurIPS2026:173810 | part | same scaling mechanism
NeurIPS2026-LCFM-173810 | part | same scaling mechanism
arXiv:2612.08134 | part | visual memory localization
arXiv:2611.01909 | part | causal query construction
arXiv:2606.25519 | part | quantization-induced length inflation
arXiv:2610.15709 | part | protects small writes through rounding
arXiv:2610.19605 | different | precision assigned to KV channels
arXiv:2505.18610v2 | different | progressive KV precision
arXiv:2505.18610 | different | progressive KV precision
arXiv:2611.12127 | part | state rounding and termination
arXiv:2612.28739 | different | low-rank state representation
arXiv:2609.25053 | different | cross-model state transfer
arXiv:2609.02029 | part | static attention-head residency
arXiv:2611.07552 | part | budgeted recurrent head ranks
arXiv:2609.32942 | part | causal retrieval localization
github:Jeevash23/inside-deltanet-hybrids | part | imposed state half-lives
arXiv:2606.07560 | part | causal answer writers and suppressors
arXiv:2606.02011v2 | part | runtime commitment recovery
arXiv:2606.02011 | part | runtime commitment recovery
arXiv:2610.25431 | part | multi-objective layer cache allocation
arXiv:2609.04098 | different | weight and activation quantization
arXiv:2612.11997 | part | compression-induced nontermination
arXiv:2609.04434 | part | recall versus recurrent control
2026.findings-emnlp.2061 | part | recall versus recurrent control
arXiv:2606.00206 | part | hesitation suppression
arXiv:2602.04420 | part | sensitivity-based KV precision
arXiv:2605.18475 | part | globally budgeted precision
arXiv:2612.12635 | part | forced termination
arXiv:2610.19934 | part | recovery of stopping after pruning
arXiv:2612.07603 | different | full-precision active state
arXiv:2510.08525 | part | reasoning-calibrated head retention
arXiv:2611.37751 | part | F — termination-protected expert weights and Fisher knapsack
OpenReview:Ha1JYBbjAn | part | per-head KV precision sensitivity
arXiv:2612.29580 | part | F — selective slow-head precision
arXiv:2610.29545 | part | periodic state rounding
arXiv:2611.01864 | part | temporal rounding-error propagation
arXiv:2612.12939 | part | memory-length-adjusted Fisher pruning
arXiv:2610.39931 | part | F — frozen gradient-based head allocation
arXiv:2610.36617 | part | spectral recurrent rank allocation
arXiv:2609.30950 | part | decay-weighted readout damage
arXiv:2611.40077 | part | F — global forgetting intervention
arXiv:2608.27513 | part | F — decay-aware fixed precision
arXiv:2609.38169 | part | temporal error and precision importance
arXiv:2612.02307 | different | shared state basis
arXiv:2609.39185 | part | rounding-error control
sglang#51531 | part | deployed precision and completion failures
arXiv:2609.04490 | part | write-back-induced memory loss
arXiv:2610.18642 | part | budgeted gradient-based KV precision
arXiv:2612.01267 | part | hybrid state quantization and prediction agreement
arXiv:2608.30386 | part | decay-based checkpoint compression
arXiv:2609.33093 | part | causal recall-state localization
arXiv:2612.20573 | part | isolated recurrent recall
arXiv:2612.12491 | part | risk-based early termination
arXiv:2609.33477 | different | suffix replay for prefix caching
arXiv:2608.27265 | part | causal answer-carrier identification
arXiv:2611.32969 | part | controlled recurrent recall capacity
arXiv:2610.39418 | different | precision-preserving basis transformation
```

# Claude: GO
```
VERDICT: GO. Fixed per-head state-width allocation that protects long-lived heads under a budget is already published (STEPQuant, GGA, DAMP, "Cannot Forget"). What is still lost is accuracy at the same nominal 4-bit budget: the best published allocator, GGA+PW-S8, reaches 69.83 vs FP32 75.54 on Qwen3.5-4B (−5.7 pt) and 78.63 vs 79.95 on 9B (−1.3 pt) (arXiv:2610.39931, Table 1). Nobody has measured whether choosing bands from answer-writing tests and capping forgetting in them closes any of that. That is the first measurement.

Closest works:
- STEPQuant, https://arxiv.org/abs/2609.38169 (2026-09), §3.2 Eq. 8: minimize Σ L_u d_u(b_u) subject to Σ n_u b_u ≤ b̄ Σ n_u, with L_u = Σ exp(2jℓ_u) built from each head's mean log retention. This is a lifetime-weighted (forgetting-weighted) fixed per-head allocation. Differs at step 1 (lifetime proxy, not answer tests) and step 2 (weighted cost, not a cap). Table 1: 27B reaches FP32 at 4.62 bits.
- GGA+PW, https://arxiv.org/abs/2610.39931 (2026-10): "allocate head bit widths under a model-wide mixed-precision budget", with residuals weighted by squared gradients of future LM loss. This already favors widths by downstream effect. Differs at step 1: calibration loss, not band tests; "allocated across the entire model", with no band constraint.
- Cannot Forget, Cannot Stop, https://arxiv.org/abs/2612.29580 (2026-12), §4.3 Table 1: "Keeping the slowest 10% in fp32 removes most of the degradation, whereas keeping a random 10% in fp32 removes none" (88 % [77, 99] of excess budget hits). Heads are chosen by lost updates, not by layer. Only 16/32-bit formats tested.
- DAMP, arXiv:2608.27513 (2026-08), abstract only: "jointly considers quantization error and decay-based error retention". Channel level, FP16/INT8, 9.9 bits.
- QBitDelta (Research Square rs-12098009): seen only in a search snippet; the page would not open. Per that snippet: retention- and query-aware fixed per-head bits, −66 % KL vs uniform INT4.

Ids from the files:
2610.39931 part (step 1: loss gradient, no bands) | 2609.38169 part (step 2: lifetime weight in place of a cap) | 2608.27513 part (channel level, ≥8-bit) | 2612.29580 part (slow-head protection, 16-bit only) | 2609.30950 part (Gramian weights, NLL) | 2610.15139 / NeurIPS2026:173810 part (learned per-layer allocation collapses to the first layers and is worth nothing at 32K) | 2612.28739 FastRebase part (per-head rank, not bits) | 2611.07552 SPARE part (per-head rank) | 2609.04434, 2612.23920, 2612.21548 part (step 1: answer tests locate memory roles, no allocation) | 2611.38968 different (uniform widths) | 2612.07603 different (FP32 active slot) | 2610.15709 different (rounding rule) | 2609.04098 different (weights) | 2208.11580 OBC part (budgeted DP solver) | 2607.00908 TASA part (task vs PPL layer ranks, weights) | 2611.37751 RTAQ part (protects components active before </think>, MoE weights) | 2608.30386 DASC different | github inside-deltanet part (layer half-life, no quantization) | 2502.04420, 2610.25431 different (KV).

Is the need real (from what I opened): yes. Hybrid serving (Qwen3.5 in vLLM) runs BF16 or FP32 state today. Research allocators come close at 9B/27B but leave about 5.7 pt at 4B with 4-bit state. vLLM's BF16 default alone costs up to 9.2 pt (2612.29580). One warning: 2610.15139 found learned per-layer allocation no better than dropping the state at 32K. So band choices need a held-out check.

The plan must compare with GGA+PW-S8 at the same nominal 4-bit budget, including the window bytes. It should also run STEPQuant's lifetime allocation and the simple "slowest-decay heads at high width" rule as controls.

Opened in full text: STEPQuant, GGA, Cannot Forget (each read only through the first 100k characters). DAMP was abstract only. The other ids were judged from the on-file notes.
```

Sources:
- [STEPQuant (arXiv:2609.38169)](https://arxiv.org/abs/2609.38169)
- [GGA + Pure-Write Sliding Windows (arXiv:2610.39931)](https://arxiv.org/abs/2610.39931)
- [Cannot Forget, Cannot Stop (arXiv:2612.29580)](https://arxiv.org/abs/2612.29580)
- [DAMP (arXiv:2608.27513)](https://arxiv.org/abs/2608.27513)
- [QBitDelta (Research Square)](https://www.researchsquare.com/article/rs-12098009/v1)
- [Low-Bit Recurrent States in Hybrid Language Models (arXiv:2609.30950)](https://arxiv.org/pdf/2609.30950)
- [Joint KV-Cache and Recurrent-State Quantization (arXiv:2611.38968)](https://arxiv.org/pdf/2611.38968)

