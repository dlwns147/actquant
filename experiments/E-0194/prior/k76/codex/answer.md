```text
VERDICT: GO
Whether fixing the tightest plan’s low-bit heads across caps and reallocating state at reasoning exit improves naturally completed accuracy at equal measured peak memory remains open, size unknown.

Closest published work

[1] https://arxiv.org/pdf/2611.38968 (2026-11), §3, Eq.14
“use uniform group quantization within each memory and leave the composition with intra-memory schemes to future work.”
Already optimizes the joint KV/state split by length. No head allocation or within-generation replanning.

[2] https://arxiv.org/pdf/2610.39931 (2026-10), §4, Appendix B
“deployment directly uses the frozen pivot set and bit-width table”
Already predicts head damage and solves global allocation. Table 2 assigns 369/215/0 INT2 heads at nominal 4/5/6 bits on 4B. Cross-budget freezing would change those decisions.

[3] https://arxiv.org/pdf/2505.18610 (2025-05), §3.1
“Once the memory budget is fully utilized, we apply a bit-width shrinking strategy”
Already supplies the pressure trigger and sensitivity allocation for KV alone.

[4] https://arxiv.org/pdf/2607.16892 (2026-07), Remark 3
“the optimal quantile rises, leading to more conservative reservation.”
Already reserves KV against uncertain output length using asymmetric costs. No reasoning-exit state exchange.

[5] https://arxiv.org/html/2510.01290v1 (2025-10), §3.2
“allocates precision to tokens according to thought importance”
Already conditions compression on reasoning structure, acting on KV tokens.

File IDs (* listing only)

2611.38968 part — joint static frontier
2610.39931 part — per-budget head optimization
2505.18610 part — pressure-triggered KV
2505.18610v2 part — same method
2607.16892 part — output reservation
2510.01290 part — thought-conditioned precision
2608.27513 part — fixed high-risk channels
2610.18642 part — offline KV allocation
2609.38169* part — write-error propagation
2609.30950* part — Gramian damage
2611.07552* part — head ranks
2612.28739* part — adaptive basis, fixed ranks
2610.36617* part — spectral rank allocation
2612.12939* part — horizon-sensitive pruning
2608.30386* different — checkpoint compression
2612.07603* different — inactive slots
2612.17776* different — prefix reuse
2611.26153* different — migration scheduling
2605.18475* part — reusable weight preferences
2607.23047* part — cross-budget sensitivity
2608.30564* different — MoE weights
2611.35589* part — Fisher allocation
2612.21564* part — coupled residual bits
2603.08727* part — online KV demotion
2612.18060* part — pressure-driven reclamation
2609.33536* part — temporary KV fidelity
2612.14202* part — mixed KV serving
2609.07966* part — per-request configuration
2609.02029* part — hybrid KV residency
2611.10096* part — coordinated KV precision
2610.25431* different — retained token counts
2605.08317* part — rate-distortion eviction
2605.06675* part — KV rate allocation
2502.04420* part — layer sensitivity
2506.08018* part — gradient KV sensitivity
2608.07855* part — transition-triggered compression
2607.05316* part — remaining-length prediction
2603.10335* part — reasoning-length prediction
2609.03633* different — forced reasoning exit
2611.40077 different — modifies forgetting
2402.02750 different — underlying KV codec

Need and comparison

Hybrid serving has a real problem. [1] §6.6 reports GSM8K 60.0% BF16, 59.5% KV4, 34.5% state8. Compare against independently optimized GGA+PW at each cap combined with progressive KV and a calibrated joint frontier. Factorially disable freezing and exit replanning. First check whether .50 makes every head INT2, rendering freezing indiscriminate.

Settings

Weights — [2] BF16, W4 transfer unknown.
Items — [2] fixed lists, 2–5 samples. Completion selection effect unknown.
Sampling inherited — [2] matches 1/.95/20. Engine unverified.
Cap/metric — [1] 4096 tokens, 48.5% BF16 exhaustion. [2] 100K plus repetition stopping.
Exact window — [3] additionally protects first token, isolated effect unknown.
KV — https://arxiv.org/pdf/2402.02750 Table 5, group 32→128 costs 3.48 GSM8K points.
State/G — [2] retains 32 FP16 pivots. PW8 costs 1.03125 bits/value, adds 18.91 points at @4.
Correction inherited — clip .5, λ .05 unverified.
Forgetting — https://arxiv.org/pdf/2611.40077 Table 3, doubled decay shortens thinking 11.7–18.6%.
N — [3] 16→8→4→2 with calibrated scaling, port loss unknown.
S — [1] feedback adds 16 bits/value, raises state6 by 45.5 points.

ThinKV unversioned PDF failed. Versioned HTML opened.
```