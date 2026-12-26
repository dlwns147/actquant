I've finished checking the closest papers.

```
VERDICT: GO
No paper I found picks the next downgrade during generation, under one cap, across both recurrent-state heads and KV blocks, by damage over the tokens still to come per byte freed; how much accuracy that adds over a good static split is unknown (nobody has measured it), so measuring it is the first step.

Closest works
- DAMP, arXiv:2608.27513 (2026-08), HTML §5.1 Eq.15: C_u = E_cal[e_{t,u}(1+Σ_{j=1}^{H} Π a²)], H=256 (§6.1), and "selected indices remain fixed throughout inference." It has the decay-weighted, finite-horizon error, but H is fixed and the plan is static and covers the state only. Differs at: n = tokens left, runtime choice, KV included.
- Low-Bit Recurrent States, arXiv:2609.30950 (2026-09), §2 Eq.2: Γ_i = (1/C)Σ_{ℓ≥1}E[(Φ_ℓᵀq)²], closed form ρ/(C·expm1(2s)). Decay estimates are online (EMA over 64 tokens), but the horizon is infinite and the KV budget is never mentioned. Differs at: finite remaining n, KV.
- STEPQuant, arXiv:2609.38169 (2026-09), §3.2: L_u = Σ_{j<H} exp(2jℓ_u), allocation "determined during offline calibration and fixed." It also says long-lived units get more bits, the opposite of our late-generation prediction. App. B was cut off when I read it.
- Joint KV/State Quantization, arXiv:2611.38968 (2026-11), §4.5/§7.1: one shared budget, but uniform fixed widths. "The two memories can be allocated almost independently" (interaction ≈3% of loss). It has no per-head or online variant. This is the main risk to the gain.
- Downshift, arXiv:2612.18060 (2026-12): demotes requests at runtime when memory runs short, using a layer order "calibrated offline based on the accuracy cost." It never mentions hybrid models or recurrent state. ARKV (2603.08727 §IV-F) and Gossamer (2611.29497 §III-D) also act at the cap, but rank by past attention, not damage per byte or future damage, and cover KV only.

Ids
2608.27513 part (horizon-weighted damage, static) | 2609.30950 part (online decay, infinite horizon) | 2609.38169 part (static) | 2611.38968 part (joint budget, static, uniform) | 2612.18060 part (runtime demotion, KV only) | 2603.08727 part (runtime at cap, KV only) | 2611.29497 part (utility controller, KV only) | 2612.07603 different (precision by running vs resting copy; listing only) | 2609.33536 different (fidelity switch, no damage model; notes only) | 2609.07966 different (choice made once at admission) | 2607.16184 different (weights vs KV) | 2612.28739 different (rank, static) | 2611.07552 different (rank, static) | 2610.15139 different (cause of failure, not allocation) | 2608.30386 different (static decay horizon; notes only) | 2607.05316 part (predicts tokens left, an input the method needs) | 2610.39931 seen in listing only (GGA+PW static plan) | 1901.06588 different

Is the need real?
Partly. Hybrid serving engines (SGLang/vLLM) keep state and KV pools at fixed sizes. Under pressure they preempt requests, or demote KV only, as Downshift does. Static splits like K4/S6+EF in 2611.38968 are what people use today. Nobody reports a run where state and KV compete for freed bytes in the middle of a trace.

Baseline to beat
Your best static per-head plan (GGA+PW) at the same measured peak memory, plus a Downshift-style KV-only demotion arm. Also check whether a plain 2611.38968-style order (KV loses bits first) already captures the gain.

Not opened
I could only read the DAMP and 2609.30950 PDFs through their HTML versions. I did not read the last 20% of Gossamer or the tail of Downshift. 2612.07603, 2609.33536 and 2608.30386 I know only from their notes and listings.
```

Sources: [DAMP](https://arxiv.org/html/2608.27513), [Low-Bit Recurrent States](https://arxiv.org/html/2609.30950v1), [STEPQuant](https://arxiv.org/html/2609.38169), [Joint KV/State](https://arxiv.org/html/2611.38968v1), [Downshift](https://arxiv.org/html/2612.18060), [ARKV](https://arxiv.org/html/2603.08727v1), [Gossamer](https://arxiv.org/html/2611.29497), [STATETIER](https://arxiv.org/pdf/2612.07603)
