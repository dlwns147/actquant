```
VERDICT: GO
Nobody has measured how much open-loop pricing (GGA Eq. 8 or STEPQuant L·d(b), both built from FP trajectories with a lifetime that does not depend on width) loses against a closed-loop price whose lifetime depends on width, when state heads and KV heads share one cap. Size unknown, so measuring it comes first: same-cap GGA+PW vs ours, and rank agreement of the two prices.

Closest works (all full text except 2609.30820):
- GGA+PW, arxiv.org/abs/2610.39931 (2026-10). §4.2.2 Eq. 7: "ΔS^(b)=Q_b^STEP(S^FP)−S^FP". Gradients come from "an unquantized calibration trajectory" (§4.2.1). Persistence enters only through the FP adjoint ("includes the forgetting term"). App. B.5 leaves out the KV caches. Shares: per-head price = residual × read sensitivity, plus DP. Differs at: the residual is open-loop, the lifetime is FP, there is no KV.
- STEPQuant, arxiv.org/abs/2609.38169 (2026-09). §3.2 Eq. 7–8: "min Σ L_u d_u(b_u)", "L_u=Σ exp(2jℓ_u)", with ℓ_u = mean log gate. Shares the core of noise per write × survival. Differs at: survival comes from gates only, not from width (Spearman 0.80 between half-life and INT6 error), and the budget covers state only.
- LoReS, arxiv.org/abs/2611.01864 (2026-11). §4.3 Prop. 3: RTN cross terms "vanish in expectation" under SR. §4.2: the slowest-decaying half of heads goes to INT6. Tables 4–5 are monotone in width. Differs at: no claim that fewer bits can mean less error, and no KV.
- Joint KV+state, arxiv.org/abs/2611.38968 (2026-11). §4.3: "the stored state freezes while the model keeps proposing changes" (width changes the lifetime). §2: "uniform group quantization within each memory"; "mixed precision … future work". Differs at: uniform widths only.
- 2609.30820 (abstract only): an accumulated-Hessian fix for "calibration blindness", in looped transformers. Same point that one-step calibration misses feedback; not state or KV.

On-file ids:
2610.39931 part (open-loop step) | 2609.38169 part (lifetime independent of width) | 2611.01864 part (monotone, no KV) | 2611.38968 part (uniform) | 2609.30950 part (Gramian decay weights, simulated storage) | 2610.15139 different (scale feedback, per layer) | 2612.29580 part (slow heads in fp32, bf16 only) | 2608.15914 part (rounding makes the origin absorbing; toy system only) | 2609.04098 different (no allocation) | 1901.06588 part (swamping, i.i.d. addends) | 2610.15709 different (rounding rule) | 2505.18610 PM-KVQ different (KV only).

Need: real. GDN-hybrid serving with a per-sequence cap. The only state allocators today are GGA/STEP; KV is chosen separately (PM-KVQ) or by a uniform grid (2611.38968).

Strongest baseline: GGA+PW with DP at the bytes left beside low-bit KV (your arm G), plus the uniform-pair grid (arm S).

Settings:
- PW FP8 queue of 8: as in 2610.39931 PW-S8. Inherited, same.
- Width menu: GGA uses {2,4,6,8}; yours 8 to 2. Small.
- Error feedback: 2611.38968 raises 6-bit GSM8K from .105 to .560 and 4-bit from .045 to .345. Left out of S, with its cost charged. Large effect.
- FP16 pivots: STEPQuant protects 1.39% of heads for +6.70 points at 4 bit. Not in any arm.
- PM-KVQ: the paper uses 16>8>4>2 and keeps the first token exact; you use 4>3>2 with no exact first token.
- Clip .5 / lambda .05 (inherited), sampling (OPEN) and the exact window: no published value seen.
- Others (W4 AWQ, items, metric, Hadamard KIVI): not set otherwise by any work I opened.
```

I saw only the 2609.30820 abstract. In the GGA, LoReS and STEPQuant pages I did not read the last 20–45K characters, which hold STEPQuant's calibration appendix C.2. From near_rest.md I read lines 1–72 in full and the rest by keyword search only.

Sources: [2610.39931](https://arxiv.org/html/2610.39931v1), [2609.38169](https://arxiv.org/html/2609.38169v1), [2611.01864](https://arxiv.org/html/2611.01864v1), [2611.38968](https://arxiv.org/html/2611.38968v1), [2609.30820](https://arxiv.org/abs/2609.30820), [2610.15139](https://arxiv.org/pdf/2610.15139), [2609.30950](https://arxiv.org/pdf/2609.30950)
