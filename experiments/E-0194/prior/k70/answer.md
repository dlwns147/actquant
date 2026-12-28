# Codex: GO
```text
VERDICT: GO
Whether pricing repeated writeback separately at each width improves naturally completed correct answers under a shared state/KV byte cap remains unmeasured. Size unknown.

Closest work

[STEPQuant](https://arxiv.org/pdf/2609.38169), Sep 2026, §3 Eq.8. “This objective accounts for both the magnitude of quantization error and how long it persists through subsequent updates.” Appendix B.5 even replays captured inputs. But allocation multiplies candidate distortion by a width-independent gate lifetime. Replay diagnoses accumulation rather than setting prices.

[Low-Bit Recurrent States](https://arxiv.org/pdf/2609.30950), Sep 2026, p.3. “the model overestimates the gain over uniform four-bit allocation by 1.7–2.6 times.” Derives steady-state readout distortion and allocates bits. Its independent-noise approximation fails quantitatively at low widths.

[GGA+PW](https://arxiv.org/pdf/2610.39931), Oct 2026, §4 Eq.8. “On an unquantized calibration trajectory, we use the next-token language-model loss”. Gradient-weighted snapshot errors determine widths. Appendix C injects once. Table 7 gives 69.83% versus STEP+PW 63.67% at 5.784 versus 5.790 bits/value.

[Quantizing Recurrent Language Models](https://arxiv.org/pdf/2611.01864), Nov 2026, §4.3. “Under repeated requantization, errors can reinforce or cancel one another.” Establishes the missing cross-terms, without allocating widths.

[Joint KV-Cache and Recurrent-State Quantization](https://arxiv.org/pdf/2611.38968), Nov 2026, §2. “leave the composition with intra-memory schemes to future work.” Measures a uniform-width joint grid.

Decision

Hybrid serving operators genuinely face this choice. Joint §6 reports Qwen3.5-4B GSM8K accuracy 60% BF16, 59.5% KV4, 34.5% state8, 3% KV2/state8. These are stakes, not estimated gains.

Compare against GGA+PW crossed with a calibrated KV allocator and optimized split, plus the uniform joint frontier. First measure reproducible width-order reversals on held-out writes, then their incremental answer gain at measured packed peak. Separate replay pricing from the optimizer.

Settings

Weights — STEP Tables 1/3, Qwen3.8 STEP@4 BF16 80.51%, AWQ4 78.98%.
Items — GGA §5 random fixed lists, no completion filter. Selection effect unknown.
Sampling — GGA §5 matches 1/.95/20. Engine inheritance unverified.
Cap — GGA Table 7 nominal four costs 5.784 actual equivalent bits.
Window — [Kitty](https://arxiv.org/pdf/2511.18643) Table 2 protects first 32, +8.28 points Qwen3-8B.
KV — [KIVI](https://arxiv.org/pdf/2402.02750) group32, group128 effect unknown.
State — GGA Table 1 PW8 adds 18.91 points. Inherited clip/.05 unverified.
Forgetting — [κ2](https://arxiv.org/pdf/2611.40077) Table 3 shortens thinking 11.7–18.6%.
PM — [Table 4](https://arxiv.org/pdf/2505.18610) 16→8→4→2, equivalent versus direct shift +26.25 points.
G — 32 FP16 pivots in paper, removal effect unknown.
S — feedback adds 45.5 points at state6, costs 16 extra bits.
Metric — GGA permits repetition stopping, 100K. Joint BF16 hits 4K 48.5%.

IDs († supplied listing only)
2609.38169 | part | gate lifetime times distortion
2609.30950 | part | stationary readout proxy
2610.39931 | part | gradient snapshot allocation
2611.01864 | part | correlated repeated rounding
2611.38968 | part | joint uniform grid
2608.27513 | part | decay-based precision
2610.15139† | part | endogenous scale feedback
NeurIPS2026-LCFM-173810† | part | same scale feedback
NeurIPS2026:173810† | part | same scale feedback
2610.15709† | part | protects writes
2609.39185† | part | temporally correlated rounding
2612.29580† | part | slow-head promotion
2611.12127† | part | persistent rounding changes stopping
2609.04490† | part | repeated writeback failure
2610.29545† | part | changes writeback interval
2610.39418† | part | alters state quantizer
2611.07552† | part | state covariance rank allocation
2612.28739† | part | spectral head ranks
2610.36617† | part | balanced rank allocation
2612.12939† | part | lifetime-adjusted pruning
2608.30386† | part | checkpoint lifetime
2609.33051† | different | retains full writes
2609.04098† | different | weight quantization
2612.07603† | different | active state exact
2611.36893† | different | checkpoint changes
2611.40077 | part | changes decay
2505.18610 | part | progressive KV allocation
2505.18610v2 | part | block sensitivity
2402.02750 | part | asymmetric KV codec
2511.18643 | part | precision and protected tokens
2605.06675† | part | separable rate distortion
2605.08317† | part | KV eviction and bits
2610.18642† | part | gradient KV prices
2612.22714† | part | query-weighted KV prices
2606.24033† | part | rotary bit allocation
2608.23599† | part | graded KV distortion
2502.04420† | part | layer precision search
2506.08018† | part | gradient layer precision
2512.19206† | part | query salience
2610.19605† | part | key-pair precision
2609.02029† | part | head residency
OpenReview:Ha1JYBbjAn† | part | head precision interactions
2612.21564† | part | calibrated loop residual bits
2611.10096† | part | coordinated KV allocation
2612.14202† | part | KV precision execution
2610.25431† | different | retained token search
2611.35589† | different | weight distortion allocation
2609.25916† | different | weight curvature
2605.18475† | different | model bit allocation
2608.15914† | different | unforced rounded dynamics

Sung–Kum (Dec 1995), simulation-based word-length optimization, search excerpts only. PDF rendering failed.
```

# Claude: GO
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

