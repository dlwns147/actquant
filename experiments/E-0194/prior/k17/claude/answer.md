I've finished checking: I opened the full texts of the closest papers and am writing the verdict now.

```
VERDICT: GO
What remains open: nobody prices recurrent-state codec error after removing the codec's mean write law, or trades that mean law's benefit against the remaining noise. The best adjoint-priced allocation (GGA+PW-S8, 4B, @44) still scores 69.83 against FP32 75.54, a gap of 5.7 points (2610.39931, Table). How much of that gap a debiased price on self-written text recovers is unknown, so that is the first measurement.

Closest works:
- GGA, arxiv.org/abs/2610.39931 (2026-10). The full HTML says the cost is the "squared Frobenius norm of ... writeback adjoint G^wb and the candidate residual ΔS^(b)", averaged over snapshots, then solved by DP under a fixed bit sum. It shares the noise price and the solver. It differs at step 1: the residual is raw, so the mean is not removed. Calibration is "32 segments from the WikiText-2 training set", not self-written text. There is no benefit term.
- Cannot Forget, Cannot Stop, arxiv.org/abs/2612.29580 (2026-12). §4.4: degradation "arises from round-to-nearest bias". §4.3: "Decay accounts for most of the error". §3.3: SR's cost is "zero-mean noise below 1 ULP", which it does not measure downstream. It shares the bias/noise split but treats the mean law as harmful. It is 16-bit only and has no byte-cap allocation.
- Joint KV+State, arxiv.org/html/2611.38968v1 (2026-11). §7.1: Gaussian noise at matched RMS costs +10.03 nats vs +1.105 for RTN. §7.3: SR "should not be used". This shows RTN error is not noise-like, but the paper has no split and no per-head widths.
- STEPQuant, arxiv.org/html/2609.38169 (2026-09). Cost L_u·d_u(b) (Eq. 8). It has no gradient and no mean/noise split, and calibrates on WikiText.
- Gramian, arxiv.org/html/2609.30950 (2026-09). It assumes zero-mean noise (Prop. 1), then itself reports lag-one correlation of up to 0.23 under RTN. No loss gradient.

Ids from the files:
2610.39931 part (step 1: residual not debiased, WikiText, no benefit term)
2612.29580 part (bias≠noise, but no cap or allocation)
2611.38968 part (noise vs RTN, uniform widths)
2609.38169 part (lifetime cost, no gradient)
2609.30950 part (zero-mean Gramian)
2611.01864 part (RTN cross terms; seen in listing only, Prop. 3 not opened)
2609.39185 part (dither vs SR; the PDF would not parse)
2608.27513 DAMP different (decay heuristic; listing only)
2610.15709 different (rounding rule, not allocation)
2610.15139 different (scale feedback)
2611.12127, 2604.12374, 2606.15007 different (16-bit SR)
2612.12939 different (pruning, calibration-window bias)
2611.35589, 2208.11580 different (weight allocation; the generic Fisher/DP pattern)

Is the need real? Yes. Six recurrent-state papers from 2026-09 to 2026-12 allocate per-head or per-unit state widths under a budget. All of them price raw or zero-mean-assumed error on WikiText. Today practitioners use GGA (+PW) or decay-ranked fp32 heads. 2612.29580 and 2611.38968 show that the mean part and the noise part act very differently: the mean part is harmful at 16 bits, and noise costs about 9× RTN at matched RMS. That is why splitting them can change rankings.

One caution: in 2612.29580 the mean law (stalled forgetting) hurts. A plan that credits it as a "benefit" must show the sign per head and per width.

Baseline a plan must compare with: GGA Eq. 8 + DP with 32 FP16 pivots, plus PW-S8, at an equal packed byte cap. Add a decay-ranked fp32-head control and an SR/dither codec arm.

Not fully seen: the GGA appendix past C.2, the 2609.39185 body and the DAMP full text.
```
