## K2: do state buffers fix the same rounding bias that a free Weyl dither fixes?

**Nearest published results**
- **arXiv:2609.39185 (Weyl dither).** The abstract says that round-to-nearest (RTN) error "grows over long generations" and that golden-ratio Weyl dither beats stochastic rounding everywhere "at no extra cost." The candidate also says the paper reports that rounding only every 8th write "largely removes the Weyl advantage on hybrids"; I could not check that line because the abstract page does not mention it. If it holds, half of the substitution claim is already published: dither adds little on top of buffering. Only the other half is open: does a buffer add anything on top of dither?
- **PACE (2610.29545).** It says "rounding less often reduces the error that accumulates," without saying whether that error is biased or unbiased. The candidate's "unbiased error per rounding" rival is a reading of PACE, not something PACE claims.
- **PW (2610.39931).** It credits its gain to keeping recent writes in high precision (FP8). The abstract has no ablation of the rounding rule and no error-feedback arm.

**Nearest internal work**
- C-0151 / E-0063 / E-0064 (zero-byte Weyl rounding vs error feedback; E-0064 closed HOLD on 4B, audit pass). This candidate has the same mechanism (RTN drops updates smaller than half a step; a zero-byte rule fixes it) with a different comparator. E-0064 never ran a buffer arm or the PW+Weyl cross term. By the merge rule, a prediction the parent did not test is not a MERGE.
- E-0054 (S8 0.380 → S8+EF 0.610, FP 0.585).

**Case against**
1. **The main estimand is close to settled already, in the win direction.** E-0063 gives Weyl ≈ EF ≫ RTN (18 vs 19 vs 4 of 40). E-0054 gives EF on top of S8 a +23 pp gain, ending above FP. If "S8" there is PW-S8, the buffer left most of the bias in place, and Weyl's closure fraction C should come out at or above 1. So C ≥ 0.7 is not a risky prediction. This also contradicts the stated hypothesis that buffering "mostly removes the bias." The two readings cannot both hold, and the records here don't say whether E-0054's "S8" means PW-S8 or an 8-bit state.
2. **The interaction term, the only new part, is limited by headroom.** If Weyl alone is near FP (EF+S8 already beats FP in E-0054), then PW+Weyl − Weyl ≤ 3 pp holds because there is no room left, not because of the mechanism.
3. **The win rule can pass without evidence.** It accepts "≤ 0.03 with the CI including 0," which is absence of evidence: with a paired SE of about 0.03, a true +5 pp buffer benefit passes often. It needs an equivalence bound (upper 95% ≤ margin). There is also a 3–10 pp gray zone where neither WIN nor KILL fires.
4. **The rival is partly a strawman.** "Weyl doubles per-write MSE, so it closes little" is not anyone's published prediction; 2609.39185 already shows the opposite. The rival that matters is PW's recent-precision account: exact recent writes help attention-like reads of recent tokens no matter how the old state is rounded. That rival predicts a positive PW+Weyl − Weyl, concentrated early in decoding and in short-time-constant heads. The candidate lists that per-head and early-decoding signature but does not register it as a decision criterion.
5. **The denominator is unknown.** The 19-point gap is a seven-task macro, not GSM8K at GGA@44 on 4B. If PW-S8 − RTN on GSM8K is under about 0.15, the SE of C exceeds 0.2 and the test cannot decide. E-0064 closing HOLD on 4B is a warning that 4B effects may be small.

**If it wins:** zero-byte low-discrepancy rounding of GDN state matches a published FP8 recent-write buffer at about 1 bit per value less. Buffers in state quantizers would then be shown to fix rounding bias, not recency. That is a real design change for PACE / PW / serving kernels, but it is mainly a head-to-head on top of a published Weyl paper that already frames buffering and dither as substitutes. I rate it moderate, not strong.

**If it loses:** buffers fix something besides bias (recency), and T-4 keeps a buffered codec. That is informative.

**Missing facts that need data (some are likely already in the E-0064 / E-0054 records)**
- (a) On 4B GSM8K at GGA@44, the size of PW-S8 − RTN. It must be ≥ 0.15 for the precision claimed.
- (b) FP − Weyl headroom. It must be ≥ about 3 paired SEs, or the interaction cannot be told apart from the ceiling.
- (c) What "S8" means in E-0054. If it is PW-S8, the bias hypothesis is already contradicted and the question becomes "PW adds what on top of Weyl."

**Revisions to make before PASS**
- Make the interaction the primary estimand, with an equivalence bound.
- Register PW's recency signature (early-decode and short-time-constant heads) as the discriminating test.
- Reuse the RTN and Weyl arms already run for E-0064 on 4B.

```gate
gate:
- {id: "K2", verdict: PARK, class: moderate, pattern: "strawman-rival", parent: "C-0151 / E-0064 (Weyl vs EF; tested no buffer arm and no PW+Weyl interaction, so not a MERGE)", nearest: "arXiv:2609.39185 (Weyl > SR; every-8th-write rounding reportedly removes the Weyl advantage), arXiv:2610.39931 (PW-S8 recent FP8 writes), arXiv:2610.29545 (PACE rounding frequency); E-0063, E-0054, E-0064", reason: "Primary C>=0.7 is near-implied by E-0063 (Weyl~EF>>RTN) plus E-0054 (EF on S8 adds +23pp, above FP), so it barely risks anything. The only new term (PW+Weyl - Weyl) is ceiling-bounded if Weyl is already near FP, and its win rule ('CI includes 0') is absence of evidence with a 3-10pp gray zone. The rival is a strawman (MSE doubling); the real rival, PW's recent-write precision, predicts an early-decode / short-time-constant-head signature that is not registered. Missing facts: GSM8K PW-S8-RTN gap at GGA@44 on 4B (>=0.15 needed), FP-Weyl headroom (>=3 paired SE), and whether E-0054's S8 is PW-S8 (if so, the bias hypothesis is already contradicted). Revise: interaction as primary with an equivalence bound, recency signature as the discriminator, reuse E-0064's RTN/Weyl 4B arms.", contribution: "Zero-byte low-discrepancy rounding of GDN recurrent state matches a published FP8 recent-write buffer (PW-S8) at about one bit per value less, showing state buffers fix rounding bias rather than recency, so buffered state codecs and their kernels can be dropped."}
```
