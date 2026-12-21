**Continue with DONOR.** The preregistered decision holds. The important correction is that D1 establishes the cost of the donor package, but does not establish that the damage resides in past state or KV.

### Independent recomputation

I checked all 960 raw continuation rows, the four identical specification hashes, the width-plan hashes, and the analysis code. The reported primary effects and confidence intervals agree with independent paired calculations.

| Capped histories | MATH no-stop /24 | Zebra no-stop /24 | Rescue, pp |
|---|---:|---:|---:|
| R0 | 20 | 12 | — |
| Rall | 10 | 3 | +39.6 |
| RJ | 10 | 7 | +31.2 |
| W+ | 10 | 6 | +33.3 |
| Wc | 19 | 14 | −2.1 |
| Weq | 21 | 11 | 0.0 |

The W+ improvement and its cancellation under Weq both appear on each task. W+ recovers 16/19 = 84.2% of the Rall improvement. The direct paired Weq versus W+ loss is **33.3 pp [18.8, 50.0]**.

Three qualifications matter for the next decision.

- **Past damage remains unresolved.** The appropriate comparison holds W+ fixed. Under Rall, Weq versus W+ differs by only 1/48 = 2.1 pp [−10.4, 14.6]. Comparing Weq+Rall against HX+Rall also changes the recipient widths.
- **The donor package includes 12 three-bit heads**, alongside 47 six-bit and 16 eight-bit heads. The result cannot yet be attributed exclusively to high-width heads.
- **Finished-history safety is inconclusive.** Rall has observed harm of +3.1 pp [−6.2, 12.5]. No significant harm was detected, but meaningful harm remains compatible with the sample.

The parity and independence checks reproduce, including the 18–191-token stored-history prefix range. These gates support the internal comparison. Generalization beyond the selected histories remains a separate question.

The already-submitted S06 donor experiment is the right next measurement. Its matched W+ and Weq arms isolate the effect remaining when donor-layer quantization stops at p1. Use the frozen decision thresholds in `results/d1/prereg_donor.md:7–14`. The two decisive jobs cost approximately 0.62 GPU-hours combined, already included in the six-job follow-up.

```text
learned: W+ recovers 84.2% of Rall rescue on this panel. The complete donor package eliminates that gain on both tasks. Past-state attribution and individual donor responsibility remain unresolved.
next: Continue DONOR using the matched W+ versus Weq S06 comparison. Hold conclusions about past damage and finished-history safety.
evidence: E-0184/out/d1{HX,Wp,Wc,Weq}_00.jsonl:1–240; code/ana_d1_184.py:7–18; code/mkw184.py:34–47; results/d1/plansdon184.json:2–7. QC no-stop counts 32,13,17,16,33,32 out of 48 for R0,Rall,RJ,W+,Wc,Weq. W+ rescue 16/48; direct donor loss 16/48; matched Rall donor loss 1/48.
settle_by: Already-submitted dnWp and dnWeq S06 pair, approximately 0.62 GPU-h. Require replicated loss ≥10 pp with CI excluding zero. Past contribution ≥half the loss with CI excluding zero supports past damage; a null past interval with ≥half the loss removed supports future damage; otherwise mixed.
verdict: consistent
level: recomputed
```