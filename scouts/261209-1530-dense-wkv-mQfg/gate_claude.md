I've reviewed all three candidates. One is worth keeping, but only once two pieces of evidence are in; the other two should be rejected.

- **K1 (PARK, moderate):** it is the only real question in the batch. It cannot be settled until the running experiment E-0067 reports and a fixed-width Weyl-6 implementation check is done.
- **K2 (REJECT, incremental):** a measurement with no metric behind it, aimed at a minority of errors.
- **K3 (REJECT, incremental):** it splits an already-weak, parked effect into two routes, and the test is too imprecise to tell them apart.

## K1: rounding bias and scale-state feedback in a quantized GDN state

**Nearest published result**
- arXiv:2610.15139, abstract: tying the quantizer scale to a full-precision reference "recovers only 1.8 of the 5.4 nats lost," and the abstract calls the remaining loss "resolution-dependent".
- So the paper behind the second mechanism already gives the leftover 3.6 nats to the precision-floor rival (R1), not to bias. The candidate's claim that "its 3.6 unexplained nats are what this hypothesis assigns to bias" contradicts its own source.
- That is acceptable as something to test. It is not support for the hypothesis. One caveat: the paper's statement is about INT4, and K1 tests 6 bits.
- arXiv:2609.39185 (as summarised in the candidate) shows Weyl dither keeps error bounded only for a non-decaying state. In GDN the gating decay already bounds RTN drift, so the bias term is weaker in GDN than the theory assumes.

**Nearest internal records**
- C-0151 and E-0063/E-0064 (Weyl vs error feedback at 8 bits; E-0064 is on HOLD).
- C-0153 / E-0067, currently running: Weyl dither vs buffered state codecs at about 4–5 bits. This is the same question one step lower in bits.
- G-0169: at ≤4-bit state the model gives malformed answers, not wrong records.

**Case against**
1. **The anomaly is weak.** It rests on one dev result, n=40, at *mixed* 6/7-bit widths. Mixed widths are among the very implementation pitfalls the candidate lists. If a fixed-width Weyl-6 with a float64 phase does not loop, the second mechanism has nothing to explain. The candidate concedes this ("reduces to R3"), and E-0067 may answer it before K1 runs.
2. **Wording-only risk on the second mechanism.** A dynamic absmax scale computed from the already-perturbed state is ordinary error propagation through the scale. It needs a prediction that differs from "a calibrated scale clips less or wastes less range". The 2×2 interaction prediction does supply one, so the risk is real but survivable.
3. **The stakes are moderate.** Going from 8 to 6 bits saves 25% of state bytes. That only matters in the high-batch regime the memory model identifies.

**What answering it would change**
- If it wins: "GDN state quantization failures split into a rounding-bias term and a scale-feedback term. Fixing both at zero bytes makes a 6-bit state match FP32 at fewer bytes than error-feedback, windowed (LeapQuant) or pivot (PACE) quantizers." That is a real, non-incremental result for T-4.
- If it loses: R1 or R2 decides the state menu. Both outcomes drive an action, so it is not `cannot-fail`.

**Can the test decide?** Yes. At n=300 paired, the noise is about 0.02–0.03, against a 0.05 vs 0.15 separation. The comparators (PACE48 / LeapQuant at matched bytes) are the strongest available.

**Verdict: PARK.** The persistent-scale factor was never tested in C-0153, so it is not a merge. It is parked on two data facts:
- (a) E-0067's Weyl result at about 4–5 bits;
- (b) a fixed-width Weyl-6/7 dev run with a float64 phase, to confirm the looping is real.

If both show Weyl failing below 8 bits, run K1, ideally as the persistent-scale arm next to C-0153.

## K2: does quantization make the model switch records mid-copy?

**Nearest internal records**
- E-0029: 143 of 1,586 failures (about 9%) are splices.
- C-0144 and C-0148 (refuted), G-0167 (targeted key restores recover ≤26% of copy divergences), G-0005 and G-0019 (copy-selectivity metrics failed).
- That is the T-1 copy-error line, and it is already heavily graveyarded.

**Nearest published result:** the content-cued jump is ordinary induction-head behaviour: a repeated substring cues whatever follows it in context. FP16 is expected to show the signed relocation effect too. The question is only whether quantization *adds* to it.

**Case against (`measurement-only`, `peripheral`)**
- Its own contribution sentence ends at "an allocator needs to preserve source identity". It names no metric, and no way of turning a teacher-forced splice probe into a selection score.
- It targets at most about 9% of json_kv failures, one task of the eight-family macro.
- Even a clean positive changes no allocation without the long chain of calibration and locked-selection steps its own win rule lists.
- Earlier copy-fidelity metrics built on the same events all failed (G-0005, G-0019).

**Verdict: REJECT.** It needs a metric derived from the mechanism, tested against knapsack and grid, to come back.

## K3: does a wrong record come from the stored key or the query that reads it?

**Nearest published result:** arXiv:2611.01909, abstract: "linear attention constructs the query while softmax attention performs the lookup". Transplanting the final-position representation redirects retrieval in 0.97–0.99 of cases. The published account already predicts the query route wins.

**Nearest internal records**
- C-0149 (parked): producer-weight restore vs K-cache upgrade.
- E-0058 (kill): restoring the GDN producer rows nets +4 of 200, while K2→K8 nets +14 of 200.
- C-0145 (refuted): the address-chain account for wrong records.
- G-0164: wrong records are rare.

**Case against (`split`, `measurement-only`)**
- It splits C-0149's weight-restore effect into key and query routes. That effect is the one E-0058 already found to be small and two-sided, and much weaker than simply raising K bits.
- **The test cannot decide.** Full restoration moves the wrong-record rate by about 2 points in total. The design's half-width is 1.9–2.7 points against a 2-point threshold, so nearly every outcome lands in "inconclusive". Under the most likely outcome (query dominates, as published), it only confirms 2611.01909.
- Whichever route wins, the allocation action rests on an effect that E-0058 shows the K-cache upgrade already beats.

**Verdict: REJECT.**

```gate
gate:
- {id: "K1", verdict: PARK, class: moderate, pattern: "", parent: "", nearest: "arXiv:2610.15139 (abstract: pinning recovers 1.8/5.4 nats, remainder 'resolution-dependent', INT4); arXiv:2609.39185; C-0151/E-0063/E-0064 (hold); C-0153/E-0067 (running, Weyl vs buffered at ~4-5b); G-0169", reason: "Only real question in the batch. The persistent-scale x dither interaction is a term no internal claim tested, so not a MERGE. Its anomaly (Weyl fails below 8 bits) rests on n=40 at mixed 6/7 widths, itself a listed Weyl pitfall, and 2610.15139 attributes its leftover nats to resolution (R1), not bias. Missing data: (a) E-0067's Weyl result at ~4-5 bits, (b) a fixed-width Weyl-6/7 dev run with float64 phase confirming the looping. If both show Weyl failing below 8 bits, run K1 as the persistent-scale arm next to C-0153; if not, the question reduces to R3 and dies.", contribution: "GDN recurrent-state quantization failure splits into a rounding-bias term and a scale-state feedback term; fixing both at zero bytes makes a 6-bit state match FP32 on reasoning termination at fewer bytes than error-feedback, LeapQuant or PACE."}
- {id: "K2", verdict: REJECT, class: incremental, pattern: "measurement-only", parent: "", nearest: "E-0029 (143/1586 splices); C-0144, C-0148 refuted; G-0167; G-0005, G-0019; induction-head content-cued copying; arXiv:2610.26722", reason: "No metric or method follows: the contribution stops at 'an allocator should preserve source identity', and the copy-fidelity metrics built on the same events all failed. Targets about 9% of json_kv failures, one task of eight. FP16 is expected to show the same content-cued jump, so even a positive quantization-excess effect needs the whole calibration and locked-selection chain before it changes any pick.", contribution: "Quantization increases content-cued record switching after a correct opening (no allocation consequence specified)."}
- {id: "K3", verdict: REJECT, class: incremental, pattern: "split", parent: "C-0149 (parked; producer-weight restore vs K-cache upgrade, wrong-record rescue)", nearest: "arXiv:2611.01909 (linear attention builds the query; transplant redirects 0.97-0.99); E-0058 kill (producer restore net +4/200 vs K2->K8 net +14/200); C-0145 refuted; G-0164", reason: "Splits C-0149's weight-restore effect, already small and two-sided in E-0058, into key vs query routes. The total effect to split is about 2 pp and the design's half-width (1.9-2.7 pp) brackets the 2-pp threshold, so most outcomes are inconclusive. The likely outcome (query dominates) only confirms 2611.01909, and either route leaves the allocation decision with the K-bit upgrade E-0058 already favours.", contribution: "Which route (stored key vs reader query) carries W4 GDN-induced wrong records: a diagnostic of an effect smaller than the K-bit alternative."}
```
