# Value gate: batch 261209-0900-hybrid-alloc-FwXU

The batch has one candidate, K3. I recommend PASS at class moderate, with two changes to make before preregistration. The derivation in its 4-bit arm is wrong as written.

Records I read: the folder has no `HISTORY.md` and no literature files, so I used the charter, theses, experiment index and claims/graveyard index. I also read the arXiv abstracts of 2609.39185 and 2611.38968.

## K3: does a zero-byte unbiased rounding rule (Weyl dither) recover what error feedback (EF) recovers on 8-bit GDN states?

### Nearest published results
- **arXiv:2609.39185 (Weyl dither paper).** It covers "Mamba-style and hybrid language models". It says RTN "discards small updates, its error keeps growing", "can look best in short evaluations" but falls behind over long generations, and that Weyl dither stays closer to full precision than SR. It does not test EF. Its abstract reports no task-level results and does not say the states are integers.
- **arXiv:2611.38968 (joint KV/state paper).** A noise-matched control shows RTN is "idempotent", which keeps state error well below the worst-case bound. Four-bit state costs about 1 nat on the Gated DeltaNet hybrids and nothing on Falcon-H1 (Mamba-2); the authors attribute the difference to the delta rule. An 8-bit state without EF drops GSM8K from 0.600 to 0.345.
- **What each predicts here.**
  - The Weyl paper predicts that RTN loses over long horizons and Weyl fixes it. That is the bias account, but its evidence is mostly from diagonal (Mamba-style) recurrences.
  - The joint paper says delta-rule states behave differently from Mamba-2 states. It predicts that RTN is benign apart from the 8-bit collapse, and that EF works because it carries the exact residual.
  - Neither paper decides between Weyl and EF on integer states in a delta-rule model.

### Nearest internal records
- **E-0054** (done, engineering): S8 0.380, S8+EF 0.610, fp 0.585 on Qwen3.5-4B. This is calibration only; it never tested a Weyl or unbiased-rounding arm. So it is **not a MERGE parent**.
- **G-0169 / E-0057**: at 4, 3 and 2 bits with state writeback, 96–100% of answers are malformed. The 4-bit arm uses teacher-forced NLL, so this does not block it. It does mean the 4-bit arm can only ever give an NLL result, never an accuracy result.
- **E-0049, E-0050, C-0146**: these are about bit allocation. They do not overlap with the rounding rule.

### Strongest case against
1. **Most of the 4-bit crossover arm is a re-measurement.** "RTN looks best short, falls behind long" is already the Weyl paper's claim. What the test adds is the position of the crossover. But the scaling law it registers is derived wrongly:
   - **The registered law is SR's, not Weyl's.** If RTN's bias error grows as T·δ and SR's random-walk error as s·√T, they cross at T\* ≈ (s/δ)². Weyl's error is bounded by C·s·(1+log T), so its crossover with RTN is at T\* ∝ (s/δ)·log T, which is roughly linear in s/δ.
   - **Consequence:** the rule "rank correlation with (s/δ)² < 0.5 → partial" would fire, or pass, for reasons neither account claims.
   - **Gating decay is missing.** With GDN's gating α < 1, RTN's dead zone also erases decay: the state freezes whenever (1−α)|S| < s/2. The bias derivation should include this.
2. **The new mechanism is not stated, though the hypothesis depends on it.** The C·s·log T bound for low-discrepancy dither needs the per-step errors to add up directly, as they do in a diagonal (or scalar) recurrence. In a delta rule, each step multiplies the carried error by a different matrix, (I − β k kᵀ), so the errors do not cancel the way the bound assumes. That is the only real reason the joint paper's "delta-rule is different" could beat the Weyl paper here. The hypothesis should say so, because it is what stops the bias-vs-noise contrast from being `wording-only`.
3. **The rival is partly a strawman as written.**
   - The variance figures (s²/6 against s²/12) describe SR, which the Weyl paper already beats in 15/15 cells.
   - The joint paper's noise-matched control used random noise, not a low-discrepancy sequence.
   - The rival that matters is the one in point 2: the delta-rule's changing transition matrices undo the dither's error cancellation. The candidate should register that one.
4. **The 8-bit denominator may shrink under the new scoring.** E-0054 counted capped outputs, and 2611.12127 says RTN state lengthens reasoning. With answers taken only from completed generations under a 4,096-token cap, the RTN-8 gap may grow or shrink, and the n=300 power was sized on a 0.23 gap.
   - This can be checked in the E-0054 per-item rows: rescore capped items as wrong and recompute the gap. Do it before locking. It is not a reason to PARK.
5. **Win and kill are not equally reachable.** With SE ≈ 0.15, a kill (upper bound < 0.5) needs R ≲ 0.2, while a win (lower bound ≥ 0.5) needs R ≳ 0.8. The middle band is wide, so a "partial" outcome is fairly likely. That is acceptable only because "partial" has an action attached (adopt neither rule). It is not `cannot-fail`: a win and a kill lead to different T-4 state quantizers.

### What changes if it wins or loses
- **If it wins:** on delta-rule hybrids, the integer-state collapse is RTN dropping updates smaller than half a step. A zero-byte dithered rounding rule removes it, so EF's stored residual is unnecessary.
- **If it loses:** the bias mechanism does not carry over to delta-rule states, and EF's benefit is not about unbiasedness.

Either way it settles a conflict between two published accounts and sets T-4's per-component state quantizer (CHARTER §2a survey). It is a quantizer-design finding, not an allocation method or metric. That is why the class is moderate rather than strong.

### Can the test decide?
- **Eligible units:** 1,319 GSM8K test items minus those used in E-0054, enough for 300.
- **Precision:** adequate for the win branch, marginal for the kill branch (point 5).
- **Matched cost:** the equal-byte EF-6+2 arm and the PACE-4/8 vs Weyl-6.44 arm (6.44 bits/value each) are honest comparisons against the strongest existing methods.
- **Budget:** about 25 A100-h, under the 64 GPU-h per-experiment cap.

### Required before preregistration
1. Re-derive the crossover for Weyl vs RTN, including gating decay, and register the scaling law the bias account actually predicts.
2. State the delta-rule rival (point 2) and its prediction.
3. Recompute the RTN-8 gap from E-0054's rows with capped outputs scored as wrong.

```gate
gate:
- {id: "K3", verdict: PASS, class: moderate, pattern: "", parent: "", nearest: "arXiv:2609.39185 (Weyl dither: RTN drops small updates, error keeps growing; looks best short, loses long; EF untested); arXiv:2611.38968 (RTN idempotent; delta-rule vs Mamba-2 difference; 8-bit no-EF GSM8K 0.600->0.345); E-0054 (S8 0.380 / S8+EF 0.610 / fp 0.585, calibration only); G-0169", reason: "No internal record tests a zero-byte unbiased rounding rule against EF on integer delta-rule states, and the two published accounts conflict exactly there; the equal-byte EF-6+2 and PACE-4/8 arms make it a matched-cost test. Before prereg: (1) the registered crossover law (s/delta)^2 is SR's random-walk crossover; Weyl's log-bounded error gives T* roughly proportional to (s/delta)*log T, and gating decay must enter the RTN dead-zone term; re-derive it or the partial branch fires for the wrong reason; (2) state the real rival mechanism: the delta-rule's step-varying (I - beta k k^T) transitions undo the low-discrepancy error cancellation that the Weyl bound assumes (diagonal recurrence), which is what separates this from the Weyl paper; (3) recompute the RTN-8 gap from E-0054 rows with capped outputs scored wrong, since the 0.23 gap that sizes n=300 credited capped outputs. The kill is reachable only if R is about 0.2 or less; accepted because the partial branch has a defined action.", contribution: "On delta-rule (GDN) hybrids, integer recurrent-state collapse under RTN is either a sub-step update-erasure bias that zero-byte dithered rounding removes, making error-feedback residual memory unnecessary, or it is not, which shows the dither guarantee fails under the delta rule's non-diagonal transitions and fixes EF/PACE as the state quantizer at matched bytes."}
```
