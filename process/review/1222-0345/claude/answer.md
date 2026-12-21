# Research review 1222-0345 (Claude)

## Recommendation

**Keep the Q9 accuracy run going, and in parallel measure a per-head (width × commit layout) read-error table by offline replay. Use it to re-allocate widths under Q9 and test that plan on the forced panel before the stage-2 verdict lands.**

Q9 (deferred commit inside the PW queue bytes) is the first equal-byte gain of the project's own in this period. Forced-window KL fell from 0.0213 to 0.0089 on T and from 0.0189 to 0.0100 on S, at exactly 6,997,856 B (`E-0187/results/stage1.json`, log 02:43). The accuracy contest is the right decisive test and is correctly gated.

But Q9 at fixed HX1017 widths is a codec change whose nearest prior is PACE's periodic write (E-0187 log 23:27, review v1 point 5). Under G-107/G-108 the deliverable is the width cost model. The stage-1 data shows where that model is missing:

- **Q9's gain depends strongly on width.** Per-head state-error ratio Q9/HX is 0.94 at 2 bit, 0.66 at 3, 0.46 at 4, 0.25 at 6, 0.13 at 8 (`heads187.json` T_Q9). 421 of 768 heads are 2-bit.
- **The queue-kept layout behaves differently.** D4 gives roughly flat ratios of 0.43–0.63, with 0.47 at 2 bit (T_D4). Q1 is 5.1x worse than HX at 2 bit (T_Q1).
- **My reading:** the PW queue is what protects 2-bit heads, and deferral is what protects wide heads. HX1017 was allocated for per-write encoding, so under Q9 the wide heads are now over-provisioned relative to the 2-bit heads.
- **PACE's law does not predict this.** Its retained-error law depends on decay only (`process/frontier.md` row 2), so a width-dependent deferral gain is a gap in the published law. This holds only if decay does not differ systematically across the width classes, which must be checked.

### Root cause this addresses

No one has measured how a given head's error responds to width or commit period. Every allocation inference in the last three days extrapolates across widths or across heads:

- The plan-level price test assumed error scales as 4^(b0−b) (E-0185 log 21:58). Check c1 already limits its rejection to "under the assumed width scaling only" (22:17).
- The empirical alternative was confounded by the plan's own allocation (22:11).
- The Q9 by-width ratios compare different heads, not one head at several widths.
- E-0186 r25 found error falling only 2–9x per 2 bits, instead of 16x, on the heads that carry 74–100 % of the energy. That was Nemotron under plain RTN, so it is suggestive only.

So prices cannot be selected or rejected cleanly, and "re-allocate under Q9" (step2.md's own follow-up) has no table to run on.

### The cheapest decisive test

1. **Build the table.** A GDN head's state recursion is closed given its recorded inputs, and value columns do not mix (E-0188 engine check, 02:07). Extend the hook187 reference shadow to carry each head at widths {2,3,4,6,8} in three layouts (HX per-write with queue, Q9, Q1) on the 55 forced histories. Record read error against the exact state.
2. **Validate with no free parameters.** At each head's own HX1017 width, the shadow must reproduce the measured stage-1 R0 and Q9 per-head errors.
3. **Test three laws on held-out histories, forecasts frozen first.** The laws are 4^−b, PACE's decay law, and a two-regime "swamping" law from floating-point summation: the ratio tends to 1/p when write size is well above the quantisation step and to 1 when below.
4. **Rerun the frozen plan-level rejection test** with the measured width response in place of 4^db.
5. **Re-price and re-allocate.** Run the allocator at 6,997,856 B with the measured Q9 response to get plan HXQ. Freeze which heads move and the predicted forced KL. Run HXQ, Q9 and HX on T40 + S15.

I estimate 3–6 GPU-h in total, but this is not costed from a profile. I did not confirm that `v` is in the saved records; if it is not, the table must be produced in-process.

### What each outcome changes

- **HXQ beats Q9 on forced KL in both strata and per-head forecasts hold:** the width × period price is the project's own cost model. Add HXQ as an arm on the stage-2 item sets.
- **Table validates but HXQ ≈ Q9:** allocation headroom at this budget is small. Move effort to the KL-to-accuracy link (caps versus finished-wrong).
- **Table fails validation:** per-head first-order costs are not usable, and cross-head interaction must be modelled first.

### Against the alternatives

- **Continuing only** (wait for stage 2, then re-allocate) costs about six hours. It also leaves nothing in hand if stage 2 is INCONCLUSIVE, which is plausible: the fresh primary set has a half-width of about 3.2 pp at 634 pairs (my arithmetic from the prereg's SD of 0.41) against a 2–5 pp expected gain (step2.md).
- **E-0188** (write-time correction toward the oracle read direction) is the strongest alternative, and I rank it second.
  - Its base is HX per-write residuals. Under Q9, commits are 0.109 per write with 5.9x the residual, so a correction would have to be redone on Q9 commits.
  - Causal and static bases already failed behaviourally: V gave about 0 KL (E-0185 22:11), static bases reach 0.83–0.90 of oracle capture (23:22), and the in-sample scalar optimum was 35.5 % (E-0188 01:46).
  - Its calibration is host-bound at 21 s per step (03:43).
  - After the speed fix, I would run its stage 1 on Q9-commit residuals as the primary base.

### One correction to make before stage-2 output

The PASS rule reads the "no task below −2 pp" guard on the point estimate of the 88 fresh MATH items (`prereg_s2.md` Addendum A). The prereg itself gives that set a half-width of 8–9 pp. By my estimate the guard fails by chance roughly one time in three with no true MATH effect. Read the MATH guard on all 730 MATH pairs, or as a CI bound.

Also note that the primary set is 86 % Zebra, so the pooled verdict is essentially a Zebra verdict.

## Progress

**Last six hours**

- E-0187 went from idea (23:25) to a frozen-scorer stage-1 pass (02:43), a fixed packed kernel, 546 fresh Zebra items, and a stage-2 gate launched (03:25). This is fast and well gated.
- The oracle circularity test passed, with cross/self 0.93–0.97 (E-0185 00:07).
- E-0186 showed the read-direction mechanism also holds in Mamba-2: X/F is 0.86 on Nemotron and 0.88 on Qwen, n = 4 each, in a simplified RTN harness (00:37, 00:58).
- E-0188 is built and calibrating; it has no result yet.

**What the last chosen direction established**

- Head-local read or energy prices fail the plan-level test, under the assumed scaling (E-0185 22:11).
- The Fisher failure stands, with a noise ceiling above 0.9, mainly across layers (22:11).
- FP-state headroom on dev is +8.3 pp [4.0, 12.6], split about half caps and half finished-wrong; MATH is mostly finished-wrong and Zebra mostly caps (22:21).

**Left open**

- What the across-layer weight is. No tested price sorts W+ against Wc.
- Whether forced-window KL predicts accuracy. Exact state on the 21 non-J layers raised non-termination by 8 pp (19:44), so the link is not monotone.
- Stage 2 is the first test of this for Q9.

## Uncertainties

- I read E-0185 to E-0188 and the process files. For E-0179 to E-0184 I relied on `last.md` and cross-references only.
- I ran no new literature search. PACE as nearest prior comes from the project's frontier file.
- I did not check the origin of the incumbent per-head costs (p69). If they are gradient- or accuracy-derived, HXQ needs another layer weight to count as "ours".
- The two-regime law is my hypothesis from the by-width ratios and E-0186 r25. It is untested on the deployed quad codec.

```review
direction: {next: "Let the Q9 stage-2 gate and accuracy run proceed; in parallel build a measured per-head read-error table over width {2,3,4,6,8} x layout {HX per-write+queue, Q9, Q1} by offline shadow replay on the 55 forced histories, validate it against stage-1 per-head errors, test 4^-b vs PACE decay law vs a two-regime swamping law on held-out histories, rerun the frozen plan-level rejection test with the measured width response, then re-allocate under Q9 (plan HXQ) and test it on the forced panel; rebase E-0188 stage 1 onto Q9-commit residuals", why: "Q9 halves forced KL at equal bytes but is a PACE-like codec at HX1017 widths; its gain is strongly width-dependent, so the allocation is no longer matched to the codec, and no per-head width or period response has ever been measured: every price test extrapolates (4^db assumed, by-width ratios confounded by head identity)", evidence: "E-0187/results/stage1.json T R0 0.0213 Q9 0.0089 D4 0.0092 Q1 0.0487; heads187.json T_Q9 by width 0.94/0.66/0.46/0.25/0.13, T_D4 0.47-0.63, T_Q1 2b 5.12, commits 0.109/write x 5.87 residual; E-0185 log 21:58 (4^db assumption), 22:11 (no price passes, empirical variant confounded), 22:17 c1 (rejection holds under assumed scaling only), 22:21 dev verdict +8.3 pp [4.0,12.6]; E-0186 r25 (2-9x per 2 bits on swamped heads); E-0188 log 03:43 (cal 21 s/step)", test: "Frozen forecasts, then HXQ vs Q9 vs HX forced-window KL on T40 + S15 with per-head predicted vs measured read error; before that, zero-parameter reproduction of stage-1 R0 and Q9 per-head errors by the table", cost: "my estimate 3-6 GPU-h plus CPU, not profiled; stage 2 itself ~15 GPU-h already planned", decide: "if HXQ beats Q9 in both strata and per-head forecasts hold then the width x period price is the cost model and HXQ joins the stage-2 item sets as an arm; if the table validates but HXQ ~ Q9 then allocation headroom is small and work moves to the KL-to-accuracy link (caps vs finished-wrong); otherwise (table fails validation) per-head first-order costs are unusable and cross-head interaction is modelled first"}
blockers: []
```
