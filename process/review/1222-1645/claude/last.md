# Research review 1222-0345 (2 of 2 reviewers answered; authors hidden until the decisions row)

Why now: lab review window 12-22 03:00.
Reviewers: codex, claude (Gemini is off in kit.json: Gemini sits out).

Choose on the wake that shows it: `python3 scripts/lab.py choose 1222-0345 <D1 | D2 | both | "own: ..."> --why "..." --test "<the next decisive test>" --blocker B1="<how it is resolved>"` (one answer per review, the root decisions.jsonl). Read each whole analysis first; then tell the user each reviewer's account of the progress and its root cause, each direction, and what you do.

## B1 (blocker: the running step may be invalid)
- claim: The two currently supplied stage-two scorers cannot individually produce the frozen Addendum A primary verdict combining fresh MATH and fresh Zebra.
- evidence: E-0187/results/prereg_s2.md Addendum A requires 634 fresh pairs. code/score187s2.py:15,44-66 reads only s2 files and assigns its pooled verdict across reused and fresh items. code/score187s2f.py:16,45-67 reads only s2f files. E-0187/log.md 03:37 confirms the fresh MATH remain in s2.
- fix: Join both output sets by arm and item, assert the exact 88 fresh MATH and 546 fresh Zebra pairs, and compute the registered pooled item bootstrap and both task guards from that combined fresh subset before issuing a verdict. Keep reused results secondary.

## D1 (direction)
- next: Complete E-0187's gated fresh Q9 versus HX1017+quad accuracy verdict and concurrently test a within-head period-by-width commit-error model against inverse-period and PACE controls.
- why: Q9 is the strongest implementable improvement found so far. Its benefit varies sharply by assigned width, suggesting a joint period and precision allocation opportunity. Existing read-energy prices failed prospective plan diagnostics, while exact-state headroom includes both caps and finished-wrong answers.
- evidence: E-0185 r40 all five prices fail, r41 +8.3 [4.0,12.6] pp exact-state headroom, r46/r54 matched directional and cross-read evidence. E-0187 r9 forced KL T 0.0213 to 0.0089, S 0.0189 to 0.0100. results/heads187.json Q9/HX 2-bit 0.94/1.20 versus 8-bit 0.13/0.11, commit energy ratio about 5.9. E-0187 results/prereg_s2.md Addendum A.
- test: After packed parity and allocation pass, score paired full-cap generations on 546 fresh Zebra and 88 fresh MATH with one pooled bootstrap. Independently cross widths 2/3/4/6/8 and periods 1/3/5/9 on identical calibration head trajectories, isolate pending FP8 error, and prospectively compare held-out byte-balanced exchange predictions against inverse-period and PACE laws.; cost: Estimated 5 GPU-h for fresh Zebra plus fresh MATH generation and gate, 1-3 GPU-h for a small crossed replay. Full existing stage-two schedule about 15 GPU-h beyond 9.9 already used, marginally over the 24 GPU-h budget. Prioritize fresh evidence.
- decide: If fresh Q9 passes, advance to exactly matched published controls and separately test the period-width allocation against fixed Q9. If inconclusive, use accuracy intervals and failure channels before expanding. If Q9 loses or the interaction fails held-out prediction, retire the unsupported claim and prioritize the small causal E-0188 comparison.

### D1: the reviewer's whole analysis (read it all before choosing)

**Continue E-0187 through the fresh Q9 accuracy verdict. In parallel, build the state cost model around the measured interaction between commit period and bit width.** This offers the strongest opportunity to turn the last six hours of mechanism research into a new allocation method. Give it priority over expanding the oracle experiments or running the full E-0188 correction sweep.

The important new observation is that reducing the frequency of state quantization helps different heads very differently. That gives the project a concrete allocation question. Which heads should spend their bytes on precision, and which should spend them on retaining writes between quantization steps?

#### What changed in six hours

The previous review's chosen tests have all produced useful answers.

| Question | Evidence | Consequence |
|---|---|---|
| Can the causal predictor estimate future read damage? | E-0185 r40, 22:11. Within-layer and width correlation 0.893, across-layer correlation 0.934. Against Fisher-weighted damage these fall to approximately 0.58 and 0.001. Fisher split-half ceilings exceed 0.94. | The main missing component is downstream sensitivity across layers. Better prediction of read energy alone is unlikely to solve allocation. |
| Can existing prices choose useful plans? | E-0185 r40. All five prices fail the frozen exchange test, with zero bootstrap pass share. Fisher gets the W+/Wc and donor ordering right but misses Wq03 and Weq. | Reject these implementations as allocation prices. The assumed \(4^{\Delta b}\) scaling remains a confound, so the experiment does not exclude every finite-width version. |
| How much accuracy is recoverable? | E-0185 r41, 22:21. Exact state beats HX1017+quad by 8.3 points [4.0, 12.6] on 350 development items. Caps account for 4.3 points and finished-wrong answers for 4.0. Zebra gains 13.3 points, MATH 4.5 with an interval crossing zero. | There is meaningful state headroom. A termination-only model misses roughly half of the observed pooled gap. |
| Is future-read direction genuinely important? | E-0185 r46, 22:31, and r54, 00:07. At matched removed energy, oracle folds beat random by 0.0194 and 0.0141 nats/step in T and S. The half-read oracle retains 97% and 93% of its advantage on the other half. | Strong evidence for directional damage under forced decoding. The alternating two-token split establishes local transfer, leaving causal prediction unresolved. |
| Can the mechanism yield an implementable improvement? | E-0187 r9, 02:43. Q9 reduces forced KL from 0.0213 to 0.0089 in T and 0.0189 to 0.0100 in S using the existing queue storage. Width-funded D4F deteriorates to 0.0753 and 0.0803. | Repurposing existing storage is the strongest lead. Free-generation accuracy and packed-engine performance remain open. |

The additional experiments sharpen this conclusion. E-0185 r51–52 show that static, causal and moving-average bases capture substantial read energy while remaining well short of the oracle's behavioral effect. E-0186 r42 and r46 extend the oracle observation to Mamba-2 and another GDN width, with only four histories per condition and a simplified codec. That is useful evidence of generality, sufficient for now.

The decision to leave Wq03 as a diagnostic was reasonable given the user's restriction against heuristic layer lists.

#### Why the three-day record favors this direction

The project has already demonstrated that both codec and allocation matter greatly.

- **December 20.** Quad improved HX1017 by 11.56 MATH points and 7.69 Zebra points over nearest rounding (`E-0173/report.md`, p4). Eq. 8 allocation with quad beat native GGA+PW by 39.0 MATH points at the 7 MB cap (`E-0177/report.md`, p1). These are strong controls, although Eq. 8 remains a published cost.
- **December 21.** A promising new allocation failed to transfer across tasks. B2T scored 83.5 on MATH but 24.7 on Zebra, losing 59.7 Zebra points against HX1017. Removing its layer sensitivity reduced MATH to 21.0 (`E-0183/results/finding.md`). Meanwhile, signed propagated error achieved 0.968 replay correlation, yet plan D increased missing exits by 15 points (`E-0182/results/finding.md`). Exact restoration outside the identified exit layers also increased nontermination by eight points on fresh data (`E-0185/log.md`, 19:44).
- **December 22.** Q9 now provides a way to change how often errors enter the state while retaining the incumbent widths. This creates a cleaner experimental separation between codec improvement and allocation improvement.

The weakest part of the research chain is **the translation from a successful mechanism measurement into a prospective allocation decision**. The project is generating substantial ideas. Its tests frequently establish that an intermediate quantity is predictable, then leave the marginal value of a byte and the eventual accuracy effect unresolved.

The new direction can shorten that chain considerably.

#### The strongest new hypothesis

Start from `E-0187/results/heads187.json`. The median Q9/HX state-error ratios already contradict a simple uniform benefit from deferral.

| State width | T | S |
|---|---:|---:|
| 2 bits | 0.94 | 1.20 |
| 3 bits | 0.66 | 0.73 |
| 4 bits | 0.46 | 0.49 |
| 6 bits | 0.25 | 0.24 |
| 8 bits | 0.13 | 0.11 |

Q9 commits approximately 0.109 times per write, but its median error per commit is roughly 5.9 times the incumbent's. The lowest-width heads may therefore lose much of the expected benefit of less frequent rounding. There are **421 two-bit heads out of 768** (`E-0187/log.md`, 23:36).

This is a hypothesis about width dependence. The current table compares different heads assigned different widths, so it cannot establish the effect of changing width within a head.

The proposed \(e_h(w)L_h/p\) model needs a stronger rival immediately. [PACE, Sections 3 and 5](https://arxiv.org/pdf/2610.29545) already derives period-dependent retained rounding error from decay and accounts for buffer memory. Periodic rounding itself is established prior work.

The credible contribution here is a **joint period and precision cost that accounts for how the injection error changes with the period**, including the cost of storing intermediate writes. A useful starting decomposition is

\[
D_h(w,p)
=
\frac{1}{p}\,
\mathbb E\!\left[
  \sum_{\tau\geq0}
  \left\|R_{h,t+\tau\leftarrow t}
  \epsilon^{\mathrm{commit}}_{h,t}(w,p)\right\|^2
\right]
+D_h^{\mathrm{pending}}(p)+C_h(w,p).
\]

Here \(R\) propagates the commit error to subsequent reads, the pending term covers stored-write errors, and \(C\) collects cross terms. This is a proposed decomposition to derive and test. Independence, stationary injection energy and negligible cross terms have yet to be established.

One interpretation should be corrected before fitting it. The 02:43 log attributes Q1's poor performance to pending FP8 error. In `E-0187/code/hook187.py:140–148`, the FP8 pending-value conversion occurs only on a noncommit step. Q1 commits every step. Its comparison with HX also removes the pure-write queue, as the original stage-one preregistration correctly anticipated. Q1 cannot identify a pending-FP8 penalty.

#### The next six hours

#### 1. Finish the Q9 verdict first

Preserve the packed-kernel gate. The dropped ninth write was a genuine implementation defect, and the 03:22 repair and CPU detector are encouraging. At the review cutoff, r10 had launched but a GPU gate pass was not recorded (`E-0187/log.md`, 03:25).

After the gate passes, prioritize the 546 fresh Zebra and 88 fresh MATH pairs from `results/prereg_s2.md`, Addendum A. Keep the full 16,384 cap, paired seeds, identical GPU types, accuracy, caps, finished-wrong answers and sustained throughput.

Two details matter for execution.

- The existing two scorers read separate file sets. Add a **single fresh-pair aggregation** before assigning the primary verdict. The two separate bootstrap results cannot be averaged to obtain the registered pooled interval.
- The fresh primary is 86% Zebra, and the 88 MATH items occupy only the short and longest bins. At the previous discordance rate its pooled 95% half-width is about 3.2 points and MATH's about 8.6 points. Preserve the frozen rule, but report its limited evidence for MATH explicitly.

The complete old and added schedules total approximately 25 GPU-hours including stage one against the recorded 24 GPU-hour budget. If resources tighten, prioritize fresh pairs and postpone reused development rows. The fresh Zebra alone is estimated at five GPU-hours (`E-0187/log.md`, 03:37).

#### 2. Run one crossed replay that can produce an allocation rule

Use the existing non-benchmark calibration histories, with a disjoint held-out split. On identical head trajectories cross **widths 2, 3, 4, 6, 8 with periods 1, 3, 5, 9**, initially on a small stratified sample of heads. Preserve the same no-PW recurrence across periods and include a diagnostic with exact intermediate values to isolate FP8 storage.

Freeze three competitors before inspecting held-out measurements.

1. The proposed inverse-period law using period-one injection energy.
2. PACE's decay-dependent period law.
3. The period-dependent commit-error model above, including pending error and measured cross terms where necessary.

The first decision is whether the width-period interaction persists within heads and whether the third model predicts the sign of **finite, byte-balanced exchanges** better than both simpler competitors. Use actual packed storage costs and respect shared key-head storage. A period reduction has value only if the implementation can recover the freed space.

Then lock two competing allocations with the same measured budget and a uniform-period Q9 control. Evaluate the predictions on fresh non-benchmark histories before spending another benchmark panel. Carry the winner to paired accuracy only if the selection differs meaningfully from the simpler controls.

This should begin with a small replay costing an estimated 1–3 GPU-hours, conditional on reuse of existing trajectory captures. Measure its runtime before scaling. There is no reason to wait for all stage-two outputs to start it.

#### 3. Keep E-0188 as the alternative

The strongest alternative is E-0188's causal, weighted correction. Its calibration is promising. The mixed predictor reduces relative Gramian error to 0.264 from 0.307 for the recent-query feature alone, and the top four value-side Fisher directions hold 32.6% of the measured mass (`E-0188/log.md`, 02:07–02:18).

Its decisive uncertainty is whether those improvements survive real quantization and the cost of storing or computing corrections. At 03:43, calibration was taking approximately 21 seconds per forced step with 13% GPU utilization. Resolve that implementation bottleneck and run a small discriminating comparison of scaled causal correction, weighted correction and zero correction. Defer the full 33-row sweep until there is a measured runtime and a realistic path to an equal-byte implementation.

Q9 has already passed a substantially stronger implementation-oriented test and has a direct accuracy experiment ready. That makes it the better primary investment.

#### What each outcome changes

- **Q9 passes the fresh accuracy rule and throughput limit.** Advance it to an exactly matched published control. Test the new allocation against fixed-width Q9 separately, so the codec gain and model gain remain identifiable.
- **Q9 improves accuracy but misses throughput.** Retain the scientific result and optimize the packed kernel before claiming deployment. Report the additional phase counter and measured total allocation consistently.
- **Q9 is inconclusive.** Use the confidence interval and the cap/finished-wrong decomposition to decide whether more paired items could resolve a material effect. A forced KL reduction alone gives no accuracy claim.
- **Q9 loses, or the crossed replay finds no predictive interaction.** Retire the unsupported part of the hypothesis. Move the primary effort to E-0188 if its causal correction survives the small comparison. Avoid another allocation search based solely on read-energy correlation.

The goal remains the user's own theory-grounded state allocation method at equal measured memory. A successful Q9 verdict would establish a substantially better platform on which to demonstrate that method.

## D2 (direction)
- next: Let the Q9 stage-2 gate and accuracy run proceed; in parallel build a measured per-head read-error table over width {2,3,4,6,8} x layout {HX per-write+queue, Q9, Q1} by offline shadow replay on the 55 forced histories, validate it against stage-1 per-head errors, test 4^-b vs PACE decay law vs a two-regime swamping law on held-out histories, rerun the frozen plan-level rejection test with the measured width response, then re-allocate under Q9 (plan HXQ) and test it on the forced panel; rebase E-0188 stage 1 onto Q9-commit residuals
- why: Q9 halves forced KL at equal bytes but is a PACE-like codec at HX1017 widths; its gain is strongly width-dependent, so the allocation is no longer matched to the codec, and no per-head width or period response has ever been measured: every price test extrapolates (4^db assumed, by-width ratios confounded by head identity)
- evidence: E-0187/results/stage1.json T R0 0.0213 Q9 0.0089 D4 0.0092 Q1 0.0487; heads187.json T_Q9 by width 0.94/0.66/0.46/0.25/0.13, T_D4 0.47-0.63, T_Q1 2b 5.12, commits 0.109/write x 5.87 residual; E-0185 log 21:58 (4^db assumption), 22:11 (no price passes, empirical variant confounded), 22:17 c1 (rejection holds under assumed scaling only), 22:21 dev verdict +8.3 pp [4.0,12.6]; E-0186 r25 (2-9x per 2 bits on swamped heads); E-0188 log 03:43 (cal 21 s/step)
- test: Frozen forecasts, then HXQ vs Q9 vs HX forced-window KL on T40 + S15 with per-head predicted vs measured read error; before that, zero-parameter reproduction of stage-1 R0 and Q9 per-head errors by the table; cost: my estimate 3-6 GPU-h plus CPU, not profiled; stage 2 itself ~15 GPU-h already planned
- decide: if HXQ beats Q9 in both strata and per-head forecasts hold then the width x period price is the cost model and HXQ joins the stage-2 item sets as an arm; if the table validates but HXQ ~ Q9 then allocation headroom is small and work moves to the KL-to-accuracy link (caps vs finished-wrong); otherwise (table fails validation) per-head first-order costs are unusable and cross-head interaction is modelled first

### D2: the reviewer's whole analysis (read it all before choosing)

#### Research review 1222-0345

#### Recommendation

**Keep the Q9 accuracy run going, and in parallel measure a per-head (width × commit layout) read-error table by offline replay. Use it to re-allocate widths under Q9 and test that plan on the forced panel before the stage-2 verdict lands.**

Q9 (deferred commit inside the PW queue bytes) is the first equal-byte gain of the project's own in this period. Forced-window KL fell from 0.0213 to 0.0089 on T and from 0.0189 to 0.0100 on S, at exactly 6,997,856 B (`E-0187/results/stage1.json`, log 02:43). The accuracy contest is the right decisive test and is correctly gated.

But Q9 at fixed HX1017 widths is a codec change whose nearest prior is PACE's periodic write (E-0187 log 23:27, review v1 point 5). Under G-107/G-108 the deliverable is the width cost model. The stage-1 data shows where that model is missing:

- **Q9's gain depends strongly on width.** Per-head state-error ratio Q9/HX is 0.94 at 2 bit, 0.66 at 3, 0.46 at 4, 0.25 at 6, 0.13 at 8 (`heads187.json` T_Q9). 421 of 768 heads are 2-bit.
- **The queue-kept layout behaves differently.** D4 gives roughly flat ratios of 0.43–0.63, with 0.47 at 2 bit (T_D4). Q1 is 5.1x worse than HX at 2 bit (T_Q1).
- **My reading:** the PW queue is what protects 2-bit heads, and deferral is what protects wide heads. HX1017 was allocated for per-write encoding, so under Q9 the wide heads are now over-provisioned relative to the 2-bit heads.
- **PACE's law does not predict this.** Its retained-error law depends on decay only (`process/frontier.md` row 2), so a width-dependent deferral gain is a gap in the published law. This holds only if decay does not differ systematically across the width classes, which must be checked.

#### Root cause this addresses

No one has measured how a given head's error responds to width or commit period. Every allocation inference in the last three days extrapolates across widths or across heads:

- The plan-level price test assumed error scales as 4^(b0−b) (E-0185 log 21:58). Check c1 already limits its rejection to "under the assumed width scaling only" (22:17).
- The empirical alternative was confounded by the plan's own allocation (22:11).
- The Q9 by-width ratios compare different heads, not one head at several widths.
- E-0186 r25 found error falling only 2–9x per 2 bits, instead of 16x, on the heads that carry 74–100 % of the energy. That was Nemotron under plain RTN, so it is suggestive only.

So prices cannot be selected or rejected cleanly, and "re-allocate under Q9" (step2.md's own follow-up) has no table to run on.

#### The cheapest decisive test

1. **Build the table.** A GDN head's state recursion is closed given its recorded inputs, and value columns do not mix (E-0188 engine check, 02:07). Extend the hook187 reference shadow to carry each head at widths {2,3,4,6,8} in three layouts (HX per-write with queue, Q9, Q1) on the 55 forced histories. Record read error against the exact state.
2. **Validate with no free parameters.** At each head's own HX1017 width, the shadow must reproduce the measured stage-1 R0 and Q9 per-head errors.
3. **Test three laws on held-out histories, forecasts frozen first.** The laws are 4^−b, PACE's decay law, and a two-regime "swamping" law from floating-point summation: the ratio tends to 1/p when write size is well above the quantisation step and to 1 when below.
4. **Rerun the frozen plan-level rejection test** with the measured width response in place of 4^db.
5. **Re-price and re-allocate.** Run the allocator at 6,997,856 B with the measured Q9 response to get plan HXQ. Freeze which heads move and the predicted forced KL. Run HXQ, Q9 and HX on T40 + S15.

I estimate 3–6 GPU-h in total, but this is not costed from a profile. I did not confirm that `v` is in the saved records; if it is not, the table must be produced in-process.

#### What each outcome changes

- **HXQ beats Q9 on forced KL in both strata and per-head forecasts hold:** the width × period price is the project's own cost model. Add HXQ as an arm on the stage-2 item sets.
- **Table validates but HXQ ≈ Q9:** allocation headroom at this budget is small. Move effort to the KL-to-accuracy link (caps versus finished-wrong).
- **Table fails validation:** per-head first-order costs are not usable, and cross-head interaction must be modelled first.

#### Against the alternatives

- **Continuing only** (wait for stage 2, then re-allocate) costs about six hours. It also leaves nothing in hand if stage 2 is INCONCLUSIVE, which is plausible: the fresh primary set has a half-width of about 3.2 pp at 634 pairs (my arithmetic from the prereg's SD of 0.41) against a 2–5 pp expected gain (step2.md).
- **E-0188** (write-time correction toward the oracle read direction) is the strongest alternative, and I rank it second.
  - Its base is HX per-write residuals. Under Q9, commits are 0.109 per write with 5.9x the residual, so a correction would have to be redone on Q9 commits.
  - Causal and static bases already failed behaviourally: V gave about 0 KL (E-0185 22:11), static bases reach 0.83–0.90 of oracle capture (23:22), and the in-sample scalar optimum was 35.5 % (E-0188 01:46).
  - Its calibration is host-bound at 21 s per step (03:43).
  - After the speed fix, I would run its stage 1 on Q9-commit residuals as the primary base.

#### One correction to make before stage-2 output

The PASS rule reads the "no task below −2 pp" guard on the point estimate of the 88 fresh MATH items (`prereg_s2.md` Addendum A). The prereg itself gives that set a half-width of 8–9 pp. By my estimate the guard fails by chance roughly one time in three with no true MATH effect. Read the MATH guard on all 730 MATH pairs, or as a CI bound.

Also note that the primary set is 86 % Zebra, so the pooled verdict is essentially a Zebra verdict.

#### Progress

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

#### Uncertainties

- I read E-0185 to E-0188 and the process files. For E-0179 to E-0184 I relied on `last.md` and cross-references only.
- I ran no new literature search. PACE as nearest prior comes from the project's frontier file.
- I did not check the origin of the incumbent per-head costs (p69). If they are gradient- or accuracy-derived, HXQ needs another layer weight to count as "ours".
- The two-regime law is my hypothesis from the by-width ratios and E-0186 r25. It is untested on the deployed quad codec.


## The researcher's choice
{"review": "process/review/1222-0345", "time": "2026-12-22 03:51", "chosen": "both", "why": "Both reviewers converge: finish the gated fresh Q9 vs HX1017+quad accuracy verdict, and measure how one head's read error responds to width x commit layout (never measured; every price test so far extrapolated 4^db or compared different heads), then re-allocate under Q9 and test it prospectively. D1 adds the PACE-law and inverse-period rivals and the pending-fp8 isolation; D2 adds the zero-parameter validation against stage-1 per-head errors, the swamping two-regime law, the rerun of the frozen plan-level rejection test with measured width response, and plan HXQ. Corrections taken: Q1 cannot identify a pending-fp8 penalty (fp8 pending conversion only on non-commit steps; hook187.py:140-148), log corrected; MATH fresh guard (n=88, half-width ~8.6 pp) re-frozen before output as a CI rule. E-0188: full 33-row sweep deferred; after the speed fix only a small discriminating comparison (scaled causal V, Omega_bar-QERA, value-side 8-bit sidecar, frozen gamma, controls) on the HX base; port to Q9-commit residuals only if Q9 passes accuracy.", "test": "(1) E-0187 gate r10 pass -> paired full-cap generation on 546 fresh Zebra + 88 fresh MATH, one combined fresh-pair scorer (pooled item bootstrap; pass = lower bound > 0; task guard = fail only if a task's 95 % CI upper bound < 0, re-frozen before output). (2) Offline shadow replay table: each sampled head at widths {2,3,4,6,8} x periods {1,3,5,9} (HX per-write+queue, Q9, Q1 layouts, plus an exact-intermediate diagnostic) on calibration histories; zero-parameter reproduction of stage-1 R0/Q9 per-head errors first; then 4^-b vs PACE decay law vs commit-error decomposition vs swamping law on held-out histories with frozen forecasts, predicting the sign of byte-balanced exchanges; then plan HXQ at 6,997,856 B vs Q9 vs HX on forced T40+S15.", "blockers": {"B1": "Write one fresh-pair scorer that joins s2 (88 fresh MATH rows) and s2f (546 Zebra) by arm and item, asserts exactly 634 pairs, computes the registered pooled bootstrap and task guards; reused rows secondary only; frozen before any stage-2 output."}}
