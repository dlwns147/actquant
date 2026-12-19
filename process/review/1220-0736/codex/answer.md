## Research verdict

The strongest result is a reversal that the current mathematical model cannot explain. At essentially equal storage, HX1017 costs **2.88 times more under Eq. 8** yet beats DB7 by **14.09 ± 1.13 points on MATH and 9.80 ± 1.37 on ZebraLogic**. The empty-history selector found it, but its calibration lead over the runner-up was only 0.586 points. That establishes a promising allocation and leaves the selection method unproven. (`E-0169/results/probes/p5.md`, `process/ideas/1220-0719-G_80-S1/evidence.md`)

The missing link since the December 18 modelling request is a benchmark-free prediction of which width exchange improves freely generated answers. The strongest mathematical lead remains underused. The first-power width law predicts held-out log state-direction error with RMSE 0.73 against 1.78 for Eq. 8 and 1.17 for ignoring width. Its allocation changes 144 heads, but its generated accuracy remains unknown. Include that existing allocation among S1’s held-out predictions. It directly tests whether the better physical model buys anything downstream. (`E-0157/results/width_law.md`, `process/ideas/1220-0719-G_80-S1/evidence.md:109`)

The codec result is substantial. Quad recovers 16.29 MATH points against nearest rounding, exceeding its forecast by 11.29 points. Repeated rounding plausibly matters because residuals propagate through subsequent state updates. The signed covariance terms derived in `process/derivations/wlw1/derivation.md` explain why independent rounding assumptions need checking. Neither the magnitude nor the free-generation mechanism has been predicted successfully.

### A result worth following

I grouped the stored E-0170 paired outcomes by ZebraLogic grid. On two-house puzzles, quad **loses 50 correct answers in 400 generations**. On all remaining puzzles it gains 75 in 692. On 2×2 alone, both codecs finish all 80 generations and quad loses 14 correct answers. This rules out harder rescued items as the entire explanation for the finished-accuracy decline. The pooled +2.29 points conceals an important failure. (`E-0170/results/fin/rows170.jsonl.gz`, descriptive paired counts)

**New idea:** delay subtractive dither until the state has undergone 128 decode updates, using nearest rounding beforehand. This differs from alternating grids and periodic refresh. The existing replay shows slight early damage at step 63 and substantial benefit at 255–511. The grid result makes protecting short trajectories worth testing, although grid size alone cannot establish the timing mechanism. Check the switch on existing captures before any accuracy run. I found no delayed-onset test in the reviewed proposals, derivations or experiment reports.

### Can the planned tests decide?

S1’s actual MATH panel contains 441 items, including only 109 of the intended 581 in the 4–8K bin. Reweighting E-0169’s HX1017 bin accuracies gives **61.0%**, versus the historical 66.24%. Claude accounted for this change. Codex’s rejection calculation retained the historical baseline. The illustrative simultaneous half-width is now 4.22 points. Claude’s forecast of 65/81 against approximately 61/78 still falls short of both illustrative bounds. A zero-gain forecast cannot pass the agreed superiority rule. A real improvement may nevertheless be rejected or screened out before measurement. (`E-0172/results/lock/mathman172_info.json`, `E-0169/results/probes/p5.md`, S1 `claude.md:89`, `codex.md:33`)

## Models, roles and validity

The voices differ productively. Gemini proposed Weyl rounding, Claude repaired it with quadratic phases, and Codex proposed independent dither. Weyl diverged, quad passed, and iid supplied an informative live control. Claude’s executor successfully qualified the path, but attributed ZebraLogic damage to harder rescued items without sufficient evidence. The Codex reader correctly challenged that inference. (`scouts/1220-0120-gemini/check/{FROZEN,RESULT}.md`, E-0170 `fin.md`, `process/readings/E-0170-fin/reading.md`)

The PI preferred codec work after three unsuccessful width cycles. Codex preserved the user’s state-modelling priority alongside rounding. That is the right division. The previous Sol selector correctly applied its exclusion rule. The current selection rotation conflicts with Gemini’s proposal-only assignment. There is no evidence here supporting a model-tier change. (`process/plans/1220-0719-G_80.pi.md`, agreed `plan.md`, `process/ideas/1220-0646-G_80-S1/select.md`, `process/directives.md:D-153`)

Even a successful S2 establishes a codec improvement at HX1017 widths. G-85 and G-89 still require independently validated modelling, and D-151 still requires the joint allocation and packed qualification. The current split respects G-99 and G-104.

```review
findings:
  - {claim: "Quad damages easy completed answers despite a positive pooled ZebraLogic result.", evidence: "E-0170/results/fin/rows170.jsonl.gz: two-house grids −50/400, remaining grids +75/692, 2×2 −14/80 with zero caps in either arm.", consequence: "A pooled win can conceal systematic damage and reward the wrong rounding mechanism.", fix: "Freeze grid-stratified paired rescue and damage contrasts before S2 scoring.", now: false}
  - {claim: "S1 authors use different incumbent scores for the changed MATH population.", evidence: "E-0172/results/lock/mathman172_info.json: 441 items. S1 claude.md:89 reweights HX1017 to 61.0, codex.md:33 uses 66.24.", consequence: "The admission threshold differs by 5.24 points, exceeding the illustrative 4.22-point half-width.", fix: "Use one frozen target population and reweighted control forecasts for every admission calculation.", now: false}
  - {claim: "The selector rotation permits Gemini to judge despite its proposal-only assignment.", evidence: "process/directives.md D-153; scripts/idea.py:39,300–315; PROCESS.md Idea cycle.", consequence: "A scheduled selection can violate the recorded role constraint.", fix: "Exclude Gemini from selector rotation while D-153 applies.", now: false}
idea: {text: "Use nearest rounding for the first 128 decode updates, then enable quadratic subtractive dither.", test: "On both existing captures reject if early error exceeds nearest or the step-255 and step-511 reductions fall below 20% versus nearest. Check the switching boundary exactly.", cost: "Estimated 2–5 GPU-minutes for replay, no benchmark generation."}
```