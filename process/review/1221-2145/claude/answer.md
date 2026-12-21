# Review 1221-2145 (Claude Fable)

## Recommendation

**Before any more GPU time goes to Exp 1's free arms, test the per-head prices E-0185 already has against plan-level outcomes already on file, and run the headroom verdict that DEC-1221-c chose and never ran.** Let the queued forced jobs finish; do not start the free to-cap arms.

The weakest link is the test, not the supply of ideas. For three days each head-level quantity has been validated against another diagnostic (oracle read energy, forced KL, nostop on fresh prompts) and never against an equal-byte plan exchange. So nothing accumulates into a cost model.

## Why now: what the last six hours showed

- **Read-visibility is nearly STEPQuant.** Exp 0 (E-0185 log 21:45, r32) gives within-width Spearman against the read-energy oracle of 0.953 for the causal estimate, 0.919 for STEPQuant omega and 0.839 for e2. The margin over the published price is +0.034, so even a SUPPORTED Exp 1 yields an allocation close to a published one.
- **Read energy is not what the loss weights.** Against the Fisher target every predictor is weak (0.34–0.40) and causal is worse than e2 by −0.048 [−0.054, −0.042]. The Fisher scale assumption is unverified (log 19:21), so this is a strong hint, not a verdict.
- **The exit proxy has little state signal.** Phase A (log 19:44): exact state on all layers still leaves 63.0 % nostop against 71.0 % deployed. Exact state outside J raises nostop (OE −8.0 pp [−13.0, −3.5]), and EE−JE is +3.5 [−1.5, 8.5]. A cost that is monotone in width cannot be learned from an outcome that is non-monotone in precision.
- **The format proxy does not reproduce the verdict failure.** B2T lost Zebra 24.7 vs 84.4 (E-0184 log 07:38), yet on fresh JSON prompts HX−B2T is −4.4 pp [−10.6, +1.3] (log 19:44). The off-benchmark panel cannot see a 60 pp verdict effect.
- **The linear channel is not the codec path.** G0q failed its frozen 4/4 rule and g0qd came out UNRESOLVED; the frozen consequence was "Exp 1 does not start", overridden by option C (log 19:24–19:28). The pooled gap is small (gap/ctrl 0.047 → 0.0024), so I do not call the forced arms invalid. The in-codec fold arms against FBZ should be the primary read.
- **Cost is drifting.** Budget went 16 → 24 → 32 GPU-h with one RTXPro6000 free at a time (log 20:24, 21:15). The prereg said to cut the T panel to 24 histories if Exp 1 projected over 8 GPU-h (prereg.md:116–117); all 40 plus 15 S were kept.

Earlier records point the same way: state error energy does not track accuracy (E-0175: about 3x nearest error, nearest-level accuracy), and three derivations (irl1, ops1, lup1 in tried.md) reduced first-order read costs to the Eq. 8 family.

## The test

1. **Plan-level rejection (CPU, about 1 h).** Freeze, then compute ΔC for the E-0184 exchanges under each price in `results/exp0.json` (e2, omega, causal, Fisher-weighted), scaling widths by the quad step. Compare with the non-benchmark batch-a outcomes: W+ +12.0, Wc +0.5, Weq +6.0, Wq03 +7.5 (finding_d1nb.md, finding_wq03.md). Add the donor order Weq46 > Weq03. This rejects only; it fits nothing.
2. **Headroom verdict (2–4 GPU-h, owed from DEC-1221-c (b)).** Run FP-state/K3, HX1017+quad and Wq03 on the 200 MATH + 150 Zebra dev items, same seeds, full cap. Split each gap into caps and finished-wrong.

The headroom split matters because quad lowered finished-answer MATH accuracy from 96.93 to 92.75 % (E-0173 p4.md:26). Every current diagnostic scores nostop only, so it is blind to that channel. I found no FP-state score on the verdict item set; the E-0185 decision angle's "80.97 %" ceiling is in fact a DB7 cap rate (E-0176 p1.md:16).

## Against the alternatives

- **Continuing the present course (forced arms, then free arms).** The free arms compare V_end with R_end on 40 + 15 capped histories. E-0184's all-layer rescue on capped rows was +25.0 [8.3, 41.7] at n = 24. A directional difference that is a fraction of that will not resolve, and it costs most of the remaining budget.
- **Strongest alternative: weight the read-visible error by its downstream effect on reasoning progress.** E-0176 found 0 of 583 capped DB7 MATH rows with the gold answer boxed (p1.md:27). In the taxonomy of [Extreme Low-Bit Inference in Reasoning Models](https://arxiv.org/abs/2606.02011) that is path-finding failure, not failure to commit, so exit-token hazard is a symptom. This is worth one Exp 0 column (J vs non-J already differ 4.3x on the oracle), but only after step 1 shows whether any local price sorts the exchanges.

## Uncertainties

- I did not read E-0179 to E-0181; a plan-ranking harness may already exist and should be reused.
- `exp0.json` may hold only aggregates. If per-head prices at other widths are missing, one probe rerun is needed (about 0.2 GPU-h per history).
- `assigned.md` lists items "1, 6 and 4 and 5", but there is no `input.md` in my folder, so I could not map them and give no `inputs` field.

```review
direction: {next: "Freeze and run a plan-level rejection test of the E-0185 Exp 0 per-head prices (e2, STEPQuant omega, causal, Fisher-weighted) against the E-0184 non-benchmark equal-byte exchanges, and run the owed headroom verdict (FP-state/K3 vs HX1017+quad vs Wq03 on 200 MATH + 150 Zebra dev items, caps and finished-wrong split); let queued Exp 1 forced jobs finish, read fold arms vs FBZ as primary, do not start free to-cap arms", why: "Head-level quantities are validated only against other diagnostics, never against plan exchanges; Exp 0 shows the read-visible price is close to STEPQuant and unrelated to loss relevance, and the nostop and format proxies carry little or no verdict signal", evidence: "E-0185/log.md 21:45 r32 (causal 0.953, omega 0.919, e2 0.839; Fisher 0.34-0.40, causal - e2 -0.048 [-0.054,-0.042]); 19:44 Phase A (QQ 71.0, EE 63.0, OE rescue -8.0 [-13.0,-3.5], EE-JE +3.5 [-1.5,8.5]); 19:44 x4 (HX-B2T -4.4 [-10.6,+1.3]); 19:24 g0qd UNRESOLVED; budget 16->32 GPU-h; E-0184 finding_d1nb.md (W+ +12.0, Wc +0.5, Weq +6.0), finding_wq03.md (+7.5); E-0184/log.md 07:38 (B2T Zebra 24.7 vs 84.4); E-0173 p4.md:26 (finished MATH 96.93 -> 92.75); E-0176 p1.md:27 (0/583 capped rows with gold)", test: "Frozen before computing: each price must give dC(W+) clearly below dC(Wc), order Wq03 and Weq between them, and Weq46 donors costlier than Weq03 donors; in parallel the dev verdict gives FP-state minus HX1017+quad split into caps and finished-wrong", cost: "about 1 h CPU for the price test (plus up to 3 GPU-h if a probe rerun is needed); estimated 2-4 GPU-h for the dev verdict", decide: "if a price sorts the exchanges then build its DP at 6,997,856 B, freeze donor/recipient forecasts and score vs HX1017+quad; otherwise reject head-local read/energy prices at plan level, skip the Exp 1 free arms and move to a downstream-progress weighting; separately, if FP-state headroom on dev is within noise or mostly finished-wrong then nostop diagnostics cannot carry the model and the finished-answer channel must be priced first"}
blockers: []
```

Sources:
- [Extreme Low-Bit Inference in Reasoning Models: Failure Modes and Targeted Recovery](https://arxiv.org/abs/2606.02011)
