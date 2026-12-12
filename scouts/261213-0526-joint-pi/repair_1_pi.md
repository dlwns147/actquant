## K2

- **title:** Horizon-calibrated joint KV and state allocation vs front-layer protection, independent-axis allocation and the best uniform cell, at equal measured bytes (Qwen3.5-4B, W4, 8-16K generation)
- **field decision:** Under a known generation cap, the deployment either picks one uniform KV×state cell per length (E-0108: K3S5 below 8K, KV3+fp32 at 8-16K) or ships a per-layer joint allocation. The decision is unchanged from the candidate, so this is not a new question. The contrast and method are what changed.
- **rival that makes it consequential:** Front-layer protection with uniform KV3 reaches the same front. That is KV3, the first two GDN groups in fp32 and the rest GGA@4+PW, which I will call P. The related rivals are GGA rebudgeted to 5/6 bits (E-0109), independent-axis allocation (PM-KVQ for KV plus GGA for state), and the uniform cell itself. If any of them ties the joint plan, the joint search ships nothing.
- **root_question:** At equal measured bytes per sequence (16K-peak regime), does a joint KV×state plan calibrated on long-horizon sensitivity beat P, GGA@5/6+PW, independent allocation and uniform-cell interpolation on held-out 8-16K items? If it does, which recipe does each outcome ship?
- **mechanism, own prediction (M1, kept):**
  - Recurrent-state error persists across the generation, in proportion to a head's retention time.
  - GGA's per-head plan comes from 2K-token WikiText gradients, which saturate for fast-decay early heads.
  - A criterion measured at late positions (8-16K) on A0's own free-running trajectories therefore weights slow-decay heads more. The decay is readable from the gate parameters at no cost.
  - Prediction: the horizon plan departs from GGA's. The Spearman correlation of per-group bits is below 0.6, and at least 30% of the bit-mass moves to slow-decay mid and late heads. Where the plans coincide, the novelty is nil.
- **method:**
  - **Calibration (D-005):** Use unlabeled long prompts from outside MATH, ZebraLogic and HELMET, taken from a disjoint source. Take A0's own trajectories, which need no labels.
  - **Criterion:** Teacher-force the A0 trajectory with one group (or one KV layer) quantized. Measure late-position divergence and the shift in end-of-sequence probability. This is a measured quantity with no additivity assumption.
  - **Search:** NSGA2 over the plan, scored on the criterion, which costs no generations. The top 3 plans are locked before any test item is scored.
- **weaker mechanism (M2, dropped as the method):**
  - Closed-loop search on generation accuracy, i.e. the original Stage B.
  - A per-item paired SE of about .046 per config (the gate's figure) makes ~100 measured configs unreliable.
  - It needs about 980 items per arm to separate configs, and it calibrates on benchmark items, which breaks D-005.
  - M1 uses the same bytes with a lower-noise criterion, so M1 is stronger.
- **arms (method contest, matched measured bytes within 1%, budgets named by regime):**
  - **U:** best uniform cell, plus the line interpolated between the two best cells.
  - **P:** front protection.
  - **G:** GGA@5/6+PW at KV3.
  - **I:** PM-KVQ KV allocation × GGA state, with the best of 3 byte splits.
  - **H:** the horizon-calibrated joint plan.
  - **Budgets:** B_mid, the midpoint between K3S5 and KV3+fp32 bytes, where no uniform cell exists, and B_hi, the KV3+fp32 bytes.
- **reuse versus recreation of rivals:**
  - **U and G:** Reuse the E-0108 and E-0109 rows at zero GPU cost. This is valid only if items, seeds, scorer, engine and byte unit match, which I check before relying on them.
  - **P, I and H:** New arms.
  - **STEPQuant and Gramian:** Ineligible. Own results E-0049 and E-0050, and the published 4B numbers, show GGA+PW beating STEP+PW at matched bytes (69.83% vs 63.67%). Using that result is free. I would not recreate it.
  - **DAMP (2608.27513):** Ineligible at this budget. It averages 9.9 bits per state value (FP16 on risky channels, INT8 elsewhere), against our 4-6 bit regime. It was run on other models and its calibration data is unstated. It is revived if a ≤6-bit variant is released.
- **stages (cheapest decisive first):**
  1. **Zero-GPU facts.** From the E-0108 rows, count test items by A0-length bin and compute the paired discordance of K3S5 vs KV3+fp32 (E-0108 rows not read in this folder). At discordance 0.4, a half-width of 0.07 needs about 300 paired 8-16K items per budget (1.96·√(0.4/300)). If the eligible pool is smaller, top up with new test items, and answer `dropped` if the top-up exceeds the cap.
  2. **Plan comparison, about 1 GPU-h (projection).** Compute H's plan and compare it with GGA's. If the Spearman correlation is ≥0.8, or at least 80% of groups are within ±1 bit, retire the joint search before any generation (KILL-1).
  3. **Contest on held-out MATH and ZebraLogic.** There are about 5 new arms (P, I, H at two budgets). The gate's own estimate is 17.5 GPU-h per 13,440 generations, so each arm of about 1,500 generations costs ~2 GPU-h. The total is about 10 GPU-h, well under the 64 cap. This is a projection from that estimate, not a measurement.
- **WIN:** At B_mid, H minus max(P, I, G, interpolation) is at least +0.08 on the pooled 8-16K bin, with the paired-bootstrap CI above 0. There is no HELMET 32K loss above 0.01, and the locked top-3 picks stay locked.
- **KILL:**
  - KILL-1 is the plan overlap in stage 2.
  - KILL-2: H is within ±0.03 of P, I or G at equal bytes, or at B_hi no mixed plan beats the uniform KV3+fp32 cell.
- **what ships or retires in each outcome:**
  - **H wins:** Ship the horizon-calibration procedure and retire the per-length uniform switch.
  - **P ties H and beats U by ≥0.08:** Ship P, which needs no calibration, and retire the joint search. The cause is a secondary read.
  - **G or I ties H:** Ship that cheaper recipe.
  - **No mixed plan beats U at B_hi:** Ship the uniform cell for each length and retire allocation for this model.
  - **A third recipe that serves both settings:** If a single H plan is within 0.03 of K3S5 below 8K and wins at 8-16K, it replaces the per-length switch.
  - **Cheaper qualified recipe:** If a plan with fewer bytes is within 0.03 of the winner, it ships.
  - **CI crossing the margin (the gap straddles 0.03-0.08):** Inconclusive. Double n once if the projected half-width then excludes the margin. Otherwise ship the cheaper recipe.
- **counterexample test (rival true and WIN still fires):**
  - H wins on extra bytes: ruled out by 1% byte matching and by reporting bytes at each item's length.
  - H wins because I's byte split is untuned: I gets the best of 3 splits at the same evaluation cost.
  - H wins through calibration overlap: calibration is label-free and from a disjoint source.
  - H is selected from many plans and winner's curse inflates it: the top 3 picks are locked before scoring.
  - H wins because the interpolation line is not realizable: P, G and I are measured at B_mid.
  - P is hand-picked on test items: its groups come from the literature (2610.15139), not from test data.
  - No surviving case found, so the contrast stays as written.
- **open items:** I have not seen the text of D-006 and D-008. I treat additivity as untested: stage 1 only proposes a plan, and the contest measures interactions directly.

```repair
repair:
- {id: "K2", answers: ["Stage A undecidable (SE ~.046 vs ~.033 difference) and concentration predicted by the short-context rival -> Stage A removed as a gate; replaced by a plan-overlap check against GGA's plan (Spearman < 0.6 predicted, >= 0.8 kills) with its own prediction", "Stage B is selection among existing codecs / strongest rival is front-layer protection -> method contest vs P (KV3 + first 2 GDN groups fp32), GGA@5/6+PW, PM-KVQ x GGA independent axes, and uniform cells at matched measured bytes; WIN cannot pass on front protection alone", "calibrating on MATH/ZebraLogic breaks D-005 -> label-free A0 trajectories from a disjoint non-benchmark source; benchmark items only judge, top-3 plans locked", "KILL too strong, joint effects may remain when single-group effects are uniform -> KILL tied to equivalence with P/I/G (+-0.03) and to no gain over uniform at B_hi, not to concentration", "8-16K test-item count missing -> stage-1 zero-GPU count and discordance from E-0108 rows, n >= 300 rule, drop if top-up exceeds cap", "13,440 generations about 17.5 GPU-h, controls missing -> about 10 GPU-h total with controls, reuse of E-0108/E-0109 rows priced separately from recreation", "70% recovery / 40% cost hypothesis not linked to the decision -> replaced by the equal-byte contest outcome table (what ships or retires per recipe)"], changed: "from a per-group sensitivity gate plus codec selection to a horizon-calibrated plan (late-position, decay-aware, label-free) tested as a method contest against front protection, rebudgeted GGA, independent axes and uniform cells at matched measured bytes", dropped: ""}
```

```searches
searches:
- {date: "2026-12-13", query: "arXiv:2608.27513 DAMP decay-aware mixed-precision recurrent-state quantization (abstract)", where: "arxiv.org/abs", purpose: "new comparator for the decay-aware part of the repair: is it eligible at a 4-6 bit state budget with joint KV?", found: ["arXiv:2608.27513"], conclusion: "Abstract only (full text not read). Allocates FP16 vs INT8 per key channel at about 9.9 bits per state value on Qwen3.6-35B, Kimi-Linear-48B and Kimi-K3, state only, no KV. Ineligible at our 4-6 bit budget and a different model. Calibration data and long-generation coverage not stated. Revive if a <= 6-bit variant is released."}
refs:
- {id: "arXiv:2608.27513", title: "DAMP: Decay-Aware Mixed-Precision Recurrent-State Quantization", url: "https://arxiv.org/abs/2608.27513", verified: true, checked_at: "2026-12-13"}
```

I read `candidate.md`, `objections.md` and `CHARTER.md` in `repair_1/` and this folder. I did not open E-0108 or E-0109, since they sit outside this folder. The item counts, the discordance and the ~10 GPU-h cost are therefore unmeasured. They are projections from the objections' own figures. The first stage computes the counts and discordance before any GPU spend. The DAMP finding is from its abstract only.
