## K2

- **title:** Which per-head state menu should a capped hybrid spend its state bytes on: RTN escape heads (fp32/fp16), gradient-allocated widths (GGA+PW), released LoReS INT8 with stochastic rounding (SR), or a plan that adds SR16 and SR8 options?
- **root_question:** On a W4 hybrid (Qwen3.5-4B) generating 4-16K reasoning tokens under a per-sequence memory cap, which state recipe ships for the joint KV×state search: the fp32/fp16-RTN escape plan, the released LoReS INT8-value-SR codec, or a knapsack plan whose menu adds SR16 and then SR8? At each cap the smallest difference that matters is +3 points paired accuracy.
- **contribution:** Each outcome of the contest ships a different recipe.
  - **SR16 adopted:** the escape menu is replaced by SR16 for the precision-critical heads, and the packed engine gets an integer-hash SR kernel.
  - **SR8 adopted:** it is adopted only if it beats the same plan with SR16 kept and SR8 forbidden.
  - **LoReS adopted:** if released LoReS INT8-value-SR is at least as good as every plan of ours, it becomes the D1 state codec, and it enters the baseline table (hybrid frontier rows), where it is currently absent.
  - **No SR gain:** if SR never beats its own RTN twin, sub-16-bit SR is retired for this model at these caps, and S20-type plans stay.
- **source_type:** bridge (E-0118 p2/p3 × arXiv:2611.12127 / 2611.01864 bias account) + lit-lit (papers disagree on SR at low width)
- **source:**
  1. **E-0118 p2/p3 and lead L1.** S20 beats PK by +9.4 at 128 MB and +5.0 at 160 MB. ALL16 (all fp16 RTN) does not. S-9 (GGA@4+PW) is best at 80 MB. Without it there is no evidence that state plans matter under caps.
  2. **E-0063 and E-0072 (dev).** Weyl-8 reached 18/40 versus RTN-8 at 4/40, and mixed 4.75-6.4 b per-head codecs reached .65-.80 while uniform 6-7 b collapsed (rtn6 .05, weyl7 .39). Together they show that rounding rule and head mixing both matter on this model. They also warn against retiring mixed SR because uniform SR failed.
  3. **arXiv:2611.12127 Table 3.** Integer-hash SR restores Qwen3.5-9B bf16 (113 caps, 85.6%). FP16 SR and sub-16-bit SR are untested there. This supplies the bias account and the SR16 option.
  4. **arXiv:2611.01864 (LoReS), appendix G.1 Tables 19/20, as quoted in objections.md.** I could not read the tables myself. At uniform INT8 value-axis on Qwen3.5-9B, AIME avg@32 is 54.0% with RTN and 79.5% with SR. The released repo (github.com/camail-official/LoReS) has an HF fake-quant path and a vLLM packed INT8 path. Its README lists only INT8 with value-axis SR, so the decay-half INT4/6 variant is not released. This answers uniform "SR8 vs RTN8" on 9B, so uniform ALL8 and ALL16 pre-tests are dropped. It also supplies the strongest published recipe as a released-code arm.
  5. **arXiv:2610.15139 and 2611.38968 §7.3.** SR adds 6.71 nats on yoked INT4, and 4-bit SR was worst in HybridQuant. This is the rival (resolution, not bias). Without it, nothing separates an SR gain from a width gain.
- **first_pass:** Revised stage-2 K2 after the round-1 gate. The earlier text compared three menus with a pooled WIN and a uniform-width early stop. Both are removed (see `repair`).
- **thesis:** Existing direction D1 (CHARTER G-31 b). This fixes the per-head state option set that the joint KV×state search ranges over, before the per-cap sizing question (D-095, lead L1).
- **hypothesis:** Per-token requantization of the update-sensitive GDN heads accumulates rounding bias (the 2611.12127 account, extended to 8 b by LoReS Table 20). Two mechanisms follow from the gap, and one is kept.
  - **A (kept): option-level, bias.**
    - What it changes: it adds SR16 and then SR8 options to the knapsack menu of the E-0118 state plans, with the same builder and bytes accounting.
    - Why it should beat the incumbent: SR16 costs 32,768 B per head and SR8 costs 16,384 B plus scales, against 65,536 B for fp32. At equal total memory the freed bytes go to KV (about 6 MB of S20's heads, which is 900-1,300 KV tokens), or to more heads at ≥8 b.
    - Prediction: M1 (+SR16) and M2 (+SR16+SR8) each beat M0 by ≥ +3 at 128 MB, and each beats its own RTN twin. The cap rate falls and accuracy on finished items does not change.
  - **B (dropped): schedule-level, decay rank.** Use weight-only decay to place SR on slow heads only. It is weaker because LoReS and E-0074 already use that rule. It adds no new bytes or rounding information, and it reproduces the S-plan placement.
- **rival:** The resolution account (2610.15139, 2611.38968): below 16 b SR adds variance, so the heads need width and the fp32/fp16-RTN plan stays at least as good. Its prediction is M1 ≤ M0, and SR8 raises the cap rate relative to RTN8. A second rival is that bytes alone explain any gain, so the RTN twin ties.
  - **Counterexample:** at 128 MB, M0 = 60, M1 = 64, M1-RTN twin = 64, M2 = 64, M2-RTN = 64, LoReS = 68.
  - **New WIN rule:** it does not fire for SR, because the twin ties (no rounding effect), and LoReS ships because it beats SR by +4 (≥ margin). The old candidate declared an SR WIN and adopted the kernel.
  - **Second counterexample:** SR16 helps and SR8 hurts, say M1 = 66 and M2 = 60. Then M2 − M1 = −6, so M2 is retired and M1 ships.
- **estimand:** For each cap, the paired accuracy difference of each recipe against the next smaller eligible one (M1 − M0, M2 − M1, each plan minus its RTN twin, LoReS minus the best of ours). Pooled over seeds, with the 95% interval from item-level pair differences.
- **poc:**
  - **Units:** 360 fresh MATH items with A0 output 4-16K from the E-0111 screen pool, excluding E-0118 p1-p3 items and verdict items. Three seeds each, so 1,080 paired generations per arm-cap.
  - **Caps and KV path:**
    - **Primary caps 96 and 128 MB.** Minimum KV is 4,608 B/token (b=2) × 16,384 = 75.5 MB, plus ≥ 9.1 MB GGA+PW state = 84.6 MB. Fully retained 16K is therefore feasible at both caps.
    - **Same KV path for every arm.** The PK schedule with the SnapKV-D fallback when the ledger binds, as in p2. Arms with more state bytes fall back sooner, and that is counted as part of their cost.
    - **80 MB as a secondary row.** It is infeasible without eviction (84.6 > 80, and 5.30 MB state at 1% tolerance still gives 80.8 MB). It is reported only for M0 (S-9), M2 and LoReS, labelled "eviction-assisted", and excluded from adoption decisions.
  - **Arms per cap:**
    - M0: best of S-9 / S20 / S30 at that cap.
    - M1: M0's menu plus SR16.
    - M1-RTN: M1's chosen plan with RTN rounding.
    - M2: M1's menu plus SR8.
    - M2-RTN: M2's chosen plan with RTN rounding.
    - LoReS: released INT8 value-axis SR, uniform, HF fake-quant at codec values. Bytes (about 12.6 MB codes plus scales) are read off the released code. The decay-half INT4/6 variant is not released and is not in the contest (see leads).
  - **Feasibility fact to check first.**
    - **Fact:** the E-0118 per-head cost estimator may not price SR, since SR's variance is not what RTN's cost curve measures.
    - **Check:** run the same 64 MATH-train calibration prompts with each SR option's perturbation applied and measure the per-head costs.
    - **Decision on either result:** if SR costs equal RTN costs at the same width, M1 and M2 are the same plans as before with only the rounding changed, and the twin contrast is exact. If they differ, the plans use the measured SR costs.
  - **Pricing of existing results:** M0 plans and p2 rows are reused only to select plans. All arms are rerun on the new items in the same runner, because items and seeds differ.
  - **Staging:** the first slice is 120 items × 3 seeds at 128 MB for all 6 arms (about 10 GPU-h) and measures the paired variance directly. The remaining 240 items follow only if that slice does not already decide.
  - **Scorer:** finalize87. Report cap rate, length bins and per-item flips.
  - **Precision:** the planned SE of 1.3-1.8 points is a projection from p2's SE of 2.2-3.2 at 120 × 3, scaled by √3. It is not measured on these arms, and the first slice replaces it with the measured value.
- **win_kill:**
  - **Recipes:** M0, M1, M2, LoReS-INT8 (released), and the twins M1-RTN and M2-RTN. All are priced at the same cap, same KV path and same engine.
  - **Margin:** +3 points. It is about 2 SE at this size and below the smallest gain that changed a decision (S20 − PK = +5.0 at 160 MB).
  - **WIN rule for any challenger vs a comparator:** point difference ≥ +3 and the paired 95% lower bound > 0.
  - **KILL rule:** the 95% upper bound < +3.
  - **Inconclusive:** an interval spanning +3 changes no menu.
  - **Selection among recipes, evaluated independently at each primary cap.**
    - **SR16 rule:** M1 ships over M0 only if M1 − M0 is a WIN and M1 − M1-RTN is a WIN. A tie with the twin means width, not rounding, and no SR kernel is adopted.
    - **SR8 rule:** M2 ships over M1 only if M2 − M1 is a WIN and M2 − M2-RTN is a WIN. M2 − M1 ≤ −3 retires SR8 (SR16 is kept if M1 won).
    - **LoReS rule:** LoReS ships if LoReS − best-of-ours is a WIN. If it ties the best of ours within the margin, LoReS ships anyway, because it is released and packed and needs no new kernel. If it loses by ≥ 3, it is retired for these caps and for this model.
    - **Different results at the two caps:** the recipe is cap-specific, and a table maps cap to recipe. A single recipe that serves both caps is preferred if it is within the margin of each cap's best.
    - **Decision that differs:** after WIN the D1 menu includes SR options and D3 builds an SR state kernel. After KILL the D1 menu stays {fp32, fp16-RTN, int8-RTN, GGA low-bit}, and sub-16-bit SR is retired for GDN hybrids at 4-16K output.
- **secondary:**
  - Per-option reads: SR16 vs fp32 on the same 19 heads and SR8 vs fp16-RTN on the same 331 heads (bias vs resolution).
  - Cap rate and length ratio against ALL32 (the Lost-in-Rounding endpoint).
  - Overlap of the heads each menu protects with weight-only decay rank (E-0074) and LoReS's decay half.
  - Accuracy on items all arms finish.
- **arithmetic:**
  - **Bytes per head:** fp32 65,536 B, fp16 32,768 B, int8 16,384 B plus scales, 768 heads. S20 ≈ 20 MB. Mapping its high-precision heads to SR16/SR8 frees about 6.0 MB per sequence.
  - **GPU-h:** each arm-cap is about 9.7 M generated tokens, which at ≈1,100-1,400 tok/s is 2.0-2.5 GPU-h. There are 12 primary arm-caps (6 arms × 2 caps), which is 24-30 GPU-h. The secondary 80 MB row is 3 arms, about 7 GPU-h. Calibration is about 1 GPU-h. The total is 32-38 GPU-h, below the 64 GPU-h cap, with about 3-4 h wall on 9 gs15 GPUs.
  - **Borrowed effects:**
    - +9.4 / +5.0 is S20 − PK (E-0118 p2, MATH-train, 120 × 3).
    - 4/40 vs 18/40 is RTN-8 vs Weyl-8 (E-0063, GSM8K dev).
    - 70.8 → 85.6 is bf16 SR on Qwen3.5-9B (2611.12127, 590 items).
    - 54.0 → 79.5 is INT8 RTN → SR on Qwen3.5-9B AIME (2611.01864 Table 20, quoted from objections.md, not read by me).

```repair
repair:
- {id: "K2", answers: ["WIN cannot choose the best method (pooled SR WIN and LoReS adoption could both fire) -> win_kill: nested comparisons M1-M0, M2-M1, each plan against its RTN twin, and LoReS against the best of ours, with one stated recipe per outcome", "tie with the RTN twin would still adopt the SR kernel -> win_kill: SR is adopted only if it beats its own RTN twin by the margin; a tie ships no kernel", "SR16 helpful but SR8 harmful still adopts SR8 -> win_kill: M2 is judged against M1 (SR16 kept), so SR8 is retired separately", "uniform ALL8/ALL16 early stop discards mixed-width effects (E-0072) -> poc: the uniform pre-test is removed; the first slice is a mixed-plan contest at 128 MB, and Table 20 already settles uniform INT8 SR vs RTN on 9B", "80 MB infeasible without eviction (75.5 MB KV + 9.1 MB state) -> poc: primary caps are 96 and 128 MB, fully retained 16K is feasible; 80 MB is a secondary eviction-assisted row with the p2 KV path named for every arm", "released LoReS ignored -> poc: LoReS released INT8-value-SR is an arm priced from the released code; the decay-half INT4/6 variant is unreleased and is not in the contest", "precision unmeasured (paired variance not in packet) -> poc: the SE is a projection from p2 and is measured on the first 120-item slice before the rest", "cost inconsistent -> arithmetic: 12 primary arm-caps plus the secondary row, 32-38 GPU-h"], changed: "Contrast: from a three-menu pooled comparison to nested menus (M0 ⊂ M1 ⊂ M2) with RTN twins and released LoReS INT8. Decision rule: adopt SR16, SR8 and LoReS independently from paired contrasts with one recipe per outcome. Mechanism: unchanged (bias), now as an option-level addition. Test: uniform stop removed, caps moved to 96/128 with 80 as a secondary row, SR-aware per-head cost calibration added as the feasibility fact.", dropped: ""}
```

```searches
searches:
- {query: "LoReS GitHub camail-official README (released backends and formats)", where: "GitHub", hits: ["github.com/camail-official/LoReS"], open: "README lists INT8 value-axis SR (HF fake-quant, vLLM packed INT8); INT4/INT6 and decay-half mixed precision are not listed; license type not shown; Qwen3.5-9B example commands only"}
- {query: "arXiv 2611.01864 appendix G.1 Tables 19/20 (HTML, offset 100000)", where: "arXiv HTML", hits: [], open: "the fetched text ended before appendix G.1, so Tables 19/20 are taken from objections.md and are not verified by me"}
refs:
- {id: "repo:camil-official/LoReS", title: "LoReS: Quantizing Recurrent Language Models Is Easier Than You Think (code)", url: "https://github.com/camail-official/LoReS", checked: "2026-12-14"}
```

**Not verified:** LoReS Tables 19/20 (AIME 54.0 / 79.5 and the GSM8K axis numbers). I only have them as quoted in the gate. The first slice does not depend on them, because it measures SR vs RTN directly on 4B.
