## K1

- **title:** Which 16-bit recurrent-state recipe, if any, should replace the fp32 state before KV enters 2-bit, tested as a matched-schedule contest at three per-sequence caps
- **root_question:** At a per-sequence cap where progressive KV with an fp32 state is pushed into 2-bit KV reads, which same-byte 16-bit state step (fp16 round-to-nearest, fp16 stochastic rounding, bf16 stochastic rounding) lets a hybrid allocator delay KV2 entry and beat PK (progressive KV, fp32 state) by at least 0.04 accuracy on 8-16K MATH outputs? And if none does, can the 16-bit state step be removed from the cap-family menu at that cap?
- **contribution:** If a 16-bit step wins at a cap, the joint allocator's ladder at that cap gets a state-width step before any KV 3→2 step. The recipe that ships is the cheapest one that is non-inferior to the best, not the one a causal story favours. If no 16-bit recipe reaches +0.04, the 16-bit state step is retired for 8-16K MATH output on Qwen3.5-4B W4 at that cap, and PK stays the incumbent. No other state widths (GGA+PW, int8) are retired by this test. Builders of hybrid serving stacks (HybridQuant's "KV first" order; the vLLM and Nemotron fp16/SR state default) would act on it.
- **source_type:** bridge (our observation × published accounts that disagree)
- **source:**
  1. arXiv:2611.12127, Lost in Rounding. On Qwen3.5-9B, bf16 RTN gives 70.8% and 223 cap hits. Same-width integer-hash SR gives 85.6% and 113 cap hits (FP32 gives 118). Removing it removes the case that SR is a recipe worth including.
  2. arXiv:2612.07603, StateTier §5.2 / Table 1 (read this session). On Qwen3.5-9B MATH-500, an fp16 running state loses 2.1±0.8 points against fp32 and bf16 loses 11.1±1.2. The paper does not state the rounding mode. Its §3.1 analysis assumes per-step rounding. Removing it removes the "plain fp16 may suffice" rival, which is the most important comparator.
  3. arXiv:2611.38968 (state is a rounding error on the memory axis; SR worst at 4-bit). Removing it removes the "state compression is not worth bytes at long context" rival.
  4. E-0100 (audited hold). On 4B at 32K, a bf16 state loses 23.8 points. The rounding mode of that run is not in the record. This is the only measured premise that a 16-bit state damages our units.
  5. E-0111 (PK .603, LS .607, KV2+fp32 .430 at 144.83 MB) and E-0108. These define the incumbents and the cost of 2-bit KV reads.
  6. New this round, E-0118 p1 (120 MATH-train items × 3 seeds): PK needs at least 65.5-72.5 MB per sequence. At 160 MB, state compression from token 0 (SPK) differs from PK by −0.6 (SE 2.65). At 64 MB PK is infeasible while SPK reaches 55.6%. Removing it removes the lower end of the cap family. The record shows PK infeasible below about 70 MB, so caps start above that.
- **first_pass:** Stage-1 entry 1 (SR at GGA widths), repaired in stage 2 and now repaired again. Three objections drove this round. The same-cost fp16-RTN and bf16-SR comparators were missing. The static KV3+fp32 early stop is not an upper bound for a progressive schedule. One cap cannot order the family (D-094).
- **thesis:** Serves D1 (G-31 b) and D-094: the best KV and state setting at each cap as output length grows.
- **hypothesis:** The method is a state-width step in the progressive ladder. fp32 state is kept while the reservation allows. When the next KV step would be 3→2 bits, the state drops to 16 bits instead. KV then follows the PM-KVQ-style progressive schedule (16→8→4→3), and 2-bit is entered only after the 16-bit state is already in place. Three recipes implement the step at identical bytes and an identical switch rule:
  - fp16 RTN: the zero-engineering default, StateTier-style.
  - fp16 SR: the Nemotron-3 production recipe.
  - bf16 SR: the Lost-in-Rounding recipe. It has a wider range and 7 mantissa bits.

  Mechanism 1 (kept): the step frees about 25 MB, which defers KV2 entry from about 10.7K to about 14.8K tokens at 125 MB. 2-bit KV reads are costly (E-0079 / E-0108). The recipe prediction is open: fp16 RTN and fp16 SR may tie.
  Mechanism 2 (weaker, dropped as the primary): the gain comes from the progressive schedule's KV3 floor, not from the state. It cannot be told apart without a same-schedule state control, so it enters as an arm (C-GGA) instead of a cause.
- **rival:** Two rivals, both eligible as arms:
  1. Plain fp16 RTN suffices (StateTier). Prediction: fp16-RTN ≈ fp16-SR ≥ PK+0.04. The method still wins, and the shipped recipe is fp16 RTN.
  2. The 16-bit state loses on 4B long output regardless of rounding (E-0100 read as width). Prediction: every 16-bit arm ≤ PK+0.02, ≈ LS.
  
  Outcome the WIN rule excludes: all three 16-bit arms at PK ±0.02, with the same-schedule GGA+PW arm equal to them. That would show the schedule, not the state width, is the active ingredient.
- **estimand:** For each cap, the paired difference (best shippable 16-bit arm − PK) and (best shippable arm − LS) on the 556 item × 3 seed MATH set. Also the pairwise differences between the 16-bit arms, in a fixed order. The item is the independent unit; seeds are averaged within item.
- **poc:**
  - Units: E-0111's 556 MATH items with A0 output 8-16K, 3 seeds, 16,384 cap, scorer finalize87. The 8-12K and 12-16K bins hold 1,628 items in the screen pool.
  - Caps: 144.83 MB (the E-0111 anchor), 125 MB, 105 MB. Two caps are new and sit above the E-0118 PK floor of about 72.5 MB. Where PK cannot reach 16,384 tokens in all-2-bit KV, it uses its SnapKV-D fallback (E-0118 definition). The share of items where it binds is reported. PK needs 93.3 MB at 144.83, 73.5 MB at 125 and 53.5 MB at 105, against 2-bit KV capacity of 20K, 15.9K and 11.6K tokens respectively.
  - Arms per cap: PK; LS (GGA+PW late switch, static KV3); C-fp16RTN; C-fp16SR; C-bf16SR; C-GGA (same progressive schedule, same switch point, state to GGA+PW 5.78 b). The last is the same-schedule control for the schedule-vs-state confound; E-0111's LSP_pm is the nearest previous attempt (−0.050). C-bf16RTN is dropped because E-0100 and StateTier already show it fails at −11 to −24 points.
  - Same runner, same GPU type, same vLLM 0.35 fake-quant path for all arms.
  - SR implementation: the lowbias32 integer hash from arXiv:2611.12127's appendix, in software. It does not need the hardware `cvt.rs` flag (CC 10.0 only), so it runs on RTX PRO 6000 (SM120). Using the paper's published code costs little. Recreating it in our fake-quant GDN write is the one engineering step.
  - Feasibility checks first, one-item smokes: (i) maximum |state| over 8 traces fits fp16 range; if not, fp16 arms are invalid and that is a feasibility result; (ii) the rounding mode used in E-0100's bf16 arm; (iii) byte accounting of the 16-bit arms at 16K against the cap.
  - Stages: Stage A is seed 1 at 144.83 and 105 for all 6 arms (about 8 GPU-h); it checks feasibility and gives the pilot paired variance. Stage B is the full 3 seeds at all three caps. There is no early stop on a static arm.
  - Precision: E-0111's PK−LS paired half-width was ±0.024 on these items. C−PK correlates less, so a half-width of about ±0.03 is a projection (not measured). A +0.04 margin is resolvable only if the true effect is about 0.07 or more; otherwise the interval will straddle it and the result is inconclusive.
  - Guardrail: RULER-hard 8-32K, 50 items per task and length, on the winning recipe and PK at 144.83.
  - GPU-hours: about 3.5K tok/s per arm per GPU. One arm-cap-seed is about 0.6 GPU-h; 6 arms × 3 caps × 3 seeds ≈ 32 GPU-h. With a 1.4× overhead for SR and the slower state path (E-0118 saw SPK about 41% slower than PK; the overhead is a projection) this is about 45 GPU-h, under the 64 GPU-h cap. Wall clock is about 6 h on 8 parallel GPUs, with stage A in 2 h.
- **win_kill:**
  - WIN at a cap: the best 16-bit arm beats PK by ≥ +0.04 with a paired 95% lower bound > 0, and beats LS with a lower bound > 0, and RULER-hard is within 0.005, and no <8K-bin loss beyond its interval. In addition, that arm must be non-inferior to C-GGA (lower bound of difference ≥ −0.02). If it is, the 16-bit step is the active ingredient. If it is not, the schedule ships as the new incumbent and no 16-bit claim is made.
  - Which recipe ships: the cheapest one whose paired difference to the best 16-bit arm has a lower bound ≥ −0.02, in the order fp16 RTN < fp16 SR < bf16 SR.
  - KILL at a cap: the upper bound of (best 16-bit arm − PK) is below +0.04. This retires the 16-bit state step at that cap for 8-16K MATH only. PK stays the incumbent. Other caps and other widths are not decided by it.
  - Inconclusive: the interval straddles +0.04 with a lower bound ≤ 0. No ladder change. The extension is more items, not seeds: the full 1,628-item pool at about 3× cost, one cap and two arms at a time.
  - Family claim: the ladder rule "state-width step before KV 3→2" is stated only for caps where WIN holds. A WIN at ≥2 of 3 caps supports it for the family; one cap does not (D-094).
- **secondary:**
  1. fp16 SR vs fp16 RTN and bf16 SR vs fp16 SR give the bias-vs-resolution read at 16 bits. They never enter WIN.
  2. Cap-hit rate and exact-repetition share per A0-length bin.
  3. Per-cap KV2 entry token and the share of items that reach it.
  4. Whether PK's fallback binds, and how often.
  5. Weyl-8 at 12.6 MB as the next ladder point, only if a 16-bit arm wins.
- **arithmetic:**
  - Bytes: KV per token is 2,048·b + 512, so KV2 4,608, KV3 6,656, KV4 8,704. fp32 state is 50.33 MB, fp16 25.17 MB, conv 1.18 MB, bf16 window ≤ 4.16 MB.
  - At 144.83 MB, C at 16,384 tokens is 109.05 + 25.17 + 1.18 + 4.16 = 139.6 MB with KV3 throughout, which fits.
  - At 125 MB the KV budget after the 16-bit state is about 98.6 MB. KV3 reaches about 14.8K tokens, then KV2.
  - At 105 MB the KV budget is about 78.6 MB. KV3 reaches about 11.8K tokens, and KV2 is entered for the tail.
  - Cost: about 45 GPU-h for 108 arm-cap-seeds, labelled above. Reuse of E-0111's PK and LS rows at 144.83 would save about 3.6 GPU-h, but only if they came from the same GPU type and runner. That is priced separately from recreating them.
  - Borrowed effects, all labelled: SR recovery of 14.8 points at bf16 (arXiv:2611.12127, Qwen3.5-9B, no KV compression, 32K); fp16 −2.1 vs bf16 −11.1 (StateTier, 9B, MATH-500, 16K, rounding mode unstated); PK−LS ±0.024 (E-0111, 556 items); PK floor of 65.5-72.5 MB (E-0118 p1, 120 MATH-train items, projection to these items).

**Counterexample test on the repaired rule.**
1. The objection's case: PK .603, LS .607, C-SR .66, C-fp16RTN .69. WIN fires, and the recipe that ships is fp16 RTN (cheapest, non-inferior to the best). The SR story is secondary, so the rival cause also satisfying WIN no longer changes the action.
2. All 16-bit arms .64 and C-GGA .64: the non-inferiority-to-C-GGA clause stops the 16-bit claim. The schedule ships and the ladder keeps no state-width step.
3. fp16 overflows: fp16 arms are invalid. Only bf16 SR remains, and it is judged on its own.
4. PK's fallback binds on many items at 105 MB: the cap is labelled with the binding share. A WIN there is read against the fallback-priced PK, not an inflated one.
5. A third recipe (cheaper qualified: fp16 RTN) that serves both settings is chosen by the shipping order. An interval crossing the margin gives no ladder change, and the item-count extension is named above.

```repair
repair:
- {id: "K1", answers: ["FP16 plain rounding left out of the final comparison -> arms C-fp16RTN, C-fp16SR, C-bf16SR at an identical schedule; the shipped recipe is the cheapest non-inferior one (win_kill)", "static KV3+fp32 early stop is not the upper bound of a progressive schedule -> the slice-1 gate is removed; stage A only checks feasibility and pilot variance", "one cap cannot order the family (D-094) -> three caps (144.83 / 125 / 105 MB); WIN and KILL are per cap; the family claim needs >= 2 of 3 caps", "556 independent units, not 556 x 3 -> the item is the unit, seeds are averaged within item, and the PK-LS +/-0.024 is labelled a projection for C-PK", "the schedule, not the state width, may be the cause -> same-schedule C-GGA arm and the non-inferiority clause", "cause tied to WIN -> WIN is the contest; bias vs resolution is secondary only", "PK floor and fallback at lower caps -> E-0118 p1 is used for the cap choice (> 72.5 MB) and the fallback share is reported"], changed: "The mechanism is now a state-width step in the progressive ladder; the test is a 6-arm x 3-cap matched-schedule method contest with a per-cap shipping rule; the early stop is gone; the new comparators are fp16 RTN and bf16 SR.", dropped: ""}
```

```searches
searches:
- {query: "StateTier 2612.07603 Table 1 fp16 bf16 running state Qwen3.5-9B MATH-500 rounding mode", where: "arXiv (WebFetch of the paper)", hits: ["arXiv:2612.07603 Run Exact, Rest Compressed"], open: "The rounding mode of the fp16 and bf16 running states is not stated. Whether fp16 RTN holds for 4B under a KV cap is untested."}
refs:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", url: "https://arxiv.org/html/2612.07603v1", checked: "2026-12-14"}
papers:
- {id: "arXiv:2612.07603", title: "Run Exact, Rest Compressed: Slot-Efficient Recurrent State Caching for Hybrid LLM Serving", date: "2026-12", result: "MATH-500 vs fp32 running state: fp16 -2.1±0.8 (Qwen3.5-9B ZS), -0.6±0.7 (27B), -0.9±0.5 (Nemotron); bf16 -11.1±1.2 (9B), -2.1±0.7 (Nemotron). Accuracy runs up to 16K tokens, 2 samples per problem over 500 problems.", assumption: "A running state in a low-precision format is rounded again after every update (§3.1).", endpoint: "Paired MATH-500 accuracy change vs fp32 state, hybrid serving throughput.", open: "Rounding mode not stated; no KV compression or per-sequence cap; no 4B result.", contradicts: "arXiv:2611.12127 on whether fp16 needs SR (not directly; different widths)"}
```

**Not verified:** the rounding mode of E-0100's bf16 arm, and whether the E-0111 rows are on the same GPU type and runner as the new arms. The overhead factor of 1.4 for SR is a projection. I did not re-read the lowbias32 appendix of arXiv:2611.12127; its use rests on the objection's citation.
