Records read (E-0190 log and plan through 09:32, RESEARCH.md, charter, E-0128 p73/p76, the retired-claims file); writing the review now.

# Research review 1223-0945

## Recommendation

**Run the one measurement that the account of HX1017 has not yet risked: does the state-plan gap depend on the KV width?** Launch DB7+RSR at KV2 (tag R2, specs already made) and both plans at KV4 on the 634 items, while the HG7 verdict finishes.

Every local-error width cost has failed. The only cost that reproduces HX1017 differs from them in one ingredient that the records isolate: it was measured with the KV cache quantized.

- E-0128 p73 found that turning KV3 on, not stride, changes the band prices (band ratio 4.7 at 2 bit, 10.0 at 3 bit, `results/probes/p73.md` point 2).
- The first-order version of the same idea changed only 3–4 % of head widths and was retired (E-0144 p1, `knowledge/graveyard.jsonl` G-0174).
- RESEARCH.md still carries "K3 KV makes state errors ~100x first-order (E-0145)".

Together these say the KV effect on state prices is real, finite-size, and invisible to gradients. Nobody has tested its direct consequence in generation: if KV noise sets which state heads are expensive, the HX1017 − DB7 gap must move with the KV width.

### The test

| Cell | Status |
|---|---|
| HX1017+RSR, KV3 | done, 89.6 (r16) |
| DB7+RSR, KV3 | done, 82.0 (r27) |
| HX1017+RSR, KV2 (RH2) | done, 84.2 (r38) |
| DB7+RSR, KV2 (R2) | specs made, never run |
| HX1017+RSR, KV4 | new; `brj190.py` line 7 accepts U4 |
| DB7+RSR, KV4 | new |

- **Primary reading:** the plan gap (HX1017 − DB7) at KV2, KV3 and KV4, paired on the same items and seeds. It is +7.6 [5.1, 10.1] at KV3.
- **Freeze before output:** "depends on KV" means the gap changes by at least 4 points between KV2 and KV4 with the CI of the difference off zero. This mirrors the stage 4 interaction rule.
- **Cost:** about 2.4 GPU-h per arm, 7.2 in total, roughly 1.3 h wall. The 08:45 status showed 12 idle GPUs.
- **MATH:** if the pooled reading is unresolved, repeat the three arms on the 88 items × 2 new seeds (about 0.4 GPU-h per arm). One seed on 88 items has already misled once (r32 against r52).

### What each outcome changes

- **Gap grows at KV2 and shrinks at KV4.** The state plan must be chosen conditional on the KV width. That is the reason for a joint method to exist, and it gives D1 a concrete case where joint beats separate. It also means part of the 14–20 point KV2 loss on MATH (r63) may be a state plan tuned for KV3. The next step is a price for state error as seen through a quantized cache.
- **Gap flat across KV widths.** "KV on" is not why HX1017 wins. The account reduces to "these heads matter", found by a cost measured with 8 heads together. Separable KV and state costs then stand on direct evidence, and the "why layers 10–17" question should go to what those heads hold, without a conditional joint cost.
- **Gap shrinks at KV2.** The account is wrong in sign; stop building on it before the joint DP.

### Why this before the blind Codex round on "why layers 10–17"

The HG7 result (r64, 55.2 vs 53.0 vs 67.5 unfinished) was a low-risk prediction. HG7 was already known to equal HX1017 on MATH under the old codec (53.5 vs 55.8, p73), and HX1017 is H7 plus HG7's layers 10–17 by construction. The run shows the equality survives RSR and non-benchmark prompts, which is useful. It does not test the stated cause.

The band 10–17 was also picked after seeing 8 scored plans (`plan.md:194`). The project scope forbids heuristic layer lists, and the cost is a JSD that charter §3 excludes. A theory round built on the band would inherit both problems. The KV-width test costs less than the round and tells it which question to answer.

### A candidate mechanism to hand to that round

This is my hypothesis, not on file. A KV quantizer with step Δ turns a small upstream perturbation e into code flips. Against a reference with the same KV width, the stored difference has energy near Δ·|e|, not e². That would be:

- linear in the state error, so an extra bit halves the cost instead of quartering it;
- proportional to the KV step, so worse at KV2;
- invisible to a straight-through gradient.

It fits E-0144 and the E-0145 factor in kind. It does not obviously fit p73's finding that early-layer costs fall with KV on against a KV-off teacher. A forced replay can separate the two: state error at two amplitudes, KV on and off, scored against a same-KV reference. Do it only after the generation cells show there is something to explain.

### Compared with continuing

The current course is sound: the HG7 verdict on 634, then the MATH interaction, then Codex. I would keep all of it and insert the three cells now, because they run on idle GPUs and decide the shape of the joint plan that is listed as the next step.

### Strongest alternative nobody has measured

Read-shaped rounding of KV keys was chosen at 03:52, and its condition was met at 06:39 and again at 09:32. It has not been opened.

- **Prize:** KV is 94 % of the bytes, and KV2 costs 3.6–5.4 points pooled and 14–20 on MATH.
- **Cheapest observation:** offline replay of nearest vs read-shaped vs sign-broken at KIVI g128 2 bit, about 1 GPU-h.
- **Behaviour screen:** if read-shaped separates from the sign-broken control, run it on the 88 MATH items × 2 seeds at 16,384. Zebra loses only 3.5 points to KV2, and MATH must not be screened short (user note 12-23, `goal_sources.md:155`).
- **Rival:** NOVA-KV at equal bytes (log 06:03).
- **Ordering:** start it in parallel through a delegated agent. I rank it second only because the user's 12-23 instructions put state first and the incumbent's root cause before new candidates.

## Progress

### Last six hours (03:45 to 09:45)

- **Stage 3 (r27):** the plan matters. HX1017+RSR is 89.6 against DB7+RSR 82.0. RSR carries to DB7 (+12.2 [9.2, 15.3]).
- **Stage 4 (r31, r38, r32, r63):** KV2 costs 5.4 points at compressed state and 3.6 at FP16 state. On MATH with new seeds it costs 19.9 and 13.6. The interaction of state format with KV width is not shown (−6.2 [−15.3, 2.8] on MATH).
- **Stage 5 (r43, r48, r50):** three width costs failed.
  - The absolute output cost lost by 42.8 points on 166 items.
  - The residual-scaled cost got 3 of 10 between-layer exchanges right.
  - Its plan W5S had the lowest forced KL and scored 80.3.
- **Restore probe (r55):** late forced KL is error accumulated in the state. Restoring the state removes 65–79 % at once. Plans differ in regrowth rate, not in the late level.
- **MATH replicate (r52):** HX1017+RSR beats the exact decode state by 10.2 points [4.5, 16.5] by stopping 2,182 tokens earlier. Finished answers are right 97–99 % in every arm, so MATH accuracy at this cap measures stopping.
- **Off benchmark (r60, r64):** HX1017 finishes 14.5 points more often than DB7 on 200 prompts it was not chosen on, and HG7 matches it.

### What the last chosen direction established

- **D1 (output-space price under RSR):** tested fully and refuted. A within-layer gate at 91 % said nothing about trades between layers. The futility rule and the written forecasts kept the cost to about 1 GPU-h per failure.
- **D2 (KV key rounding):** its trigger is confirmed, the prior-work check is done, and the test is not started.
- **Never tested:** RSR step speed in the packed engine. It was due at the last review and is still in "Next (4)". G-97 makes it a condition of the RSR claim; it costs under 0.5 GPU-h.

### Over three days

The project went from "no own method wins" to RSR at +5.8 at equal bytes. It also went from "exact state is the ceiling" to "the benchmark gap is a stopping effect".

### Root cause of the stall

Width costs stalled because all three priced error at a clean operating point, one head at a time. The records since 12-17 already said the consequential effect appears only with the cache quantized and is not first-order. The evidence was in E-0128 and the graveyard, and it was not connected until the user asked for a root analysis at 08:46. The idea existed; it was not chosen.

## Uncertainties

- I read logs, plans, result files and two probe reports. I read no raw rows and did not open the E-0145 record itself.
- KV4 runs through `brj190.py` by its assert only. I did not check the memory ring or the specs for U4.
- A KV4 − KV3 difference may be small, which leaves the KV2 − KV3 pair as the informative one.
- One seed on 634 items leaves the MATH part noisy.
- I ran no literature search this round. The recommended direction is inside the project, and the last review's outside alternative (Plane at 7 MB) is unchanged and still unmeasured.

```review
direction: {next: "Run the plan x KV-width cells now: DB7+RSR at KV2 (R2, specs exist), DB7+RSR and HX1017+RSR at KV4, on the 634 items; read the HX1017 - DB7 gap at KV2 / KV3 / KV4 before the blind round on why layers 10-17 and before the joint DP. In parallel open the KV key-rounding offline replay (chosen 03:52, trigger met) and measure RSR tok/s.", why: "Three local-error width costs failed; the only cost that reproduces HX1017 differs by being measured with KV quantized, a finite effect that the first-order version could not see. That cause has never been tested in generation, and it decides whether the joint plan needs state costs conditional on the KV width.", evidence: "E-0190 r27 (89.6 vs 82.0, +7.6 [5.1, 10.1]), r43 (W5O -42.8 on 166), r48 (3 of 10), r50 (W5S 80.3, lowest forced KL), r64 (HG7 55.2 vs 53.0 vs 67.5), r38 (RH2 84.2), r63 (KV2 -19.9 / -13.6 on MATH); E-0128 results/probes/p73.md point 2 (KV on is the factor, band ratio 4.7-10; HG7 53.5 vs HX1017 55.8 already known); knowledge/graveyard.jsonl G-0174 (OP-Eq8 changes 3-4 % of heads); plan.md:126 (R2 = DB7 spec), brj190.py:7 (U2 / U3 / U4)", test: "Paired HX1017+RSR - DB7+RSR accuracy at KV2, KV3, KV4 on the same 634 items and seeds; frozen rule: gap change KV2 to KV4 of at least 4 points with CI off 0", cost: "3 arms x about 2.4 GPU-h = 7.2 GPU-h, about 1.3 h wall on idle GPUs; MATH repeat on 2 new seeds about 1.2 GPU-h if unresolved", decide: "if the gap grows at KV2 and shrinks at KV4 then state plans are priced conditional on the KV width and the joint method is built on that coupling (forced replay of state error at two amplitudes, KV on / off, same-KV reference, to fix the price); otherwise keep separable costs, drop 'KV on' from the account of HX1017 and send the layers 10-17 question to what those heads hold"}
blockers: []
```
