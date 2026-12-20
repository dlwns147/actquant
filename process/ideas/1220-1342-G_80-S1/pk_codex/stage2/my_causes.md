## What fails first

Eq. 8 prices HX1017 at **5.3846 / 1.8681 = 2.88 times** DB7, yet HX1017 wins by 14.09 / 9.80 percentage points under nearest rounding. Under quad, the observed advantage remains 9.36 / 15.20 points. Its paired uncertainty and exact metadata parity remain unverified.

The first visible failure is often **losing control of an already viable answer**. In `mathtrain|algebra|1037`, nearest reaches the correct vertex coordinate and continues verifying until the cap. Cases `1003` and `1091` similarly revisit elementary calculations. Conversely, quad finishes `105` with the correct boxed value inside its reasoning and announces readiness to generate the answer, then stops. `1044` gives the mathematically correct intersection but receives zero.

The A0 length breakdown weakens a simple exposure-time explanation. HX1017 wins even in the 2–4K bin, and its advantage declines in the longest bin. Nearly unchanged K3-on/off replay correlations weaken KV repricing as the missing ingredient. The scale-shadow result rules out treating suppression of norm growth alone as sufficient.

## C1 — Repeated rounding destroys useful updates selectively

Eq. 8 evaluates the importance of individual writeback errors along a reference trajectory. A head repeatedly receiving small, similarly directed updates can lose the accumulated change even when each individual error appears cheap. Subsequent writes then operate on an increasingly incorrect state. Quad changes this accumulation, but its clipped reconstruction and temporally related phases need not remove it equally across heads.

The allocation difference is substantial. E-0159 p1 records **491 versus 421 two-bit heads**, and 69 versus 163 three-bit heads for DB7 and HX1017. DB7 exposes 70 additional heads to the most aggressive rounding. If those heads preserve progress through repeated verification, losing their updates can make the model revisit completed work.

**Distinct prediction.** On an independent fixed-token calibration capture, the quad-to-nearest squared-error ratio should decline materially with uninterrupted recurrence. E-0170 p1 gives a mean ratio of `(1.007 + 1.050)/2 = 1.029` at write 63 and `(0.708 + 0.699)/2 = 0.704` at write 511. I predict approximately **32% relative decline** across those horizons, with the late advantage substantially reduced by restoring the reference state every 64 writes. C2 requires no such reset effect. Refute C1 as the allocation explanation if the heads HX1017 promotes show no greater reset-sensitive accumulation than the heads it demotes under actual quad/PW.

This explains `1003`, `1037`, `1091` and potentially the other capped losers. It leaves `105`, `1044` and early malformed finishes unexplained.

**Share — derived ceiling.** The quad width contrast contains 28.71−16.13 = **12.58 points** of MATH completion difference and 17.49−12.27 = **5.22 points** on ZebraLogic. These are possible contributions through caps alone. Their causal attribution remains unmeasured.

## C2 — Width costs miss fragile transitions between reasoning and answer production

A head can contribute little average error yet determine whether the model continues reasoning, enters the requested answer format, or ends the turn. A finite state perturbation crossing one of those decision boundaries changes the subsequent token sequence. Average squared sensitivity can undervalue such heads even when their accumulated state error is modest.

The raw ZebraLogic records reveal this failure directly. At seed 162002, **eight of nine** HX1017 quad finished failures were unparsed. `2x6-181` stops after announcing readiness. `3x3-250` and `3x3-274` emit structured answers that fail parsing. Nearest scores all three correctly. `2x6-191` instead parses with 83.3% cell accuracy, a genuine counterexample to a pure formatting account.

**Distinct prediction.** Among DB7 quad's excess finished failures over HX1017, I predict approximately **8.9 points** are unparsed or prematurely terminated, extrapolating the observed failure composition: `(15.20−5.22) × 8/9 = 8.87`. A pure accumulation-to-cap account predicts zero excess through this channel. Refute this prediction with E-0170’s original scored ZebraLogic rows if most excess failures parse successfully and contain incorrect assignments. The extrapolation is uncertain because the observed sample comes from HX1017 and one seed.

This explains `105` and the ZebraLogic cases. `1044` could instead reflect scorer normalization. It leaves prolonged repetitive verification and the measured replay crossover unexplained.

**Share — derived.** Finished failures account for **9.98 points** of the ZebraLogic width gap. On MATH they offset the completion advantage by **3.22 points**. Neither account establishes the remaining deficit against fp32 state, which lacks a matched verdict.

```causes
causes:
- {id: C1, mechanism: "Repeated low-bit writeback erases useful accumulated updates in particular heads.", predicts: "32% decline in quad/nearest error ratio from writes 63 to 511, E-0170 p1, attenuated by state resets", rival_predicts: "No necessary reset-sensitive decline", refuted_by: "Actual quad/PW replay shows no excess reset-sensitive accumulation in HX1017-promoted heads", share: "12.58 MATH / 5.22 ZebraLogic pp completion channel (derived)"}
- {id: C2, mechanism: "Finite state errors change reasoning-to-answer and termination decisions that average sensitivity undervalues.", predicts: "8.87 pp excess unparsed or premature ZebraLogic finishes, extrapolated from E-0173 seed 162002", rival_predicts: "0 pp through this channel under a cap-only account", refuted_by: "E-0170 original scored rows show predominantly parsed incorrect assignments among excess failures", share: "9.98 ZebraLogic pp finished-failure channel (derived), 8.87 pp attributed to answer production (guess)"}
```