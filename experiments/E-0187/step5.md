# E-0187 step 5: which state error lengthens the reasoning (plan for review, 2026-12-22)
## Known (634 fresh items, same prompts, seeds, cap)
- acc / cap %: exact 92.4 / 7.4, HX1017+quad 83.8 / 14.5, Q9 82.0 / 17.8. On the 501 items all three close, accuracy is 98.6-99.8 % and mean length
  4,476 / 5,590 / 5,755 tokens. The loss is mostly longer reasoning that meets the cap.
- Q9 cuts forced-window KL 2.1x (S) to 2.4x (T) against HX and does not shorten reasoning. Its read error vs HX by width (T): 2 bit 0.94, 3 bit 0.66,
  4 bit 0.46, 6 bit 0.25, 8 bit 0.13. So the error both arms share sits mostly in the 421 two-bit heads (of 768).
## Hypotheses
- H-2BIT: error of the 2-bit heads lengthens reasoning. It explains why Q9 changes KL but not length.
- H-WIDE (rival): error of the wider heads does it. Step 4 points here for closing: exact wide heads raised p(</think>), exact 2-bit heads lowered it.
- H-ANY (rival): any error above a small level does it, from either group.
- H-EARLY vs H-LATE (Codex read a2): the damage is done by the first ~4k tokens and is not undone by an exact state later, or it needs the error to continue.
## Arms (free generation to 16,384, HX kernel, quad, PW queue, KIVI K3, L40S; existing EE / HX rows are the references). Diagnostic: NOT equal memory.
- P2: 2-bit heads raised to 8 bit, others as HX1017. PW: every wider head raised to 8 bit, 2-bit heads as is. A8: all heads 8 bit (check that 8 bit ~ exact).
  Only plan files change; no new kernel code.
- (DEFERRED) L4: HX1017, quantisation stopped at generated token 4,096 (existing driver action stopq by schedule; the state keeps the error it has). Rows run only
  for items whose HX text is longer than 4,096; the other items keep their HX outcome, which is identical by construction (checked: the first 4,096
  tokens of L4 must equal the HX row; if under 90 % of rows match, L4 is compared as an unpaired-prefix arm and said so).
## Outcomes (FROZEN after review v5, before any output; paired item bootstrap 10,000, rng 0; pooled, and per task as description)
L = mean of min(n, 16,384) in tokens. Benefits: G2 = L_HX - L_P2, GW = L_HX - L_PW, GA = L_HX - L_A8. Interaction I = GA - G2 - GW.
(I < 0: overlapping benefits; I > 0: complementary.) Conditional effects: 2-bit given wide fixed = GA - GW; wide given 2-bit fixed = GA - G2.
- A8 first. STRONG if GA CI lo > 0.5 x (L_HX - L_EE) = 677 tokens; this is substantial recovery, not equality with exact. Otherwise WEAK: P2 / PW are
  read as limited to the 8-bit codec.
- Group: G2 - GW CI > 0 -> 2-bit heads carry more; < 0 -> wider heads carry more; else group unresolved.
- Interaction: CI of I excludes 0 -> non-additive (sign reported); CI inside +-339 tokens (a quarter of the HX - EE gap) -> additive within that margin;
  else additivity unresolved.
- Every contrast is shown with accuracy, cap and finished-wrong. A length gain without an accuracy gain is not a success.
L4 is deferred: stopq keeps the past error, so a failure to recover would not separate a corrupted state from a diverted text.
## What each result changes
- One group dominates: the next equal-byte test spends bytes on that group. Additive: summed per-head costs fitted to length are worth testing.
- Non-additive: prices must be conditional on the other group; summed prices lose their basis.
## Limits
Raising 421 heads to 8 bit adds more bytes than raising 347 mixed ones: a group effect is not a per-byte effect. HX plan only. Same 634 items were
used to form the hypotheses about length, so a positive result needs fresh items before it is a claim.
## Cost
~1.8 GPU-h per arm, ~5.4 GPU-h. Used 27.7 of 34 -> raise to 36 (margin for smoke and scoring). Smoke: 2 rows, 64 tokens per plan.
## From the inputs
Codex read a2 asked for timing before a head group; its test on Q9 prefixes at 4k and 8k is run here on HX at 4k (the incumbent; Q9 needs new driver
code). Group and timing run together because they answer different questions and share all references.
