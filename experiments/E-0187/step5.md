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
- L4: HX1017, quantisation stopped at generated token 4,096 (existing driver action stopq by schedule; the state keeps the error it has). Rows run only
  for items whose HX text is longer than 4,096; the other items keep their HX outcome, which is identical by construction (checked: the first 4,096
  tokens of L4 must equal the HX row; if under 90 % of rows match, L4 is compared as an unpaired-prefix arm and said so).
## Outcomes (paired item bootstrap, 10,000, rng 0; pooled and per task)
Primary: truncated length min(n, 16,384); shown with cap rate and accuracy. Recovery R(X) = (len_HX - len_X) / (len_HX - len_EE), CI by the same bootstrap.
Gate: R(A8) CI lo > 0.5, else 8 bit is not a stand-in for exact and P2 / PW are read only as "8-bit" arms.
- 2BIT: R(P2) - R(PW) CI > 0.  WIDE: CI < 0.  BOTH_NEEDED: CI contains 0 and R(P2) + R(PW) < 0.7.  EITHER: CI contains 0 and the sum >= 0.7.
- EARLY: R(L4) CI hi < 0.5 of what remained possible (computed only over items longer than 4,096 in HX).  LATE: CI lo > 0.5.  else UNRESOLVED.
Three primary contrasts (group, timing, gate): each reported, no correction, stated.
## What each result changes
- 2BIT: the budget question becomes how to cut 2-bit error at equal bytes (Q9 does not); a cost must be fitted to length, not KL.
- WIDE: Q9's remaining wide-head error or its commit pattern matters; look at Q9 by width.
- BOTH_NEEDED: no head-group price; per-head additivity is in doubt and allocation by summed prices loses its basis.
- EARLY: protect the state at the start of generation. LATE: adaptive precision late in a long generation is possible.
## Limits
Raising 421 heads to 8 bit adds more bytes than raising 347 mixed ones: a group effect is not a per-byte effect. HX plan only. Same 634 items were
used to form the hypotheses about length, so a positive result needs fresh items before it is a claim.
## Cost
~1.8 GPU-h per full arm (EE measured ~1.7), L4 ~1.3: ~6.7 GPU-h. Used 27.7 of 34 -> raise to 40. Smoke: 2 rows, 64 tokens per plan.
## From the inputs
Codex read a2 asked for timing before a head group; its test on Q9 prefixes at 4k and 8k is run here on HX at 4k (the incumbent; Q9 needs new driver
code). Group and timing run together because they answer different questions and share all references.
