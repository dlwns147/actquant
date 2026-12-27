# Research review 1227-2145

## Recommendation

**Stop testing the score on the order of lowering. Test it on the bits instead: let the price choose the state's last widths at a held forgetting law, and run that plan where those widths are live for the whole text (the KV-only arm).** The main run (arm R) and the baselines the user ordered go on beside it.

**Why order is closed.** Five results in this window say that any lazy, sensible order gives the same answers at these caps:

- Step 159 (`read159.txt`): GRAD 89.0, JLg 88.8, JL 89.0, JK 88.0, against a ceiling of 89.8. Texts past the first lowering in both arms: 294 / 293 right.
- N16 ceiling (r2298): JC − JK is +3.0 [0.8, 5.2], about one interval half-width.
- Solver (`solve164r.txt`): exact 2.9, greedy 2.95, one fixed ranking 3.0, state last 3.5 nats at N16. KV only is 253 and static 423.
- Reinforcement term (`wid171.txt`, `mainR164.txt`): R and the sum of squares give nearly one plan (rank correlation .99, 2 % in price).
- Kernel and unit choices cost nothing either way (r2312).

On file, about 125 nats went with about 10 points (KV only against joint at N8). So every order question is worth a tenth of a point. Arm R will beat the published arms, but so would JK; it cannot show the user's "how".

**Where the score does make a large call.** `wid171.txt` prices A2 at 30 to 36 and the price-chosen plan at 17 to 19 per 2,048 tokens, at equal bytes. In a KV-only arm the state sits at its last widths from token 0. My arithmetic from the N8 forecast (KV only about 125 to 130 nats with A2) puts the price-chosen plan near 70. That is a forecast of roughly +3 to +5 points over KAr (83.0), which would bring the fixed-state rival close to JKA (89.8).

**Why this was not run.** At 19:46 and 21:36 the log declines it because "older gradient plans lost accuracy to HX1017" and "A2 gave more right answers than the squared-cost plan (step 99)". Those comparisons were made while the forgetting moved with the widths:

- Step 99's lead was +7.3 natural but +2.8 with the enforced end (`plan.md` 712), so mostly stopping.
- Step 112 / 114's I7 lost 12.3 with assembled constants, not a held law.
- Step 142 removed exactly that confound at 06:09.

I found no arm with price-chosen widths under a held law. If one exists, this recommendation falls.

**Against continuing.** Continuing gives the baseline table tonight, which is needed. But its fixed-state rival uses A2, a plan the project's own price calls 1.8 times too noisy. A reader, or the user, can ask why the fixed state was not the best one.

**Strongest alternative: a class where the cap binds for most of every text.** The user asked for this on 12-27 03:0x. Its cheapest observation is free: rerun `solve164r` with every text running to the limit. If state last or a fixed ranking then sits 20 nats or more above greedy, build a long-item panel. From the present 16 to 94 % gaps on 3 to 4 nats, I expect it will not.

## The test

1. **Fit and check (about 1.5 GPU-h).** Fit constants so the price-chosen widths carry A2F's law, as was done for U6 / U4 in step 159B. Check on unused texts with the same .03 limits.
2. **Precheck (about .5 GPU-h).** On 32 fixed texts from token 0, measure KL and sure-token loss for the price-chosen plan against A2, both at the held law. Stop if the measured damage is not at least 25 % lower.
3. **Accuracy (2 to 3 GPU-h with refill).** KV-only arm on N8, 400 texts, paired with KAr (r2072) and JKA (r2015). Freeze the forecast first.

- **If it gains +3 or more with the interval above 0:** the score chooses the bits. The fixed-state rival is upgraded, and joint against it shows what timing really adds.
- **If it is flat or loses:** the noise price does not order width plans by accuracy even with the law held. The score then needs the term it misses (step 112's key-copy slips, closing), and the method is claimed as law plus lazy lowering with a calibrated forecast.

## Progress

**Six hours.** The score became a calibrated damage forecast:

- Damage is linear in the price (exponent 1.10) and adds over units (.99, 1.14) (`exch164.txt`).
- KV and state share one unit with no fitted constant (refit164: .7 to 1.4 of forecast, post hoc).
- A one-time floor of 1.6 to 1.9 nats was found and removed from the prices.
- Slow heads are under-priced by write reinforcement (post hoc; f169 is running).
- Head-wise KV widths are cheap in the kernel (+1 %), and a packed store and refill now work.
- Rivals: PM-KVQ at N16 is 64.5, and K8 at N4 is 82.0.

Against the goal, no arm of ours beat a simple order.

**Last direction (D1 D2 D3).**

- 157a passed, but state last (.982) and bytes (.964) rank as well.
- 157b and 161 ordered 75 % and 73 % of exchanges, but no better than a ranking without horizon, so not passed.
- "+3 over JKA where schedules differ" was tested once (GRAD − JK +1.0) and is open.
- The 9B frozen forecast was not done.

**Three days.** The arc ran from who ends, to the forgetting law, to the first joint win, to finding that laziness carries that win.

**Root cause.** The problem as posed (floor caps, which order) has almost no accuracy left in it. The one decision with room, the last widths, is still set by an older rule on evidence that step 142 voided. This is the 15:52 lesson recurring: only the order line was reopened. The change: each stopped line in `plan.md` carries its stated reason, and a result that removes a reason lists every line it reopens.

## Lost or bought twice

- **Units the user had already rejected.** Forks and arms in 157b, 159, 159M and 161 used head groups and token blocks. G-62 (12-17) said head level only. Prices had to be redone per head (p164h), and 161's main run was stopped unread. My rough count is 12 to 18 GPU-h partly reusable. Cause: the rejected designs (groups, stride 1, 2-bit base) are not in the standing-rules line of `RESEARCH.md`. Put them there.
- **Baselines relaunched on a misreading.** K8 was not the arm asked for; its N16 parts are unread (about 5 GPU-h). The user corrected the baseline set five times between 21:06 and 21:40. Cause: arms were launched before the definition was said back. The Queue table of 21:4x fixes this if it is confirmed before launch.
- **Step 156.** About 6 GPU-h on a replication the user called unrelated. All three reviews, mine included, had said to finish it.

## Uncertainties

- The 70-nat and +3 to +5 figures are my arithmetic, not a solver run.
- 2-bit heads may not hold the law; the fit in step 1 will show.
- cU8 (8-bit state, 2-bit KV, no exact window) may tie ours at N16. The window check (first in Open decisions) should not wait for the port.
- Arm R's spec shows `cmp2: A2`; I could not confirm whether A2F's loss is on.
- I made no literature search; priors k46 to k49 are from today.

```review
direction: {next: "Let the price choose the state's last widths at a held forgetting law (A2F's, by refitted constants) and test that plan in the KV-only arm on N8 against KAr and JKA; main run R, baselines and the window check go on; no further order-against-order arms", why: "Order of lowering is worth about 1 nat (a tenth of a point) at these caps by five results, so no score can show there; the widths are the one decision where the price differs by 1.8 times, and the evidence used to decline it predates the held law of step 142", evidence: "read159.txt GRAD 89.0 / JLg 88.8 / JK 88.0, ceiling 89.8; r2298 JC - JK +3.0 [0.8, 5.2]; solve164r.txt exact 2.9, state last 3.5, KV only 253 nats; wid171.txt A2 30.1 / 36.0 vs R 16.9 / 19.4; plan.md 712 step 99 +7.3 natural, +2.8 enforced; log 19:46, 21:36", test: "price-chosen widths + A2F law vs A2 + A2F law: law check, then KL and sure-token loss on 32 fixed texts, then KV-only N8 400 texts paired with KAr (r2072)", cost: "about 1.5 + 0.5 + 2 to 3 GPU-h", decide: "if +3 or more over KAr with the interval above 0 then the score sets the bits, the fixed-state rival is upgraded and joint is read against it; otherwise the noise price does not order plans by accuracy even at a held law: add the missing term (key-copy, closing) and claim law + lazy lowering with a forecast"}
blockers: []
```
