# Research review 1228-0345

## Recommendation

**Keep step 179 running, but add the state-last arm (L) to the cells where every arm reaches the end, and run r = .50 before r = .70.** As launched (R, P, G, U/V), step 179 can show that ours reaches further than the baselines. It cannot show that lowering the state jointly is better than lowering it only when forced, which is the user's "how".

**Why this is the question now.** The project's own forecast (`forecast179_served.txt`) says our arms barely differ, while the measured evidence says early state lowering may cost points.

| Cell | R (nats a text) | Queue | State last | PM-KVQ, 8-bit state | Texts cut, P / R |
|---|---|---|---|---|---|
| N4 .60 | 1.03 | 0.83 | 2.45 | 7.62 | 20.6 % / 0 |
| N8 .60 | 1.92 | 1.76 | 2.57 | 10.09 | 3.5 % / 0 |
| N16 .60 | 1.87 | 1.81 | 2.12 | 10.24 | 0 / 0 |
| N16 .70 | 0.39 | 0.38 | 0.44 | 2.98 | 0 / 0 |
| N4 .50 | 1.01 | 0.76 | 3.36 | 9.82 | 64.6 % / 15.8 % |

- **The forecast gaps are too small to see.** The record converts roughly 4 to 12 nats to one point (plan.md Open decisions; last review D2). The queue's "19 % less than R" at N4 is 0.2 nats.
- **R lowers the state where it need not.** At N16 .60 and at every .70 cell an 8-bit state fits to the end, yet R ends at 5.2 to 6.3 mean state bits for a forecast gain of 0.05 to 0.65 nats over state last.
- **The measured downside is large.** At the old caps, on texts P8 ended, P8 scored 94.7 against R 87.7 at N16 and 96.1 against 92.9 at N8 (log 00:15, 23:48; a selected set, so descriptive). P8 beat R overall at N16, 88.5 against 86.5. Partner p91 found the cheap heads' price low by 2.90 times [1.19, 4.93] (log 00:56).
- **The price has mis-ranked accuracy before.** A2 beats the squared-cost widths although the price calls it 1.8 times worse (plan.md Open decisions).

**The test.** Run arm L (spec written, not launched, log 03:11) at N8 .60 on the packed engine, paired with R (r2785, r2786). That is about 3 GPU-h. With no new run, also read R minus P at N8 .60 on texts both ended.

- **If L is level with or above R, or P leads R on co-ended texts:** the state price is too low for free generation. The method becomes per-head damage a byte inside each memory, with the state lowered only when KV is at its floor. Skip our-method variants at .70 and do not spend on the queue's accuracy at .60.
- **If R leads L by 3 or more with the interval above 0:** joint order is credited for the first time against the right rival. Then run the queue against R at .50, the only ratio where the forecast gives it room.

**Against continuing unchanged.** That yields a clean baseline table, which is needed. But the pooled .60 verdict will be carried by N4 reach (P cut on 20.6 % of texts), and the frozen reading already says order is "credited only against state last" (plan.md step 179), an arm not in the run. The .70 cells cost a third of about 98 GPU-h for a forecast tie.

**Strongest unmeasured alternative: dropping tokens when memory is full.** At .50 every arm stops when full and the text counts as wrong (ours 3.7 to 15.8 % of texts). Below 2 bits or eviction is the only lever there, and the user's question on it is still unanswered (RESEARCH.md Queue). The cheapest observation is free: the share of cut texts in the .50 runs bounds what eviction could recover. Buy a fork test (about 0.5 GPU-h) only if that share is the main loss.

## Progress

**Six hours.**
- **Main run read at three lengths.** R scored 98.2 / 91.5 / 86.5 at N4 / N8 / N16. It beats KV only at matched widths at N4 (+5.2 [2.8, 8.0]) and the hand order at N4 (+2.8 [1.0, 4.8]).
- **Not shown.** R is not separated from state last (+1.0 [-0.8, 3.0]) and not ahead of P8 at N16.
- **Baselines fail for different reasons.** P8 loses only by running out of memory. GGA+PW static (11.8 / 4.0 / 0.5) fails through its state codec: our own static plan with corrected writes had 69.5 at N4. 2611.38968 (0.0 at N4) fails on 2-bit KV with no exact window.
- **Settled.** The exact window stays (12.0 nats without it). The reinforcement term does not change the order (.99). One KV head is the right unit (64 of 64 contrasts).
- **Frame rebuilt on the user's words.** Ratio caps, window 128, one KV code with signs, and a packed KV store (bit for bit, 4.4 against 21.9 GiB).
- **Stepwise state widths.** The write law passes at 6, 4, 3, 2 bit (r2761).
- **Not read yet.** N4 .60 is whole but ungraded for arm V (`read179a60a.txt`), so no result at the new caps exists.

**Last direction (D1 D2 D3).**
- The window gate was answered: it stays.
- The widths test (D2) ended on its law rule, "untested, not refuted". Step 178 then passed the law cell by cell, so D2's question is open again inside the queue.
- "No further order-against-order arm" was kept, apart from L, which the user stopped at 00:38 (r2720, r2724, r2730 ended early, under 1 GPU-h).

**Three days and root cause.** The arc ran from forgetting law, to first joint win, to a per-head joint allocator, to finding that reach and the state codec carry nearly all measured accuracy. The stall has one cause: the price is fitted to mean KL on fixed texts, and every decision it makes that accuracy could check is either within noise or came out the other way. The fix is to test the price only where it disagrees with state last by more than the noise, which is the test above.

## Work bought twice

The old-cap table (R, H, O, L, P8, K8, cSG, U8 at three lengths) became "history only" at 01:45. I did not sum the hours; it is tens of GPU-h.

- **Cause.** Four inherited settings were listed nowhere: the 256 window (from E-0098), the floor cap, the 4.45-bit state floor (from E-0136), and a different 2-bit KV code per arm. Each surfaced through a user question (goal_sources 00:38 to 01:45).
- **Record on file, not applied.** The last review's D3 asked for one specification per baseline including its KV quantizer. The baselines went out at 22:00 to 23:00 without it.
- **The one change.** Have the spec generator print a settings row per arm (KV code, window, state codec, write correction, cap formula, origin of each constant) and compare the rows across arms before launch. Step 179's single engine does this in effect; keep it as a rule.

## Uncertainties

- **Packed-store distance for P.** The -.00165 nats a token (r2787) is expected to be negative: the tokens were sampled from the BF16 engine, so the mean is minus a KL. The open point is its size, seven times R's (-.00023) and about 11 nats over a 7,000-token text, as large as P's forecast damage. Explain it before N8 P is scored.
- **Acceptance (a).** The charter asks for a win over the best static plan that fits. Our own static plan with corrected writes is not among step 179's arms; G and U round to nearest.
- **Nats to points.** The conversion is rough.
- **Scope.** I made no literature search, because the recommendation lies inside the project's records. I ran no code and wrote nothing.
- **Read.** PROMPT.md, last.md, CHARTER.md, RESEARCH.md, goal_sources.md (12-28), plan.md (Open decisions, steps 178 and 179), log.md 12-27 22:08 to 12-28 03:43, `forecast179_served.txt`, `read179a60a.txt`, jobs.jsonl (five runs).

```review
direction: {next: "Keep step 179 running; add arm L (state last, same menu) at N8 .60 on the packed engine paired with R, read R - P on co-ended texts, and run r = .50 before r = .70", why: "The forecast separates our arms by under 1 nat at .60 and .70, and R lowers the state where an 8-bit state fits to the end, while measured evidence (P8 over R on ended texts, cheap heads under-priced 2.9x, A2 mis-ranked) says the state price is too low; as launched the step shows reach, not the order", evidence: "forecast179_served.txt (N8 .60: R 1.92, Q 1.76, L 2.57, P 10.09; N16 .60 state 5.75 bit in R vs 8.00 in L); log 00:15 r2713 P8 88.5 vs R 86.5, ended texts 94.7 vs 87.7; log 23:48 r2670 96.1 vs 92.9; log 00:32 r2716 R - L +1.0 [-0.8, 3.0]; log 00:56 cheap178 x2.90 [1.19, 4.93]; plan.md step 179 reading: order credited only against state last", test: "L against R at N8 .60, 200 items x 2 seeds, paired with r2785 and r2786; plus R - P on texts both ended, no new run", cost: "about 3 GPU-h; the split reading is free", decide: "if L is level with or above R, or P leads R on co-ended texts, then lower the state only when KV is at its floor, skip our variants at .70 and spend on .50 reach; otherwise (R - L >= 3 with the interval above 0) credit the joint order and run the queue against R at .50"}
blockers: []
```
