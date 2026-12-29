I have read the records. Below is the input for the researcher. It is read-only: nothing was run.

---

## 1. Evidence

- **The decision X makes.** Whenever memory is full, X lowers the unit (one state head, or one KV head's K or V) whose price per freed byte is lowest. The price is "half the squared first-order effect of its error on later log-probs", measured on calibration text (facts.md:5). Swapping in GGA+PW's gradient cost changes almost nothing (rank .97–.99, question.md:337).
- **Within one byte class, X's price orders head sets correctly.** For the five sets of 1.97 MB and the four of 2.21 MB, X and the replayed KL give the same order: Y<J<G<U<F and A<Z<C<D (rival236.txt:2,5).
- **Across sizes and widths it fails.** Over 8 unseen sets, X's price orders the replayed KL at .19 and the loss of right answers at .048. A price fitted from replays gets .929 and .786 (fit236.txt:22-23). One example: X prices set L (6.29 MB) at 0.0141, below set S (0.55 MB) at 0.0207, but the replayed KL of L is 800 against S's 88.5 (rival236.txt:2,5).
- **How finite damage grows as width falls.** Median price at 6/4/3/2 bit is .004 / 2.22 / 2.22 / 28.3; 4 bit costs as much as 3 bit (ratio 1.34, question.md:407). In layer-0 heads 16 and 17 the order reverses: 9.8 / 419 / 138 / 53 nats at 6/4/3/2 bit (question.md:409). The cause is scale feedback: taking the scale from the unrounded state removes 91–92 % of the 4-bit error (question.md:410). A price that only grows as the error grows cannot represent this.
- **Forecasts are far off for larger cuts.** For row cuts, X forecast 1.4 where 11.8 was measured, and .02 where 4.5 was measured (question.md:460).
- **At depth X is worse; at shallow cuts the fitted price is worse.** At X's end state for cap .50, the end state chosen by the fitted price (H) has 23 % less KL(uncut‖cut) and 43 % less KL(cut‖uncut) (read236b.txt:44-45). At 8 MB freed: −29 % and −49 % (read236b.txt:38-39). At 2 MB freed, H's choice has 339 % more KL than X's (read236b.txt:20). On real gradual queues H is +6.1 % worse (question.md:412).
- **Why the fitted price fails as I read it.** It is fitted from 1,438 random joint cuts on 80 texts (fit236.txt:1), with roughly 3,200 unit×width prices to estimate. The queue then picks the units whose prices happen to be underestimated (the optimizer's curse).
- **The accuracy room is not bounded.** The stand-in in room257.txt (arms at .80 counted up to the .50 reach) gives at most +3.2 points. It is not an upper bound: XF3, under the same .50 cap, scores 73.0 at N4 against the stand-in's 65.8 (question.md:430; room257.txt:4). On the counters task, X scores 63.3 lines right against 70.6 with nothing cut, and that scorer's intervals are about ±1–2 (question.md:462).

## 2. Question, then problem

The question in question.md (why HX1017 is best) is superseded by the user's request of 12-30 (user_words.md:454-456): a score better than the gradient family. I work from this question: **does X's estimate of each unit's price order the queue's marginal choices wrongly where the queue actually operates, and does that cost answers?**

- **If yes:** the price is replaced and the queue stays as it is. That is a score of the project's own on the decision D1 rests on.
- **If no:** score work on this menu closes, and only reach (the wall) is left.

**Problem.** The price is a small-error expansion of an open-loop codec error around the uncut model. That is correct for shallow cuts (read236b.txt:2-9). At the depth the .50 caps reach, it is wrong by 23–49 % in KL. It cannot see that damage can fall as the width falls.

**Gain in answers: unknown.** KL ordered the loss of right answers at .905/.952 across head sets (question.md:406), but no comparison at depth has been scored on answers.

**Cheapest measurement that settles it.** Fork at the token where X reaches its .50 end state (the step-215 harness), on N8 maths, puzzles and counters. Apply X's end widths in one arm and H's in the other, and continue. Counters noise is about ±1–2 lines; MATH/Zebra about ±7 at 200×2. M = 3 points (or 2 counter lines). If H−X ≤ 0 on all three, write "no defensible gap" for pricing.

## 3. Hypothesis

**Cause.** Each unit's damage is nonlinear in its own error, through saturation and closed-loop scale feedback. This makes X's ratio between widths wrong (4→3 vs 6→4 vs 3→2). Interactions between units are not the cause: damage is additive, power .98 (fit236.txt:13).

**Strongest rival.** H's end-state advantage comes from the joint fit picking up interactions or the cut pattern, not from per-unit damage. Or: KL differences at depth do not reach answers, because answers are set by reach.

**Intervention that separates them.** Measure the prices directly, one unit at a time with no fit, and replay the end state those prices choose.
- Per-unit nonlinearity predicts KL within about 10 % of HJ, i.e. 15–25 % below XJ.
- The rival predicts it stays at XJ's level.

**What kills mine:** the direct end state is not ≥10 % below XJ on the 40 held-out texts.

## 4. Idea: direct closed-loop price (DCP)

**Rule.**
- For each unit u and each width w in its menu, compute D(u,w): the mean over 8 calibration texts (cut at token 2,048) of the KL(uncut‖cut) summed over the next 2,048 tokens. Only u is lowered. The codec runs in closed loop exactly as deployed (stored = codec(S) every token, scale taken from the stored state).
- The price of a step w→w′ is D(u,w′) − D(u,w), divided by the bytes it frees. A step to any lower width is allowed, so a unit may skip a width.
- Everything else stays as in X: queue, menu, write correction, irreversibility, KV units.
- When errors are small, D tends to X's price, so no switch or constant is needed. It is not fitted, so it has no regression noise. It is measured from the uncut model, as G-55/G-57 require.

**Concrete case: layer-0 heads 16 and 17.**
- X's price grows with the size of the open-loop error, so it takes 6→4 first, as the cheap step.
- DCP sees 6→4 = +409 nats and 6→2 = +43 nats for 11,520 B (question.md:409). It sends both heads straight to 2 bit and never parks them at 4.
- Step 242 found 38 reversal heads. How often X parks them at 3–4 bit is in the queue logs; count that first.
- The second case is the 4≈3 width law. DCP should send heads 4→3 (2,048 B) before steps that X rates as cheaper.

**Cost.**
- About 3,200 replays per text (768 heads × 4 widths, plus 64 KV units × 2), on 8 texts. That is roughly 18 times the 1,438 rows of step 236a; time one text first, the budget is about 3 GPU-h.
- No added work at run time: it is a table lookup, as in X.

**Predictions.**
- Summed KL of the real gradual queue: DCP 10–25 % below X at N4/N8 .50. The source is HJ at −23 % in one cut (read236b.txt:44); the real-queue figure is not known.
- Answers: unknown. Measure KL first. X is 63.3 on counters at .50 and 58.2 at N8 .50 (question.md:462, 431).

**What retires it.** DCP's real-queue KL is not ≥5 % below X's at .50. Or counters at .50 come out ≤ X + 0.5 lines.

**Simplest controls.**
- C1: X's own first-order form, with the closed-loop error measured over 2,048 tokens in place of the one-step error. If C1 gains as much, the cause is the error estimate, not the nonlinearity.
- C2: H refitted on the plans the queue actually visits (the actquant-style surrogate the user named). If C2 gains as much, the cause was the fitted price's noise off the queue's path.

**Nearest published method.** Fisher-guided allocation (arXiv:2611.35589, abstract: "grounded in the empirical Fisher information") and GGA+PW's gradient price. Both decide widths from a local second-order sensitivity. DCP decides from each unit's measured finite damage under the deployed closed-loop codec, which can fall as the width falls.

**Repeats from tried.md.**
- Single-head direct JSD (G-55, p68) and "gradient beats chunked JSD at 7 MB" (CHARTER:32). Those used 512-token windows, an open-loop codec and static plans. The difference now: a 2,048-token closed loop (damage builds up to 2,048 tokens, facts.md:10), and marginal choices inside a gradual queue at depth.
- Steps 236b, 240b and 243 used prices fitted from random joint cuts. DCP has no fit.

---

## Answer for the researcher

My recommendation is to fix how each unit's price is measured, not to change the queue, the menu or the codec. X's first-order price orders head sets correctly when they free the same bytes, but it misorders them across sizes and widths, where the queue's marginal choices are made at .50. It also cannot see that some heads take less damage at 2 bit than at 4 bit.

Whether this costs answers is unknown. The 0–3-point "room" in room257.txt is not a real bound, because XF3 beats it by 7 points under the same cap.

1. **First, the deciding measurement:** a fork from X's .50 end state, X's widths against the fitted price's widths, on maths, puzzles and counters. If neither side wins, write "no defensible gap" for scores on this menu.
2. **Then the idea:** direct closed-loop per-unit prices, with two controls. One keeps the first-order form but uses the closed-loop error. The other is the actquant-style surrogate refitted on the plans the queue visits, as the user proposed.
