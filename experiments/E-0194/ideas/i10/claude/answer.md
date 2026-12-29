**What decides the design:** fact 3 turns scoring a whole path into predicting the KL rate of single plans. Fact 2 failed because its picks were never measured, so here the final pick can only be a path that was actually measured.

## 1. Competing explanations, and the one best supported

**Why fact 2 failed.** There are three candidate explanations:
- **(a) Fits off the path.** The 40 random or block-wise plans sit far from where real queues go. The search then goes where the fit is least constrained.
- **(b) The optimizer's curse.** Under any noisy fit, picking the minimum selects the units whose price came out too low by error. KV-COBRA (2609.24298) shows the same thing: its exact DP lowered the surrogate's distortion by 12–16 % while perplexity got worse.
- **(c) No real gain is left.** X's order matches the gradient order at rank correlation .97–.99, and step 257 found 0 to 2 points of room.

How to tell them apart:
- (a) and (b) predict that picks which are measured and refitted converge to X or better.
- (c) predicts that even the best measured path stays within noise of X.

The record has never measured a pick, so it cannot separate these yet. The design below separates them by round 2.

**Fact 3 changes the scoring problem.** Under X's half-way plan, the KL per token is flat (2.9 to 3.2) once cuts stop. So the KL rate depends on the plan in force, not on the time since a cut. This gives the cost of a nested path P₀ ⊂ P₁ ⊂ … :

  J(queue) = Σₖ (tₖ₊₁ − tₖ) · r(Pₖ)

- The cut times tₖ follow exactly from bytes, because KV bytes grow only with the token count.
- So the predictor only needs r(P), the KL a token of one fixed plan. That is what the new harness measures (fact 5).

Damage adds up closely: power .98 in step 236a, cross terms .77 to 1.47 in step 275. With additive increments θᵤ, J = Σᵤ θᵤ(T − tᵤ). A pairwise exchange argument, like Smith's rule for scheduling, then shows that cutting just in time with the least θ per freed byte is the best order. That is X's greedy rule, including KV cuts, which become cheaper per byte as the text grows. So **X's search is right and only its prices need replacing**: the loop learns θ, and the greedy rule stays.

**Still unexplained:** step 255 found a 2-bit stretch that was later raised again still leaving 23–28 % of its KL 1.5K tokens on. Fact 3 was tested on one plan only. Test 0 below checks it.

## 2. Design

**Predictor.**
- There is one increment θᵤ,ₛ for each unit u (768 state heads, 64 KV heads' K or V) and each step s down the menu: 3,264 in all.
- A plan is coded by which steps it has taken, so jumps such as 8 → 2 are sums of steps.
- Model: r(P) = m_text · (Σ θ x_P + η (Σ θ x_P)²).

**Prior.**
- θᵤ,ₛ ~ N(ψₛ πᵤ,ₛ, (τ πᵤ,ₛ)²), where π is X's price retaken at the half-way plan (fact 7).
- There are six ψₛ, one per kind of step (four state, two KV). These are global calibration numbers, not groups of units.
- τ and η are fitted by marginal likelihood. No constant is set by hand.
- The prior variance is proportional to π because fact 6 shows errors of a factor of 0.15 to 40 relative to X.
- The model is Bayesian linear regression with a closed-form posterior over 3,264 dimensions, on CPU. Each window's noise is taken from replicate runs started 1e-6 apart (fact 5: .06 of 3.2).

**Data, round 0** (about 2,300 plan-windows, about 7 GPU-h):
- X's own N4 and N8 paths at .50, at 12 prefixes equally spaced in freed bytes, on the 32 calibration texts.
- The cuts already measured in fact 6 and step 236a, kept as data.

**Texts.** Fitting uses the 32 calibration texts: the uncut model's own generations on calibration prompts. Each window starts at the token tₖ where the path reaches Pₖ. The verdict uses the 40 unseen texts (fact 8).

**Search with uncertainty.** Thompson sampling, which needs no exploration constant:
- Each round draws 16 θ samples from the posterior.
- Each sample builds a queue with X's greedy rule for N4 and N8 at .50.
- Every queue is measured at its 12 prefixes on 16 texts (3,072 windows, about 9 GPU-h), then the model is refit.
- The final pick is always a measured queue, the one with the lowest measured J on the fitting texts. A cut the predictor underprices but nobody measured can never be chosen.

**Rounds.**
- Stop when the posterior expected gain of the best queue drawn next round is below the paired standard error of J.
- At most 5 rounds plus the verdict, which keeps the run under the 64 GPU-h cap.

**Cheapest decisive results.**
- **Test 0 (about 1 GPU-h).** Measure fixed-plan windows at X's 9 prefixes on the 40 texts of fact 3. Compare the J they predict with the measured gradual bins. If the ratio's 95 % interval lies outside .90 to 1.10, the path formula is dead and so is this design. The 10 % comes from the size of the final bar. Forecast: it passes (fact 3 is flat within ±6 %).
- **Test 1 (round 1, about 16 GPU-h total).** If the best measured queue is not at least 10 % below X's J on the fitting texts, stop. Failing on texts it was tuned on means it cannot clear fact 8 on unseen texts.

**Forecast.**
- Any KL gain should come from the late queue, where X prices big jumps 4 to 40 times too high (fact 6) while overall damage runs above its price (fact 4: 25 against 19). Whether that reaches 10 % is unknown; round 1 measures it.
- Answers: even a 10 % KL gain is capped at about 2 points at .50, because cut order cannot move the length wall (ROOM, step 257).

**Why fact 2 does not already exclude this.** Fact 2 differed in four ways: no prior, fitted far from the path, one refit, and its picks never measured. Here each of those is reversed, and an unmeasured pick cannot be chosen at all.

## 3. Against the record

**The question is half right.** The loop can beat X on KL, but at .50 the room in answers is the wall, not the order. The place where X's price fails worst is the kept-key-rows menu: step 286 measured 11.8 against a forecast of 1.4, and arm M gained +7.2 and +4.5. The same loop applies there unchanged. However, the user doubted row cuts on 12-30 at 05:43 ("그냥 pruning으로 느껴지는데"), so rows are a second application only if the researcher keeps them.

**Charter tension.** CHARTER §3 excludes "Additivity / decomposition … analyses" and "partial-document scoring of candidates". The path formula and the 2,048-token windows are both. The user's later word ("예측기를 쓰면 되는데 actquant 처럼", 12-30) and the reopening of JSD (12-26) allow a predictor, but do not explicitly lift that clause. Here the windows only fit the predictor, and the verdict stays whole-text gradual KL followed by answers. The researcher should confirm this reading.

**Nearest published work:**
- [AMQ, 2509.12019](https://arxiv.org/abs/2509.12019) is the "actquant" loop the user quoted: a fitted quality predictor, NSGA-II search, true evaluation, archive update and refit. It works on static weight bits per layer. It has no nested or irreversible path, no memory that grows with the text, no recurrent state, and no prior taken from a gradient price.
- [KVTuner, 2502.04420](https://arxiv.org/pdf/2502.04420v1) searches KV precision offline and keeps it fixed during generation.
- MetaKV (2609.07966) chooses one configuration when the request arrives and never reselects during generation.
- 2611.28318 is a warning: its equal-byte gains in NLL turned into an accuracy loss. This is why answers stay the final gate here.

No published work found fits a predictor to schedules that lower precision step by step during generation ([search](https://arxiv.org/pdf/2512.19206v1) and [RateQuant](https://arxiv.org/pdf/2605.06675) checked).

Requirements:
- 12-30 05:47 "예측기를 쓰면 되는데 actquant 처럼": met by the fit → Thompson search → measure → refit loop, with AMQ named as its base.
- 12-29 17:00 "더 나은 점수, 방법, 해결책을 찾는게 목표": met because the pick must beat X on measured J, then on answers (fact 8).
- 12-28 21:44 and G-89 (no accuracy in the score): met, since the target is label-free KL.
- 12-27 19:33 "묶는건 … 굳이": met with one θ per unit; ψₛ is a prior per kind of step, never a decision group.
- 12-28 09:48 "휴리스틱 배제" and the facts' "no hand-set values": met because ψ, τ and η come from marginal likelihood, the noise from replicates, Thompson sampling needs no exploration constant, and the 10 % bars come from fact 8.
- 12-29 23:41 (no token positions): met, since tₖ are times a plan is held, derived from bytes; no unit is split by position.
- 12-28 07:49 (the text ends when everything is lowest): met, because J counts only up to the end the queue reaches.
- 12-26 20:31 (a published method is only a base): met; AMQ's loop and X's greedy rule are the base, and the new part is the path formula with a prior from X and picks restricted to measured queues.
- 12-30 05:43 (row cuts doubted): rows are kept out of the main design and offered only as a second application.
- 12-28 08:54 (no new independence tests): met; additivity is taken from steps 236a and 275 and not re-tested.
