You are one of four independent models; do not run tools, answer from this text. This is ROUND 2: below are the setting, the four blind answers of round 1 (yours among them), and three checks made since on finished runs. Read the others, correct yourself where the checks refute you, and converge on ONE next step or say plainly that there is none.

# CHECKS MADE SINCE ROUND 1 (finished runs, no new GPU)
A. Closing hazard on GIVEN text (Opus, Fable, part of Gemini) is REFUTED as the measure of the length effect. 88 maths / 91 puzzle texts of the uncut model, 4,096 given tokens after a cut; sum of p(</think>) turned into a chance to close, against the share of free texts that ended by about the same length. Maths: nothing lowered 4.2 % forecast / 2.3 % real; W (162 slow cheap heads, 2 bit) 7.3 / 38.6; D (slowest quarter, 2 bit) 8.8 / 56.8; C (third quarter, 2 bit) 7.1 / 7.4; four other cuts 4.2 to 6.9 / 5 to 7. Over ten arms the rank correlation with the share that closes is .47 on maths and -.49 on puzzles: harmful cuts raise the hazard too, yet their texts end least. So the shortening comes from WHAT THE MODEL WRITES after the cut. (Given texts were chosen as still thinking at 6,144 tokens.)
B. What W does to free text: the right maths answer is on the page equally often in all arms (about 80 %); of those texts nothing lowered closes 23 %, W 83 %. W lowers the entropy of the next-token law at unsure tokens (uncut p < .5: -.075) and raises it at sure ones (.9 to .99: +.083); harmful cuts raise it everywhere. KL on given text cannot call W a gain.
C. A label-free value from FREE texts: share that ends x share whose final answer equals the uncut model's own final answer on that item. Ten arms, 100 maths + 100 puzzles x 2 seeds, value | right rate: maths nothing 22|22, W 76|74, D 70|69, C 17|18; puzzles nothing 47|47, W 38|46, D 12|14, C 1|2, and six others within 2 points; rank correlation .99 and 1.00. LIMITS: on these items the uncut model is always right when it ends, so this is close to correctness by construction; 26 of 100 maths items have an uncut ended text; it values a whole plan (about .4 GPU-hours each), not a unit.
D. Two learned prices on real queues, 40 unseen texts: 6.1 % and 4.1 % MORE summed KL than X's gradient price. Price learning on given text is closed.
THE USER'S LIMITS, again: no right/wrong labels in the score; "ending" alone as a score was called heuristic, but using it is allowed if it follows from the goal and is not hand-set; no added forgetting; contribution must be in the METHOD; explained from tokens and logits, not accuracy alone. Later stages by the user's word, not now: token position inside the KV, memory shared between texts.

QUESTIONS, at most 600 words, numbered:
1. Is the value in C an acceptable basis (does it follow from "finish within the memory, as the uncut model would"), or is it right answers under another name? What published work is nearest?
2. If acceptable: how does it become a decision for single units and moments (state heads and KV heads in one queue) without fitting noise? Give the exact estimator, its cost, and how it keeps long puzzles, which the plan XW loses by 16 to 22 points.
3. What in the written text (which tokens, which logit margins) explains B well enough to PREDICT, before any free text, that W shortens and C does not? One quantity, one formula, checkable on the replays on file (full next-token entropy, KL, p of the given token, max p, for each arm and token).
4. One cheapest decisive test (3 GPU-hours at most), its kill number, your forecast.
5. Or: STOP here. Then rank these changes of setting for the user by the chance of a real method contribution, one reason each: (a) token position as a unit, (b) memory shared between texts, (c) widths that may also go up again, (d) no new method: finish X as it is on a second model with measured peak memory.

# SETTING AND ROUND 1 PROMPT
You are one of four independent models (Codex, Gemini, Claude Opus, Claude Fable); the lead has written an own view apart. Do not run tools; answer from this text. Research question: a hybrid LLM (Qwen3.5-4B, weights fixed at 4 bit: 24 GatedDeltaNet layers x 32 heads, matrix state S 128x128 a head, S <- g(S - b k (k'S)) + b k v', read q'S; plus 8 attention layers with a KV cache) writes one text of 4K to 16K tokens under a FIXED memory. When memory is full, the next unit (a state head: 8 > 6 > 4 > 3 > 2 bit, or one KV head's K or V: 4 > 3 > 2 bit) with the least damage a freed byte goes down, state and KV in ONE queue ("X": damage = squared first-order effect on later log-probabilities in 2,048-token closed-loop replays). When all is at 2 bit the text ends there.
THE USER WANTS a contribution of OUR OWN in the METHOD: a problem that arises when state and KV are lowered together while the text grows, its root cause (from tokens, logits, errors, not accuracy alone), and a solution that follows from it. Not a mix of published methods, no hand rules, no added forgetting knob, no use of right/wrong labels in the score (accuracy is the verdict only), no 1-bit or 16-bit state, no dropped tokens; no sharing of memory between texts now; token position inside the KV is a later stage.
FACTS
1. Right answers %, 400 texts a cell (items the original solves). X | PM-KVQ on a fixed 8-bit state | GGA+PW fixed split. Cap = share of the memory with nothing lowered. 4K: .50 64|28|1, .60 75|51|47, .70 73|72|49, .80 76|73|71. 8K: .50 58|35|0, .60 67|63|37, .70 67|64|38, .80 68|67|60. 16K: .50 66|53|0, .60 69|65|37, .70 70|64|42, .80 67|64|64. Best mixed rival (PM-KVQ on a GGA+PW state of mean 5 bit): 8K .50 44, .60 62; 4K .60 75.
2. WHERE THE MISSES ARE, X at 8K (maths 182 | puzzles 218), right / not ended / ended wrong: .50: 40/57/3 | 74/25/1; .60: 40/57/3 | 89/11/1; .80: 44/53/3 | 88/11/1. At .50 every unended text stopped because memory was full; at .60 and above none did. The original at full precision also leaves 55 % of 160 maths texts unended at 16K. So for one text, better choice of what to lower can win at most about 10 points at .50 and about nothing at .60 and above.
3. The ONLY intervention that moved the total far ("XW"): 162 state heads with slow decay (half life >= 32 tokens), which X would end at 2 bit anyway, are put at 2 bit from the first new token. 8K .50: maths 91/2/7 (median length 11,288 > 4,212 tokens), puzzles 70/9/21 (9,100 > 6,242); total 79.5 against 58.2. 8K .60: maths 90, puzzles 72 against 89. 16K .50: maths 88 against 42, puzzles 68 against 90. By token 5,120, with KV identical, 31 % of XW texts were right and closed against 2 % of X. Lost puzzles: mostly wrong grids or a missing comma in the final JSON.
4. Prices tried in place of X's, equal bytes, KL(uncut || cut) summed over whole given texts, 40 unseen texts: prices fitted to 4,318 paired KL replays predict random plans well (log error .25 to .28 against .63 to .71 for X's) yet the plans they CHOOSE are 18 % worse at 6 MB freed, 5 % better at 8 MB, 16 % better at the .50 end state: not kept (selection falls on units priced too low). Pricing by tokens LEFT (state error builds up over about 1,000 tokens at a speed set by the width, KV's does not) changes 10 to 30 % of the steps and by its own forecast gains 0 to 1.7 %. KV makes 71 to 95 % of the forecast damage of X's queue: its bytes grow, so it ends at 2 bit whatever the state does.
5. State codec: rounded again at every token, scales refitted to the stored state. In a few layer-0 heads stored noise raises the scale (3 to 3.5 x at 4 bit, 1.1 x at 2 bit) and 4 bit ends worse than 2 bit; with the unrounded state's scale 92 % of that error is gone: published scale feedback (2610.15139). X never puts those heads below 6 bit.
6. Lower KL need not raise accuracy: folding 8 writes at once halved KL and gave -1.7 points [-4.1, .6].
7. Published, not ours: PM-KVQ (lower KV when memory is full), GGA+PW and STEPQuant 2609.38169 (gradient / lifetime price of state heads, offline), 2611.38968 (joint budget, one width a memory, static), LoopKV 2611.04137 (KL replays), stronger forgetting shortens thinking (2611.40077), quantised states lengthen reasoning (2611.12127), PACE (block writes).
QUESTIONS, at most 700 words, plain, numbered:
1. Is it right that choosing WHAT to lower for one text has little left to win (facts 2, 4)? If you disagree, name the measurement that shows room.
2. What is the root problem that is specific to state + KV under one growing budget and that no published method handles? Use facts 2 and 3: a state cut changes how many tokens the text needs, and tokens are the memory. Say what in the state's error makes texts shorter and puzzles wrong, and what evidence (tokens, logits, which reads) would confirm or refute it.
3. ONE method that follows: what it observes, the exact formula it decides by (label-free), what it does differently from X and from XW, why it is no hand rule and not just 'forget more'. How does it keep the puzzles?
4. The cheapest decisive test (at most 3 GPU-hours; replays of 40 texts or 400 free continuations each cost about 1 to 2), its kill number, and your numeric forecast for 8K .50 and .60, maths and puzzles apart.
5. If you believe no contribution can be reached in this setting (one text, bits only), say so and name the smallest change of the setting that opens one, with the reason.


# ROUND 1 ANSWER OF codex
1. **Yes, for a fixed continuation.** X already buys nearly all the available length at .60. At .50 there is some room, but even much better prediction of damage on random plans fails under selection. I would stop improving the queue price. The remaining opportunity is that two plans ending at the same widths can produce radically different demands for memory along the way.

2. **The queue treats future memory demand as independent of its own decisions.** Cutting a state head saves its bytes once, but changing the continuation saves or costs KV bytes at every subsequent token. A state cut can therefore prevent future KV cuts, including cuts much more damaging than itself. None of the listed methods prices this effect.

   My hypothesis is that repeated rounding selectively destroys small updates to persistent associations. A large old entry survives while successive corrections smaller than half a quantisation interval disappear. In maths this may suppress the retrieval of competing earlier solution paths that trigger reconsideration. In puzzles it may suppress corrections to individual assignments while preserving the broad solution pattern. Both produce earlier commitment. The comma errors suggest a second possibility, general disruption of precise next-token prediction.

   Replay identical prefixes. For each affected head measure the signed read error \(q_t^\top(S_t^W-S_t^X)\), separating writes lost to rounding from errors already present before each write by propagating their contributions through the recurrence. Patch these reads back individually. Test whether restoration raises the log odds of reopening a previous calculation versus proceeding to the answer, and restores probability to the previously established grid entries and delimiters. Compare against equally large read errors in fast heads. If restoration changes neither preference, or the effect comes mainly from the initial conversion, reject my mechanism.

3. **Price the continuation induced by a cut.** Start with two available schedules, X and the early cut of XW. Learn when to exercise the early cut from existing paired generations, without correctness labels.

   For schedule \(a\), let \(T_a\) be natural completion time and \(H_a\) the earlier of the token limit and memory exhaustion. Define \(C_a=1[T_a\le H_a]\). Let \(D\) indicate different final answer strings after whitespace normalisation when both close. Choose W when

   \[
   E[C_W-C_X-C_WC_XD\mid z,B]>0.
   \]

   Fit the conditional mean directly by ridge regression with cross-validated regularisation. \(B\) is the byte budget. \(z\) contains prompt length, per-head read perturbations from a shadow early conversion on the prompt suffix, and the resulting next-token logit differences. No task identity. Cross-fit by problem across all budgets.

   This values one additional completion at one unit and charges one potentially lost existing answer at one unit. It is an optimistic estimate of the value of new completions and pessimistic about changed answers. Neither coefficient needs tuning. The distinction from XW is that shortening an already finishable text earns nothing. Puzzle preservation depends on predicting disagreement before committing to the cut. That is the central empirical risk.

4. **First test the decision itself.** Reuse paired X/XW traces, extracting prompt features in a short replay. Score held-out decisions by selecting the corresponding stored continuation. This needs no fresh generation, provided paired traces and prompt states or reproducible prompts remain available. Compare with a prompt-length-only predictor and the best constant schedule. Use correctness only after freezing decisions.

   Kill if at 8K .50 it fails to beat XW by **3 total points** or loses more than **3 puzzle points** against X at either budget. Forecast, maths/puzzles respectively, **86/73 at .50, 85/87 at .60**. The .50 forecast is only 79% overall, **below my kill threshold**. I would expect the first version to fail there. The decisive question is whether read features predict *within-task* gains beyond simply separating maths from puzzles.

5. I would run this test before changing the setting. If it fails, the smallest extension is to permit a short reversible state trial before committing the bytes, charging its temporary storage to the same budget. That exposes actual changes in continuation behaviour which prompt reads may not predict.

# ROUND 1 ANSWER OF gemini
1. Yes, for fixed-trajectory fidelity (minimizing KL on a given text) with reactive lowering, little room remains. At 8K .60 and .80, zero texts hit the memory wall, yet X already gets 88–89% on puzzles and 40–44% on maths (matching full precision's ~45% completion rate, with only 1–3% ended wrong). At .50, maths is unchanged (40/57/3); only puzzles lose 15 points to memory exhaustion (~8–10 points total ceiling). Fact 4 confirms why: KV causes 71–95% of damage and hits 2-bit regardless of state order, while tighter KL proxies suffer selection bias and lower KL does not raise accuracy (Fact 6). Meaningful room exists only in changing generation length T, not fixed-text KL.

2. The root problem specific to state + KV under one growing budget B = M_S(b_S) + T * m_KV(b_KV) is closed-loop length elasticity: lowering a state head frees O(1) state bytes directly, but alters T and therefore changes the O(T) KV footprint. Published methods treat T as fixed.

In GatedDeltaNet, re-rounding S_t every token injects cumulative quantization noise into slow-decay heads (g_t near 1), collapsing their effective SNR over O(1/(1-g)) steps. In maths, this washes out low-amplitude hesitation and backtracking signals carried across long reasoning loops, raising closure-token (</think>/EOS) relative logits and breaking rumination (median 11,288 to 4,212 tokens). In puzzles, the same SNR collapse corrupts discrete long-range bindings (grid cells) and open syntax state (JSON commas) while still allowing confident closure (ended wrong: 1% to 21%).

Confirming or refuting evidence:
- Tokens: lower rate of backtracking phrases ("Wait", "recheck") and loop n-grams in maths before token 5,120; long write-to-read token distance for corrupted grid cells and missing commas in puzzles.
- Logits: higher closure margin (z_close - max_{w!=close} z_w) at maths step boundaries; top-1 flips among valid grid symbols or punctuation (',' vs ']') at low entropy in puzzles.
- Reads: relative read error ||q_t'(S_t^{2b} - S_t^{8b})||_2 / ||q_t' S_t^{8b}||_2 on the 162 slow heads peaking specifically at maths backtracking tokens and puzzle grid/JSON tokens.

3. Elasticity- and Sensitivity-Aware Joint Queue (ESQ).

Observes: Offline (from X's existing 2,048-token closed-loop replays, label-free): fixed-text damage D(u) and length elasticity gamma(u) = E[-Delta T / Delta b_u]. Online (every W=256 tokens): KV bytes/token m_KV(t), remaining budget B_rem(t), smoothed closure probability lambda_t = p_bar_t(close) giving projected remaining length T_hat(t) = min(1/lambda_t, T_max - t), block-read repetition rho_t = max_{b'<b} cos(r_bar_b, r_bar_{b'}), output entropy H_t, and live read perturbation eps_t(h) = ||q_{t,h}'(Q_b(S_{t,h}) - S_{t,h})||_2 / (||q_{t,h}' S_{t,h}||_2 + eta).

Exact formula: Let live sensitivity s_tilde_t(h) = [eps_t(h) / (H_t + delta)] normalized by its replay mean (s_tilde_t = 1 for KV). Lower unit u when its effective damage per total freed byte falls below the live shadow price mu_t (marginal KL/byte of the KV drop required whenever m_KV(t) * T_hat(t) > B_rem(t)):
  D(u) * s_tilde_t(u) / [Delta B_static(u) + m_KV(t) * gamma(u) * rho_t * T_hat(t)] < mu_t.

Difference from X and XW: Unlike X, ESQ prices O(T) KV savings via gamma(u) and acts proactively before hitting the memory wall. Unlike XW, it never slams slow heads at token 0; it acts only when stalling (rho_t * T_hat high) and protects heads with high s_tilde_t. It uses no hand rules or added forgetting knob—only existing bit-widths driven by budget economics. Puzzles are preserved because low-entropy grid/JSON tokens have high s_tilde_t(h) and lower rho_t, shielding slow heads during exact tracking and formatting.

4. Cheapest decisive test (~2.5–3 GPU-hours):
- Diagnostic (1 GPU-h): on 40 unseen texts (20 maths, 20 puzzles), measure replay gamma(h) and online (s_tilde_t, rho_t, T_hat); check that s_tilde_t on puzzle grid/JSON tokens is >= 1.5x higher than on maths rumination tokens.
- Free continuations (1.5–2 GPU-h): run ESQ on the 400 texts at 8K .50 (plus a 100-text check at 8K .60).

Kill number: Kill ESQ if 8K .50 gets maths < 75% OR puzzles < 82% (failing to protect puzzles while capturing most of XW's maths gain).

Forecast:
- 8K .50: maths 78–84%, puzzles 81–85% (total ~80–84% vs X 58.2%, XW 79.5%).
- 8K .60: maths 76–82%, puzzles 85–88% (total ~81–85% vs X 67%, XW 80%).

5. If the diagnostic shows live s_tilde_t(h) and rho_t cannot separate maths rumination from puzzle tracking, then bits-only monotonic lowering on one text has no clean contribution—any maths gain reduces to an unprincipled forgetting trade-off (2611.40077). The smallest setting change that opens one is reversible per-phase state precision (restoring state heads to 8-bit for new writes once structured output begins, at O(1) byte cost) or token-position KV allocation coupled with state, which directly attacks the 71–95% KV damage wall without relying on accidental shortening.


# ROUND 1 ANSWER OF opus
1. **No.** Fact 2's ceiling only holds if a cut leaves the text's length unchanged, and fact 3 shows that it doesn't. Moving a single choice (162 slow-decay heads to 2 bit early) raised maths at 8K .50 from 40 to 91 and at .60 from 40 to 90. The maths misses are mostly texts that never end, and at .60 none of those was stopped by memory. They ran out of tokens. So the room is about 50 maths points at every cap, not 10. The fact 4 prices fail for the same reason: they measure KL on a fixed, given text, so they cannot see that a cut changes how many tokens the text will need. The measurement that shows the room is the curve of "closed by token t" for each plan, at the same prefixes (31 % against 2 % at token 5,120 with identical KV). One worry: XW maths at 16K (88) beats the original, which leaves 55 % of maths texts unended. Part of the gain is the model thinking too long, not memory.

2. **Root problem.** A state cut has two effects that X folds into one number. One is damage to the content of tokens. The other is a change in how likely the text is to close at each token. Under one growing budget the second effect costs bytes, because every extra token adds KV. X's price is the squared effect on log-probabilities of a fixed 2,048-token replay. It has no sign, and it cannot see the end-of-thinking token as a decision.
   - **Hypothesis.** Coarse slow-decay heads, rounded again at every token, blur the long-range record of "already checked this". The model then re-verifies less, its chance of closing rises, and the text gets shorter.
   - **Why puzzles break.** The same heads carry exact structure (grid cells, separators). Blurring them produces wrong grids and missing commas, which is the puzzle failure.
   - **Confirm.** At matched prefixes, XW should raise p(`</think>`) and lower p("wait"/"alternatively"). The q'S reads of the slow heads should differ most at positions that re-check earlier steps. The extra puzzle error should sit on tokens copied in the answer, not spread evenly.
   - **Refute.** The hypothesis fails if the length change appears with no change in the end-token logits, or if the puzzle error is not concentrated in copied tokens.

3. **Method: price each cut by whether the text survives the budget.**
   - **Observes:** the remaining bytes B; the bytes each new token costs at current widths, r, so T_left = B/r; and the model's own end hazard h_t = p(`</think>` | prefix).
   - **For each unit u**, from the same replay gradients X already uses:
     - D_u = squared first-order damage on non-end tokens (X's term, restricted).
     - E_u = the signed first-order change in the summed end-token log-hazard H = Σ_{t≤T_left} h_t.
   - **Objective:** log-likelihood of the content plus log P(close by T_left), with log P ≈ log(1 − e^{−H}).
   - **Decision:** lower the u with the smallest (D_u − w·E_u) / bytes_u, where w = ∂ log P/∂H = e^{−H}/(1 − e^{−H}).
   - **Why it is not a hand rule or a forgetting knob:** w is not tuned. It comes from the survival bound and the budget, and it uses no labels.
     - When memory is loose, H is large, w goes to 0, and the method reduces to X. That keeps the puzzles at .60 and above.
     - When a text is heading past T_left, w is large and cuts that bring closure forward are preferred. This happens per text and over time, not as XW's fixed list of 162 heads.
     - E_u is signed, so a cut that delays closure is penalised. A KV cut can also win on this term.
     - Puzzles mostly close within budget, so w stays small for them and D_u still protects the heads that carry structure.
   - Fixing the layer-0 scale (fact 5) is published and goes underneath this; it is not ours.

4. **Test (about 3 GPU-hours).**
   - **Step 1 (about 1.2 GPU-h):** on 40 maths and 40 puzzle prefixes at token 2K, check whether each head's E_u predicts the measured change in closure within 3K tokens under single-head cuts. **Kill** if the Spearman correlation is below 0.3.
   - **Step 2 (about 1.8 GPU-h):** 400 free continuations at 8K .50. **Kill** if the total is at or below XW's 79.5, or if puzzles fall below 74 (X).
   - **Forecast:**

     | 8K cap | Maths | Puzzles | Total |
     |---|---|---|---|
     | .50 | 85 | 78 | about 81 |
     | .60 | 88 | 86 | about 87 (XW 80, X 67) |

5. **Can there be a contribution here?** A contribution exists, but only if it is framed as the coupling between length and budget. XW also helps at .60, where memory never binds, so part of the effect is generic. Quantised slow heads curb overthinking, close to 2611.40077 and against 2611.12127. Our own part is the end-hazard term priced by T_left. If step 1 fails, the smallest change that opens a contribution is to allow raising widths back up (bits only, no new knob). Then a cut used to bring closure forward can be undone for the answer phase, so maths keeps its gain and puzzles get their copy precision back.


# ROUND 1 ANSWER OF fable
**1. Is there little left to win from choosing what to lower?**
Yes, at fixed text length. Fact 2 caps the gain at about 10 points at .50 and about nothing above, and fact 4 shows better prices do not select better plans. But the ceiling assumes a cut leaves the length unchanged, and fact 3 breaks that: median maths length falls from 11,288 to 4,212. The room is in a quantity X cannot see: each unit's signed effect on the closing token's log-probability (end of thinking, final answer). X squares its effects, so direction is lost, and its 2,048-token replays never score "the text closes before the end".

**2. Root problem**
Tokens are memory, so a state cut that shifts the closing probability changes the future byte demand; KV cuts do not. Published methods price damage per byte at a fixed length.

My hypothesis for the mechanism:
- **Mid widths (6 to 3 bit):** slow heads accumulate rounding noise as a random walk over the half-life (fact 5's scale feedback is the extreme case). This diffuse read noise flattens the closing-token margin, so the text runs on, uses more KV, forces more cuts, and adds more noise. X walks every slow head through this regime.
- **2 bit:** the dead zone zeroes small entries at every token. The error becomes a deterministic shrink that erases old, weak writes and keeps the dominant ones. Reads of stale intermediate work vanish and the closing logit rises.
- **Puzzles:** grid cells and JSON structure are old, small writes, so the same shrink removes them (wrong grids, missing comma).

Evidence that would confirm it, under teacher forcing on uncut texts:
- The signed change in log p(close) for the 162 heads is positive at 2 bit and zero or negative at 4 and 3 bit, building over about 1,000 tokens. It is about zero for KV cuts and for 162 random heads.
- Splitting q'S by age of write shows 2 bit removing the old-write share.
- At wrong grid tokens, the margin loss traces to those old-write reads.

It is refuted if the signed shift is zero under teacher forcing (shortening would then be free-run chaos), or if the shift is monotone in width (then it is plain forgetting, already published).

**3. Method: closing-aware pricing**
- **Observes online:** the running mean closing hazard h̄ (the model's own probability of the closing token) and the horizon H, the tokens left before the end. H is the smaller of the length cap and the memory-death point forecast from bytes per token.
- **Measures offline:** s_u(w), the signed mean shift of log-hazard for unit u at width w, from the same replays that give D_u.
- **Decides by:** G_u = log(1 − exp(−h̄·e^{s_u}·H)) − log(1 − exp(−h̄·H)), the gain in log-probability that the text closes in time.
  - Queue price is (D_u − G_u)/bytes_u, with D converted to KL nats so both are in one currency.
  - Any unit with G_u > D_u is lowered at once, even with memory free.
  - Units with s_u < 0 (the noisy mid widths) are charged extra, so slow heads skip 4 and 3 bit.
- **Versus X:** X omits the G term and cuts only when memory is full.
- **Versus XW:** XW is a fixed list applied to every text. Here the set, timing and width follow from h̄·H per text.
- **Why it is no hand rule or forgetting knob:** G is a log-probability of the model's own later token, with no threshold and no decay parameter.
- **Puzzles:** when h̄·H is large the text will close anyway, so G ≈ 0 and the method reduces to X (89 at .60). Only texts forecast not to close pay the damage.

**4. Test (3 GPU-hours)**
- **Step A (about 1 h):** teacher-forced replay of 40 texts, measuring s_u for the 162 heads at 2, 3 and 4 bit, random heads, and KV.
  - Kill if mean s at 2 bit is ≤ +0.1 nat, or no larger than for random heads.
  - Kill if h̄·H at token 2,048 predicts "unended under X" with AUC below .65.
- **Step B (about 2 h):** 400 free continuations at 8K .50.
  - Kill if the total is below 72 (X 58.2, XW 79.5).
  - Kill if puzzles fall below 74 (X's .50 level).

| Forecast | Maths | Puzzles | Total |
|---|---|---|---|
| 8K .50 | 85 | 78 | about 81 |
| 8K .60 | 84 | 87 | about 86 |

**5. Is a contribution reachable?**
Yes, but only through the length coupling. If Step A kills it, bits-only on one text has nothing left. The smallest opening would then be to let the horizon be shared, with memory traded between texts, where the byte value of tokens saved is directly measurable.
