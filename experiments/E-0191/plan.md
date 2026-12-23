# E-0191: why do equal-byte state plans differ? Stop probability (h) or what is written instead (r)?

Question: from an identical prefix, does recurrent-state quantization error change long reasoning by shifting p(</think>) (h) or by changing the other tokens (r), and is the effect signed? Agreed with Codex (process/consults/1223-1105).
Fixed: W4, KV 3 bit, RSR + quad, sampler of the verdict runs. Plans HX1017 (H) and DB7 (D), 7 MB.

## Step 0, done, saved replays (code/pre191.py; 18 Zebra texts, 13 prompts, same tokens for every arm)
Expected closes per 1,000 tokens on identical text: exact 0.095, HX1017 0.172, W5S 0.138, DB7 0.121; HX1017 - exact +0.077 [0.048, 0.108], HX1017 - DB7 +0.051 [0.031, 0.074], DB7 - exact +0.021 [0.001, 0.045]. Mean log-odds of </think> at the 76 decision places: HX1017 +1.1 over its exact row, W5S +0.6, DB7 +0.3. Entropy: DB7 +0.022 over exact, HX1017 +0.000.
So h moves on identical text, and always toward stopping; DB7 also flattens r. Limits: Zebra, long texts written by HX1017 or exact, explains nothing about free running yet.

Prior check k1 (12-23), PARTLY: the identical-prefix effect on p(</think>) is published for bf16 (2612.29580 App. D; length in 2611.12127), so step 0 is not new as a kind of measurement. Its sign is opposite: bf16 lowers p(</think>), our 2-8 bit plans raise it. Weight side: RTAQ (2611.37751) allocates MoE bits by termination, 2610.19934 steers pruned models. Still open: h against r in free generation; sign of the real error; low-bit state. Rival rule for any later width rule: slowest heads protected (2612.29580).

## Step 1: 2 x 2 swap in free generation
200 non-benchmark prompts (E-0190 specs/d*), cap 16,384. Two engine processes (plan H, plan D) run the same rows on the same tokens. Next token: close with probability h of one plan, else a token from the renormalised rest r of the other. h and r come from the sampler's own (warped) distribution, so h_H with r_H is exactly HX1017.
Cells: h_H r_D and h_D r_H (new, two seeds); h_H r_H and h_D r_D exist (E-0190 out/d RSR, DBR). A self-mix check (H with H) on 40 prompts must reproduce the pure arm's law.
Read: not finished by the cap, tokens; h and r of BOTH plans on every path; required keys. Main effect of h: mean over r of (h_H - h_D), of r likewise; prompt bootstrap.
Amended before any output (partner p1, all three points taken):
 Primary endpoint: first </think> by the cap (closed); final completion, tokens and required-key retention beside it. h effect + r effect = gap by construction, so the test is their paired difference (h effect - r effect = HD - DH, prompt bootstrap).
 CI > 0 -> h dominates: signed error on closing odds next. CI < 0 -> r dominates: which errors change reasoning before a stopping chance. CI holds 0 -> both kept, shares with CIs. |interaction| >= half the gap with CI off 0 -> read the conditional contrasts first.
 Fallback: paths where the r donor gave </think> all the mass (flag 2) are counted; bound the primary with opposite assignments, HD_lo - DH_hi and HD_hi - DH_lo, inside the paired bootstrap (p2). h dominates only if the low bound's CI stays > 0, r only if the high bound's CI stays < 0; else both kept / fallback-dependent.
 Uninformative: self-mix differs from pure (CI off 0), or required keys missing up by > 10 points among closed structured rows against the pure arms.
Codex asked for H = 1,024 from checkpoints; off benchmark only 3-4 % close in such a window, so whole runs are used instead.
Forecast: both; h about half, r about half.

Step 1 outcome (12-23 12:16, frozen rule; same-plan control pending): r dominates, h - r = -11.0 [-15.2, -7.0].

## Step 1b: is it the chance to start a re-check? (consult 1223-1220, frozen before output)
r splits into the mass m of a cue set C (Wait, wait, Actually, Alternatively, re, double, reconsider, Hmm; 22 token ids, specs/sets.json) and the conditionals r(.|C), r(.|not C). h always HX1017. New cells on the 200 prompts x 2 seeds: cHD = m from H, conditionals from D; cDH = m from D, conditionals from H; nHD = as cHD for a neutral word set N matched to C in frequency (6.4 vs 6.2 per 1,000), |log p difference| (0.34, 0.34) and entropy (1.53, 1.52). Existing ends: HH (closed 47.2), HD = h_H r_D (36.0), gap 11.2.
Primary, closed by the cap: cue effect = ((cHD - HD) + (HH - cDH)) / 2, prompt bootstrap; neutral effect = nHD - HD.
 CARRIES: cue effect >= half the gap with CI > 0 and cHD - nHD CI > 0 -> cue mass is a cause; it becomes the quantity to tie to state error.
 SYMPTOM: cue frequency moved by at least half of the r_H / r_D difference, and the upper CI of the cue effect < one third of the gap (3.7) -> cue mass is dropped as pricing target (latent decision or diffuse loss).
 Else partial / open, with the interval. Neutral as large as cue -> plain sampling sensitivity. The two halves differing by > half the gap -> depends on the text.
Beside it: first stopping opportunity (first place either plan has h > 0; partner p3: r_H 214/400, r_D 163/400), tokens, realised cue frequency, entropy, fallbacks, required keys. Limit: C was named after a look at log p on these same prompts (not at outcomes per token).
Forecast: cue effect about half the gap, neutral about 0. Cost about 5.4 GPU-h. No launch before the same-plan control of step 1 passes.

## Step 2: which layers' state error moves the cue and closing odds, and is it signed? (forced replay, frozen before output; independent of step 1b)
32 non-benchmark maths prompts, one text each (16 written by r_H, 16 by r_D, thinking >= 4,096 tokens), 4,096 forced tokens. Plans HX1017 and DB7; KV 3 bit in every row. Arms: EX (exact decode state), P, P with layers 11/12/14, 10-17, 0-9, 19/20/22 exact, and EXp / EXm = exact row with the plan's own accumulated error added ONCE at token 2,048 with sign + / -.
Read per token (code/brt191.py): raw log-odds of the cue set C, neutral set N, </think>; filtered masses; entropy; top 20.
(a) shift: mean over tokens where C has log p > log 0.01 in EX of logit C (P - EX), per plan; D - H = the plan gap on identical text, prompt bootstrap. Same for N (control) and </think>.
(b) place: share of DB7's cue shift removed when a block is made exact. PLACE = removes >= half with CI > 0 and more than the 19/20/22 control (CI > 0). Else distributed.
(c) sign: over the 512 tokens after the injection, odd = (EXp - EXm) / 2, even = (EXp + EXm) / 2 - EX of the same logits. |odd| > |even| with odd CI off 0 -> a signed push that a width cost must carry; even larger -> loss of information, sign useless.
Limits: long texts only (selected on >= 4,096 tokens); injection carries state error only, one time point; layers made exact change later layers' inputs.
Forecast: DB7 raises the cue odds by about 0.1-0.2 over exact, HX1017 near 0; layers 10-17 carry most; odd part near 0, even part positive (loss of information).
Cost about 1 GPU-h. Budget raised to 20 (10.6 used or reserved).

## Step 2b: stored error, error that keeps arriving, or damaged history? (partner p4; frozen before its output; p4 had read one step 2 shard: P +0.297, +e -0.009, -e +0.007 on the cue odds for DB7)
So the sign test of 2(c) may be read only where +e reproduces P's shift; otherwise it says nothing about sign, only that the one-time stored error does not produce the shift.
2 x 2 at token 2,048, all arms holding the plan's accumulated state: history (KV cache and conv inputs) exact or the plan's x later writes exact or quantised: EXp, EXq, Ps, P, against EX. 32 texts, both plans.
Read cue, neutral and closing log-odds shift from EX in 0-512, 512-1,024, 1,024-2,048 tokens after the switch. later-write effect = ((EXq - EXp) + (P - Ps)) / 2; history effect = ((Ps - EXp) + (P - EXq)) / 2; stored = EXp - EX. Primary: DB7, cue, 1,024-2,048. The largest with CI > 0 and >= half of P - EX is the driver; none -> shared.
Forecast: later writes.
Cue branch fallback (p4): report the mass moved outside the recipient's support before the first opportunity; if > 20 % of the moved mass and the cue swap wins, a shared-support swap comes before any claim on cue odds.

## Step 2c: held-out plans (frozen before output)
The cue account must order plans it was not built on. Known off-benchmark unfinished rates: HX1017 53.0, HG7 55.2, exact 56.0, DB7 67.5, W5E 68.8, W5S 69.2. Measure the cue shift from exact of HG7, W5S, W5E on the same 32 texts (EX and P rows).
Forecast: HG7 cue shift below DB7's by >= 0.24 (half the D - H distance), CI off 0; W5S and W5E at least +0.10 and above HG7 with CI off 0.
Both hold -> the cue shift orders all 5 plans. W5S or W5E near or below 0 -> the cue account does not cover them (another route to unfinished runs). HG7 near DB7 -> same.
Beside it: closing odds, neutral, KL.

## Step 3: text or reader? (ideas i1, design author; frozen before output)
Free texts of five plans (80 maths prompts each, seed 0, full length) are read by the EXACT state; each plan's own reading of its text is already saved. Quantity: expected closes per 1,000 thinking tokens = mean raw p(</think>), all tokens pooled, prompt bootstrap of the log ratio.
TEXT DRIFT if the exact reader's rate on W5S text is below that on HX1017 text (CI of the log ratio off 0), same for DB7: the plans write texts that even an exact model would not close; every cost read on somebody else's text is blind to it.
READING if the exact reader does not separate them and the plan's own reading does. Neither -> closing readiness is not the quantity.
Known by construction: a text that closed has a high rate at its end, so rates are also reported without the last 32 tokens and in windows 0-2,048, 2,048-8,192, 8,192+. The primary excludes the last 32 tokens.
Forecast: text drift for both; ratio about 0.6.

## Step 4: is the renewed error a signed GAIN on the memory? (ideas i1, outside + decision authors; mine: a signed mean effect)
At sampled writes, error of one write e = stored(after) - exact update of the stored state (twin row, same inputs). Per layer and head: gamma = <e, U> / <U, U> (U = exact update), share of |e|^2 explained by gamma U, by the time-mean of e, and the rest. Plans HX1017, HG7, DB7, W5S, W5E.
Then inject into the exact row at every write only gamma_h U, or only the mean, and read the cue and closing shifts. GAIN holds if gamma-only gives >= half of DB7's +0.22 and of HX1017's -0.19. Else the uncorrelated rest.

## Then
A width rule only if the mediator is known, benchmark-free, and it predicts held-out joint interventions in sign and rough size. Budget 12 GPU-h.

Amended 12-23 before any step 3 / step 4 output (partner p5, all three points taken):
 Step 3: the per-token recorder was bypassed (rows without RSR), so both readers use the ordinary record st[.][1] = raw log p(</think>); endpoint and rule unchanged. The 12 exact texts must agree between their own record and the exact reader (check).
 Step 4a: r21-r25 cancelled. The reference is now LOCAL: in every layer the twin reads the deployed row's own q, k, v, decay and gate, so e holds this layer's write error only. The first layer must be identical to the old recorder.
 Step 4a also splits e = gamma U + beta O_perp + mean + rest, with O_perp = the part of (O - U) orthogonal to U (resistance to updating). beta and gamma are estimated on half of the texts and their explained share is scored on the other half. A component with share < 1 % on held-out texts in every layer and |coefficient| not reproducible in sign is dropped.
 Step 4b injects gamma U, beta O_perp and the mean separately; "uncorrelated rest" may be concluded only if all three fail.

## Step 4c: is the plan's push = systematic part + a common random part? (frozen 12-23 before output; suggested by step 4b, so post hoc until this passes)
Step 4b, P minus A (all systematic parts): cue +0.32 (DB7) and +0.34 (HX1017), closing -0.74 and -0.71: the same leftover in both plans. HYPOTHESIS: the uncorrelated 98 % of the write error pushes every plan the same way (more re-check cues, less closing) and the systematic 2 % pushes back, twice as strongly in HX1017.
(a) Direct: exact rows that receive F = the whole write error of the plan row, R = that error minus its systematic part, X = the rest taken from ANOTHER text's plan row (scaled to the head's size). Same 16 texts, 4,096 tokens.
 Control: F must reproduce P (cue difference CI holds 0 or < 1/4 of |P - A|); else nothing below is read.
 HOLDS if R's cue shift > 0 and closing shift < 0 with CI off 0 in both plans, and R(DB7) - R(HX1017) smaller than half of P(DB7) - P(HX1017) in both quantities. Else the additive picture is dropped.
 X near R (within half) -> generic noise, not tied to the content; X absent or opposite -> content-tied.
 Forecast: R cue +0.33, closing -0.7 in both; X same sign, larger.
(b) Held-out plans W5S and HG7 (arms of step 4b; P known: cue 0.00 and -0.15, closing W5S +0.42): forecast for A = P minus the common leftover: W5S cue -0.33, closing +1.1; HG7 cue -0.48. PASSES if P - A of the cue is within 0.17-0.50 and of closing within -1.1 to -0.35 in both.
Head 22.16 of HG7 (runaway) has its coefficients set to 0.
Limit: forced text, maths; says what tilts the next token, not yet finishing.
 Amended before output: (a) runs the first 2,048 tokens (1.2 steps/s with the per-step reference); P and A are cut to the same tokens for the comparison.

## Step 5: does the GAIN decide who finishes, in free generation? (partner p6; frozen 12-23 before output)
Why: the plan gap in the cue odds, DB7 - HX1017 +0.47, equals the gap of gain-only +0.47 (raw); plan minus gain-only is +0.245 (DB7), +0.245 (HX1017), +0.235 (HG7), +0.123 (W5S). So gain fails as the cause of each plan's absolute push but fits the DIFFERENCE between plans. Post hoc; forced text; every filtered closing probability there is 0.
200 non-benchmark prompts x 2 seeds, cap 16,384, KV 3 bit. Arms: GH / GD = exact state x (1 + gamma_h) of HX1017 / DB7 at every write; HT / DT = deployed HX1017 / DB7 + RSR with its own gain taken out of the column scales (no bytes). References on the same prompts and seeds: EE (exact), RSR (HX1017), DBR (DB7); known closed: HX 47.2, DB7 33.8 %.
Primary, closed by the cap (prompt bootstrap): add = GH - GD; trim = (RSR - DBR) - (HT - DT), the part of the plan gap that goes away.
 GAIN CARRIES THE GAP: add > 0 with CI off 0 AND trim >= half of the gap (13.4) with CI off 0.
 One of the two -> partial, with both numbers. Neither -> gain changes re-check odds, not finishing; dropped as a mediator.
Beside: required keys, tokens, cue frequency, closed and graded right where a key exists. GH much below EE -> gain is itself damage.
Before the full runs: one write's gamma after the trim must fall to < 1/3 of its size (check).
Forecast: add +8, trim 6 (half). If HT finishes less than HX1017, the incumbent's advantage is a bias and not better memory.

## Step 6: do unfinished runs come from a trap in the plan's own state? (review 1223-1545 D1; frozen 12-23 before output)
The plan's own free text (80 maths texts of step 3, full length) read by its own deployed state and by the exact state; every 256 tokens per head |S_P|^2, |S_EX|^2, their inner product, and the same for the rounded matrix. Plans W5S (primary), HX1017, DB7; HG7 for its known runaway head.
 TRAP: some head has |S_P|^2 / |S_EX|^2 > 30 at some time in >= half of the unfinished texts and in < 10 % of the finished ones (finished texts are compared over the same token range), before the exact reader's closing probability falls. Else no trap.
 Beside it (no verdict): match = cosine of S_P and S_EX per head and time; does it fall further in unfinished than in finished texts at equal time, and which layers separate W5S from HX1017.
 Forecast: no trap in W5S, HX1017, DB7 (the two known runaways are one 3-bit head of HG7).
Step 5 also gets GW (gain of W5S into the exact state, 200 prompts x 2 seeds): W5S shrinks least in layers 10-14, so if gain decides finishing GW must close about as rarely as W5S itself (30.8 %); if GW closes like exact or HX1017, gain does not explain W5S.
 Step 6 amended before reading (partner p7): the verdict uses the equal-duration share of unfinished texts, and a trap counts only if its first crossing comes before the exact reader's closing probability falls.

## Step 7: does the one-write shrink predict how long old content lives? (partner p7; frozen 12-23 before output)
norm^2 ratio = 1 + 2g + eps is an identity, so g ~ -eps/2 only restates that the codec keeps the norm. A lifetime follows only if errors of successive writes do not restore or further erase the old content.
Per head, S_P = c_old F + c_new W at lags 1..256 after a reset, F = the state at the reset carried exactly by the plan's own key / gate updates, W = what was written after it. 16 texts not used for the gains, 3 resets, plans HX1017, DB7, W5S.
Prediction made from other texts (matrix gain g_h, gm_*): c_old(lag) = (1 + g_h)^(lag - 8) for lag > 8 (the queue is not rounded).
 HOLDS per plan: over heads where F keeps > 1 % of the reset energy, at lags 16-128, slope of measured on predicted log c_old in 0.7-1.3 and correlation >= 0.8. Slope < 0.7 -> errors restore; > 1.3 -> forgets faster. Not holding -> no width cost from g.
 Beside: how much of the old content each head keeps by itself (|F|^2 / |S0|^2), so loss that matters = heads that would have kept it.
 Forecast: slope 0.9-1.0, correlation 0.95.
 Amended before output: at the reset the state already holds matrix + queue, so the start of the shrink lies between lag 0 and 8. The rule is therefore read on increments: log c_old(l2) - log c_old(l1) against (l2 - l1) log(1 + g_h) for 16->32, 32->64, 64->128, pooled over heads.

## Step 5b: does the gain predict finishing for plans it was not looked at on? (frozen 12-23 17:55, before output)
Seen: deployed minus gain-only, closed: HX1017 47.2 - 53.5 = -6.3, DB7 33.8 - 40.8 = -7.0, W5S 30.8 - 39.0 = -8.2 (one seed): a constant of about -7. Forecast for the gain-only arms of the two plans left: HG7 (deployed 45.8) 52.8; W5E (deployed 31.2) 38.2.
PASSES if each arm lands within 5 points of its forecast and GG - GE > 0 with CI off 0. 200 prompts x 2 seeds each. HG7's runaway head 22.16 has gain 0.

## Step 8: which heads' forgetting helps and which hurts? (consult 1223-1800; frozen 12-23 18:15 before output)
Gain-only, exact state, base = HX1017's gains (GH). Two switches: HELP block (layers 7-10, 15, 16, where HX1017 forgets 2-7 x more than W5S) set to W5S's gains = Hw; HARM block (layers 4-6, 11-14, where DB7 forgets more than HX1017) set to DB7's gains = Hd; both = Hb. Same 200 prompts x 2 seeds; anchors GH, GW, GD, EE.
 HELP LOCATED: GH - Hw > 0 with CI off 0 and >= half of GH - GW. HARM LOCATED: GH - Hd > 0 with CI off 0 and >= half of GH - GD. Interaction Hb - Hw - Hd + GH reported. One located -> carry that one only. None, with CIs excluding half -> localisation dropped, random-subset design next. CI holding both 0 and half -> add prompts.
 Forecast: both located, about -10 each; interaction about +5 (floor).
Correctness (all arms, 160 maths prompts, answers now matched from the source data set): correct AND finished by the cap; and wrong among finished. OBJECTION TEST 'gives up early': if GH - GD in correct-finished is < half of the finished gap, or GH's wrong share among finished is higher with CI off 0, finishing is not the target.

## Step 9: is the shrink of a write forgetting, or the replacement of earlier noise? (frozen 12-23 17:10 clock, before output)
Step 7 failed: old content is kept at ~1.0 in heads above 2 bits although each write shrinks them, and levels off near 0.25 in 2-bit heads. Hypothesis N: the matrix a write re-encodes is om = c X_M + n (X_M = exact content older than the queue, from a row exact since the start on the same layer inputs; n = noise of earlier writes, orthogonal to X_M). If a write REPLACES n by fresh noise n', e = n' - n, then <e, om> = -|n|^2 and |e|^2 = 2 |n|^2, so g = -eps / 2 with NO content lost. This gives the same identity as forgetting, so step 4 / 7 numbers could not tell them apart.
Per head, 16 texts of step 7 x 2,048 tokens, every 16th write, plans HX1017, DB7: content loss rate r = <e, X_M> / <om, X_M>; noise share = <e, n> / <e, om>.
- N HOLDS for a class if median noise share >= 0.8 and |r| <= 0.2 |g|. FORGETTING HOLDS if median noise share <= 0.2. Between: both, with the measured shares.
- Forecast: heads with shrink 0.3-3 %: N holds. 2-bit heads: between, r about -2 % (step 7: log c_old falls 0.34 over lags 16-32), noise share ~0.55.
- Consequence fixed now: step 5 put (1 + gamma)^t on the WHOLE exact state, content included. Where N holds, that is not what the deployed state does; the step 5 effect then is a fact about the intervention, and the claim 'the plans differ through forgetting' stays open for those heads until a gain-only arm with content loss r alone is run.

## Step 10: does a write lose the matrix's NEW content or its old content? (frozen 12-23 17:40 clock, before output)
Same probe, texts and rows as step 9; plus M0 = stored matrix before the write (stored state - its queue) and dm = om - M0 (what the matrix must take in: the write leaving the queue, decay, erase). Per head, least squares e = a M0 + b dm over all samples of 16 texts. a < 0 = old content is lost; b < 0 = the change is lost (b = -1: nothing is taken in). Plans HX1017, DB7, W5S.
- LOST UPDATES HOLDS for a class if median b <= -0.2 with text-bootstrap CI off 0 AND the a part a <M0, om> is <= 20 % of <e, om>. FORGETTING OF OLD HOLDS if the a part is >= 80 %. Between: both, with shares.
- Forecast: heads above 2 bits: lost updates (b about -0.5, a about 0). 2-bit: both, a about -2 %.
- If lost updates holds above 2 bits: published mechanism (2610.15709), no claim of ours; the open point is then only which heads' losses change the plan order.

## Step 10b: replaces step 10 (partner p8; frozen 12-23 17:40 clock, before output)
T = the encoder's target read from the kernel scratch; em = stored matrix after the write - T (matrix error only); eq = the rest of e (queue FP8 rounding). A = a (M0 - b k k'M0) recomputed in torch; D = A - M0 (decay and erase of what is stored), E = T - A (the write leaving the queue). Per head, least squares em = a M0 + b D + c E, sums over 16 texts, every 16th write; HX1017, DB7, W5S. Classes by the matrix shrink <em,T>/<T,T>.
- NEW CONTENT LOST: median c <= -0.2, CI off 0. FAILED DECAY: median b <= -0.2, CI off 0. OLD CONTENT LOST: share a <M0,T> / <em,T> >= 0.8. Each read on its own; shares of <em,T> reported for all three.
- Step 9 redone without the leak: XM = X - (U - T); same rule as step 9.
- QUEUE: share of <e,U> (the gains used in step 5) from eq; above 20 % in a class -> step 5's gain is partly the queue's there.
- Checks: E equals r0 v0 (rank one) within 1e-3 of |T|; em + eq = e.
- Forecast: above 2 bits c about -0.4, b about -0.4, a about 0; 2-bit a about -0.03, c about -0.1. Queue share < 10 %.

## Step 11: does the LINEAR part of a write, in its proper form, give the plan differences, W5E included? (consult 1223-1815; frozen 12-23 18:30 clock, before output)
Exact state kept as matrix + queue; after every token matrix M' = T + a M0 + b D + c E, per head a, b, c of step 10b (16 other texts, mklin.py; clipped to [-0.5, 0.02], [-1, 0.5], [-1, 0.5]; HG7 22.16 = 0). Queue untouched (its FP8 error left out). Checked: unit test against explicit matrix + queue 8e-16; largest net growth of stored content 4e-5 per write. Arms LH, LD, LW, LE, LG = laws of HX1017, DB7, W5S, W5E, HG7; same 200 prompts x 2 seeds; closed by 16,384. Mismatch of a pair = deployed gap - law gap, prompt bootstrap.
- MEDIATOR HOLDS if in all ten pairs |mismatch| <= 5 and the four W5E pairs have CI over 0. (|.| <= 5 is the margin; a CI over 0 alone is not called equal.)
- FORM WAS THE FAULT if LE - LW <= 4 with CI over 0 (gain-only: +8.0), whatever the rest.
- KILLED as the reason for the plan order if LH - LD < 6.75 (half the deployed gap) or LE - LW >= 4 with CI off 0. Then the unsystematic error (87-98 % of the energy) has to carry it: next = its autocorrelation over 16-256 writes, one replay.
- Beside: correct and finished, 160 maths; deployed minus law per plan (should be one constant if noise only adds a common cost).
- Known gap in the law: 2-bit heads stop losing old content near 25 % (step 7); a constant a does not.
- Forecast: LE - LW +1; LH - LD +11; LH - LW +13; holds 60 %.
 Amended 12-23 18:37, before any step 11 output was read (partner p9): if killed, 'the unsystematic error has to carry it' is withdrawn. The one replay then measures both (i) read-direction autocorrelation of the residual over 16-256 writes against a time-shuffled baseline and (ii) its projection on the old content that survives, by age.

## Step 12 (only if step 11's LH - LD passes): speed of the matrix or selective loss? (partner p9; frozen 12-23 18:37, before step 11 output)
Per head s = (b + c) / 2 = common slowing of the matrix update. Arm LS = DB7's law with only s taken from HX1017: b = b_D + s_H - s_D, c = c_D + s_H - s_D, a = a_D. Exact state, same 200 prompts x 2 seeds; correct and finished beside.
- SPEED CARRIES IT: LS - LD >= half of LH - LD with CI off 0. SELECTIVE LOSS (a, or b against c): LS - LD <= a quarter of it and CI over 0. Between: both.
- Forecast: LS - LD about a quarter (I expect a, the loss of old content in 2-bit heads, to carry most).
- Amended 12-23 20:41, before any LS output existed (partner p11): the frozen verdict stays. Beside it score12.py reports WHEN the gap opens (cumulative closures by 512 / 2,048 / 6,144 / 16,384, all / maths / struct). If LS - LD adds mainly closures before 6,144, speed explains the law's early excess, not the deployed late advantage, and is not made the width cost whatever the verdict says.

## Step 13: is the loss of a head specific to the task? (user question, 12-23 18:40; frozen before output)
All 16 texts of step 10b are maths reasoning. Same probe (run191s.sh) on 16 other texts x 2,048 forced tokens, 4 each: structured puzzles (exact-state reasoning), prose (gov_report), code (lcc), meeting talk (qmsum); HX1017 and DB7; classes fixed by the maths texts.
- NOT TASK-SPECIFIC if, for every kind, the class medians of a (2-bit) and b, c (slow) lie within 0.75-1.33 x maths and the head-by-head r with maths is >= 0.9 for b and c. Specific for a kind that breaks either. Small samples: 4 texts per kind; maths split into groups of 4 gives the spread to compare with.
- This is the LOSS only. Whether the same loss harms another task's answers is a separate question (free runs).
- Forecast: 2-bit a the same (+-5 %); slow b, c within 25 %, prose and talk nearer the edge.

## Step 14: WHERE in the text is the chance to finish lost? (consult 1223-1905; frozen 12-23 19:12 clock, before output)
Plan P writes the text until token t, HX1017 (deployed) reads that text from the start and goes on with a fresh seed to 16,384. V_P(t) = % finished; V_P(0) = HX1017 deployed 47.2, V_P(16,384) = P deployed (DB7 33.8, W5S 30.8). The steps of V_P add up to the deployed gap. P = DB7, W5S, and HX1017 itself (sham); t = 512, 2,048, 6,144; the saved 200 prompts x 2 seeds; runs closed before t count as closed without a rerun.
- VALID if the sham stays within 5 points of 47.2 at every t (its expected value is constant). Baseline for every comparison = the mean of 47.2 and the sham at the same t.
- Share lost by t = (baseline - V_P(t)) / deployed gap. EARLY: >= 1/2 by 2,048 with CI off 0. LATE: <= 1/4 by 6,144. Else SPREAD: lost all along.
- EARLY -> fine localisation in the first 2,048 tokens (which sentence). SPREAD -> no decisive moment assumed; events of one kind pooled over the text (re-opened branch, repeated check, re-derived result), not single drops. LATE -> what the state holds at 6,144+ (old results against abandoned branches).
- Check: handover to the same plan with the ORIGINAL seed gives the original text back.
- Forecast: SPREAD, about 1/4 lost by 2,048 and 1/2 by 6,144, both plans.
- Amended 12-23 19:38, before any handover output was read (partner p10): the pooled verdict stays; beside it the same table per task (160 maths, 40 struct prompts; score14t.py), each with its own sham. Reason: 17 of HX1017's 19 extra closures over DB7 at 2,048 are puzzles, 40 of 54 at the end are maths. Maths lost by 2,048 -> look at early reasoning though nobody has closed; tasks with different verdicts -> located separately, no common mechanism assumed; both recovered -> late reasoning. Struct has 40 prompts: its CI is wide, no EARLY / LATE claim unless the CI allows it.

## Step 15: W5S after 6,144: the state it carries, or the writes it goes on making? (consult 1223-2050; frozen 12-23 20:56 clock, before output)
Texts: the 296 maths runs of W5S (200 prompts x 2 seeds) still open at 6,144. Two engine passes read the text to 6,144 with W5S / HX1017 (deployed) and save the stored state (matrix + queue, decoded). Then the text is read with the EXACT state (same KV and conv history in all arms); at 6,144 the saved state is put in, encoded once by the rule that goes on, and the run continues to 16,384. Arms state x rule: WW, HW (H state, W5S goes on), WH (W5S state, HX1017 goes on), HH. Same seed in all four arms of a text. % finished, bootstrap by prompt.
- VALID if WW is within 6 points of 10.1 and HH within 7 of 29.7 (step 14: own KV history, other seeds). If not: history or the one encoding matters; no verdict.
- total = HH - WW; RULE = mean(WH - WW, HH - HW); STATE = mean(HW - WW, HH - WH); interaction = HH - HW - WH + WW.
- LATER WRITES if RULE >= 2/3 of total with CI off 0. CARRIED STATE if STATE >= 2/3 with CI off 0. Else BOTH (interaction named if its CI is off 0).
- LATER WRITES -> which heads' writes, by handing blocks of heads to HX1017 from 6,144 on. A null for the state does not exclude damage that is forgotten quickly. CARRIED STATE -> which content by age (old / superseded against recent).
- Forecast: LATER WRITES, RULE about 80 % (stored error is forgotten in 500-1,000 tokens, step 2b).
Cost: 3 jobs x about 0.9 GPU-h.

## Step 16: until when is W5S's text good to finish from; where does DB7's text lose? (consult 1223-2050; frozen 12-23 20:56 clock, before output)
As step 14: W5S at 10,240 and 13,312, DB7 at 4,096, HX1017 sham at all three. Baseline = mean of 47.2 and the sham.
- W5S TEXT GOES BAD LATE if share lost at 13,312 >= 1/2 with CI off 0. TEXT STAYS GOOD if <= 1/4 at 13,312 (then W5S fails to use a text that could be finished). Else partial. Note: at 13,312 only 3,072 tokens are left, and closures W5S has missed by then count as lost although the text is fine: the share is an upper bound of text damage.
- DB7 at 4,096 only places its loss between 0.29 (2,048) and 0.56 (6,144).
- Forecast: W5S 0.2 at 10,240, 0.5 at 13,312; DB7 0.4.
Cost: about 9 jobs x 0.3 GPU-h.

## Step 17 (only if step 15 is valid and says LATER WRITES or BOTH): which direction of the width exchange helps? (review 1223-2145 D2; frozen 12-23 21:55 clock, before any step 15 output)
HX1017 against W5S: 106 heads get more bits (promotions, mostly layers 1-6), 189 get fewer (demotions, mostly layers 5-16; 119 of them to 2 bit); mkpd.py. From the W5S state at 6,144 on the same 296 texts, seeds and loading as step 15, the run goes on with WP (promotions only) or WD (demotions only); WW and WH of step 15 are the other two corners. Unequal bytes (codes 5.19 / 4.21 MB against 4.75 W5S, 4.66 HX1017): a diagnosis, not a plan to deploy.
Main endpoint: finished AND right (accho rule); beside it finished, wrong finished. full = WH - WW; dem = WD - WW, dem2 = WH - WP; pro = WP - WW, pro2 = WH - WD; interaction = WH - WP - WD + WW.
- TAKING BITS AWAY HELPS if dem > 0 with CI off 0 and dem >= 1/3 of full: a cost must be signed (some heads are better with fewer bits).
- PROTECTION CARRIES IT if pro has CI off 0 and >= 2/3 of full while dem does not pass: price protection only.
- ONLY TOGETHER if neither passes and full has CI off 0.
- Forecast: demotions help (0.6 of full), promotions 0.3 of full.
Cost: 3 jobs x about 0.5 GPU-h.

## Step 18 (frozen 12-23 about 22:31, before any output; an earlier header said 22:45, a guessed time): is the lower chance to leave visible in the next-token law on ONE text, near a close?
Why: finishing differs by exits per statement / per window (exit2.py, haz191.py), at every number of statements (a constant offset of the log-odds, about -1.1 against exact for DB7, W5E, W5S), and every forced replay so far stopped at 4,096 tokens and averaged over ordinary tokens. No word list and no regex here.
Texts: the 98 maths runs of the exact model that closed, forced to </think>. Readers: HX1017, W5S, DB7 deployed (RSR); exact's log-probs are saved. LLR = log p(plan) - log p(exact), summed over the last 64 tokens to and with </think> (64 chosen for noise: KL about 0.03 per token).
Primary per plan P in (W5S, DB7): mean LLR(P) - LLR(HX1017), item bootstrap. Free-run gap per window: -1.43 (W5S), -1.37 (DB7).
 LOCAL: <= -0.7 with CI below 0 -> the plan's state, given the same text, lowers the leaving sequence itself: next = which layers / which of a, b, c carry it on these stretches (cheap forced reads), and the price of a width = this quantity.
 NOT LOCAL: lower CI > -0.7 -> the same text leaves as easily under both: the gap is made by what a plan writes before (route to the leaving point), next = where in W5S's own text the two laws part.
 else UNDECIDED. Control: 64-token windows of the same texts before the last 512 tokens. Also shown: last 1, 4, 16, 128, 256, 512.
Bias: texts are the exact model's, so every plan's own LLR is <= 0 on average; only plan - HX1017 is read. Texts with a close only: an easy subset. Limits: raw law, the sampler filters it.
Forecast (mine): W5S -0.5, DB7 -0.9 (forced replays at 4,096 gave W5S MORE raw closing odds). Cost: 3 x about 0.6 GPU-h.

## Step 17c, free runs (frozen 12-23 22:44, before any free output; review 1223-2145 D1)
Arms, 200 prompts x 2 seeds as E-0190: WX = W5S, HX = HX1017, DX = DB7, each with the write law compensated towards the exact law (cmp191.py; the constants of the best measured pass). Same bytes but 3 constants per head. The CPU replay had a LARGER total state error with it, so error size and law point in opposite directions.
Gate before free: signed sums of a, b, c each cut by >= 60 % on the measured law (heads weighted equally), brake median < 1 %. a may fail it (bound 0.10): then the run is still made for WX and HX if b and c pass, and is read as 'slow update removed', not 'law removed'.
Primary: closed by 16,384 (all 200) and right (160 maths). Deployed: closed W5S 30.8, HX1017 47.2, DB7 33.8, exact 43.8.
 SLOW UPDATE IS THE CAUSE: WX - W5S >= +6.5 closed with CI above 0, and right not lower.
 NOT THE CAUSE: upper CI of WX - W5S < 6.5.
 HX: if HX1017 owes its closing to its own law, HX - HX1017 falls towards exact (-3.4) or below; if HX rises, the law was harmful there too.
 A blow-up (state above 3 x exact, or no finite text) makes the arm void, not a loss.
WX and HX first; DX only if WX is not 'not the cause'.

### Amendments after partner p13 (12-23 22:46, before any output of step 18 or free run of 17c was read)
Step 18: LOCAL needs also: (last 64 minus the text's own mean control window), plan - HX1017, <= -0.7 with CI below 0, on texts that have a control window. If the last-64 contrast passes but this one does not: ORDINARY DEFICIT (no ending-specific price). A NOT LOCAL result covers this one ending, not other ways out. LOCAL is priced only after it predicts free closing from identical prefixes.
Step 17c: decisive for the allocation question = (WX - W5S) - (HX - HX1017), closed and right, item bootstrap. SLOW UPDATE verdicts are renamed 'WRITE LAW' (a, b, c move together): GAP CLOSES if this is >= half of the deployed gap (16.4 closed) with CI above 0; both gain alike = codec improvement only, the allocation question stays; if the gap closes, next arm = the same with ah = 0. A null tests this correction only (its replay error is larger).

### 2026-12-23 22:51 (user): step 17 is withdrawn unrun (an allocation swap; does not name a mechanism). Step 17c: arms WX and HX only.

## Step 19 (frozen 2026-12-23 22:59, before any output; no free run of WX / HX read yet): which part of W5S's write error lowers the leaving on ONE text? Widths fixed.
Step 18: on the exact model's own texts W5S gives the last 64 tokens before </think> -2.59 [-3.19, -1.99] nats against HX1017, beyond its ordinary windows. Same 98 texts, same batch, W5S widths, write law changed: W5S_p2 (all of a, b, c compensated), W5S_oa (only the loss of old content, ah), W5S_ou (only the weak update, bh, ch); HX1017_p2 beside it.
Endpoint: d(arm) = (last 64 - own control windows), arm - HX1017 deployed; recovery = d(arm) - d(W5S), item bootstrap.
 LAW: recovery(p2) >= 1.3 (half) with CI above 0. PART: the same for oa or ou alone (both may pass). NOT THE LAW: upper CI of recovery(p2) < 1.3: then the noise, or the heads' error in another form, carries it.
 Link to free runs: LAW here must go with WX - W5S up in free closing; if one moves and the other does not, the last-64 quantity is not a cause measure.
 Caveat: oa and ou are parts of constants fitted together; their own law was not measured. Forecast: p2 1.5, ou 1.2, oa 0.3.
Cost 4 x 0.25 GPU-h.

## Step 20 (frozen 2026-12-23 23:05, before any output): is the deficit of step 18 a real loss of leaving, or another wording? (Codex, consult 1223-2305)
px3.py (exploratory, no reference token): expected closings on the forced texts, sum of raw p(</think>): W5S / HX1017 0.73 [0.65, 0.83], but W5S / exact 1.71 [1.26, 2.32], and at the true close p = 0.53 W5S, 0.54 exact, 0.65 HX1017. So the symbol itself is NOT lower than in the exact model; the deficit against exact is in the tokens that lead to it, which may be wording.
The same 98 texts forced to 64 tokens before </think>, then free up to 1,024 tokens, 2 seeds, 4 readers: exact, HX1017, W5S, DB7. Endpoint: closed within 1,024 tokens, item bootstrap.
 REAL: W5S - HX1017 <= -10 points, CI below 0, and W5S - exact CI below 0. AGAINST HX ONLY: the first but not the second (then HX1017 is the one that leaves too easily, and W5S's free-run fault is elsewhere). WORDING: lower CI of W5S - HX1017 > -10: the step 18 quantity is not a measure of leaving and is dropped as a price.
Forecast: exact 75, HX 85, W5S 60, DB7 75. Cost 4 x 0.3 GPU-h.
