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
