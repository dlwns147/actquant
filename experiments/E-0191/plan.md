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

## Step 2: sign
Exact row + e and exact row - e, e = the plan's own accumulated state error, at shared prefixes; odd and even parts of the change in log-odds of </think> and in non-closing margins; then by layer group. Odd dominant -> a systematic push; even -> lost information.

## Then
A width rule only if the mediator is known, benchmark-free, and it predicts held-out joint interventions in sign and rough size. Budget 12 GPU-h.
