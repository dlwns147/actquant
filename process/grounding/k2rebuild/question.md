# Grounding question: K2 state rebuild (C-0168) step 0 — is there a recoverable span?

## Question
On frozen Qwen3.5-4B (W4 AWQ, K3 KV) with the P52DB7 7 MB GDN state plan (GGA+PW codec), among dev generations still
open (no </think>) at t0 = 4096 tokens, how much final accuracy does continuing from t0 with an fp32 state (FF) recover
over continuing with the deployed 7 MB state (QQ)? If the FF-QQ upper bound is below +5 points, accumulated state
content error is not the removable locus after 4K (KILL-traj) and no state-rebuild arm is worth building.

## Decision it serves
DEC-1218-g (corrects DEC-1218-f): FF-QQ ub < +5 -> KILL-traj; >= +5 with LB > 0 -> the full 6-arm contest
(RQ rebuild-from-tokens vs QE / QK / QZ / QQ / FF) with both gates' design lines.

## Facts (files)
- Candidate + attack + author answer: k2.md (scouts/261218-0109-ChTN K2).
- Gates: gate_codex.md (REJECT strong on test design: QK needs the rebuild norm; queue-only arm missing; KV rebuild arm),
  gate_claude.md (PARK moderate: FF-QQ span is the deciding missing fact; assumed 20-30 points, never measured on this subset).
- obs p71 (12-17): at 7 MB, wrong answers are 94-96% cap hits at 16,384; cap rate H7 0.598 / DB7 0.508 / HG7 0.435.
- obs p72 / p76: H7 vs DB7 trace divergence appears after about 2K tokens.
- E-0105 (paused 12-12): fp32-state promotion at step t on S5 codec, cap 32K, 63 items; partial rows only (H4096 14 rows); not comparable units.
- Nearest prior (gates): ReplaySSM arXiv:2610.13778, LeapQuant arXiv:2609.38166, Tail-Replay arXiv:2608.30310, periodic reset arXiv:2610.15139.

## What the grounding should give
Theory and current results on: whether error accumulated in a quantized recurrent state is recoverable by restoring a
clean state mid-generation (vs trajectory-borne damage already in the emitted tokens); expected size of the FF-QQ span
given cap-hit dominated errors; any published measurement of mid-generation state restoration on long reasoning; what
step 0 must measure that theory leaves open.
