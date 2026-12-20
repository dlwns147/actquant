# E-0184 Exp 0: reproducibility of an un-intervened branch (harness br184.py, gs15 RTX PRO 6000, 2026-12-21)

Harness: one DB7/K3 engine (E-0176 a1 path: 128-token chunk prefill, K3 g128 KV, reference codec switches) with the E-0126 ls126
per-row mode: mode 1 = DB7 codec state, mode 0 = exact fp32 state slab (F32-plan arithmetic). F rows prefill without piece quantisation.
Rows are forced along a stored E-0176 history (sampler still draws one uniform per step, so the original RNG stream stays aligned).
Runs: out/smoke (MF 32, 24 rows: h00 a1 MATH loop-cap history and h16 a2 MATH history, branch at t=1024), out/smoke_plainQ
(same Q rows, ls126 OFF = plain DB7 engine, MF 32), out/smoke_mf64 (smoke spec at MF 64). Files on gs15 /SSD/actquant_rloop/E-0184/out.

| check | result |
|---|---|
| identical twin rows (same history, same RNG, different slots), Q and F | generated tokens and all per-step stats bitwise equal (both pairs) |
| ls126 mode-1 row vs plain DB7 engine, same MF | tokens and stats (log p, log p(</think>), log p(im_end), entropy) bitwise equal over 1,279 steps (6 rows) |
| F row (mode 0, fp32 prefill) with the original a2 RNG, branch at 1024 | reproduces the stored a2 tokens for all 256 free tokens, at MF 32 and MF 64 |
| Q row (mode 1) with the original a1 RNG, branch at 1024 | reproduces stored a1 tokens for 58 (MF 32) and 20 (MF 64) tokens, then diverges |
| same rows at MF 32 vs MF 64 | logits differ from the first step (e.g. log p(</think>) -26.50 vs -26.17); free rows of both kinds diverge 20-200 tokens after the branch |

Reading: within one job (fixed row count) a branch is deterministic and row-independent, and the ls126 harness equals the deployed
DB7 path bitwise. The batch size changes logits slightly (GEMM shapes), and sampled continuations then diverge within tens to hundreds
of tokens; the quantised state path diverges faster than the fp32 path (the codec's rounding turns tiny logit/state differences into
discrete jumps). Consequences for Exp 1: all arms of a history x point are compared inside one job at the same MF, with common random
numbers (same sampler seed per k across arms); effects are read as distributions over histories x seeds against the un-intervened
control R0 / H0 of the same job, never against the stored continuation.
