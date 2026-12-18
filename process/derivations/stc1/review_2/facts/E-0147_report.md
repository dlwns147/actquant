# E-0147 — tvs1 A5: K3-on |dL| 폭(2 vs 3) 평탄성

status: done (p1, p2, p3)

## Answer
**A5 fails on L12 h6 (both draws) and L1 h25 (s1); only L1 h25 s0 is flat → C-0176 stays PARK.** r = mean|dL|(w2)/mean|dL|(w3): s0 L1h25 1.025 [0.945,1.089]; s0 L12h6 1.285 [1.204,1.379]; s1 L1h25 1.185 [1.094,1.249]; s1 L12h6 1.223 [1.146,1.313]. The K3-off control could not be run from records (no K3-off rows saved).

## Table
See `results/probes/p1.md` (Korean; per head/draw means, r, CI, tails).

## Differs / same
- Prediction (flat on all K3-on heads): differs — 3 of 4 cells exclude 1, all with r > 1 (+18–29 %, not 2×).
- Same: heavy tails (max/median 16–87) as E-0145.
- Not done: K3-off control (rows absent); Stop-rule applied, no substitute measurement.
- Data: `/SSD/actquant_rloop/E-0145/out/*.pt` (read-only); code `code/flat147.py`.


## p2 — L12 h6 2↔3 교환의 paired sampler-TV 재생 (기전 검사)
**Answer: no consistent reversal of Eq. 8 → Eq. 8 stays; finite-TV candidate not widened on this exchange (C-0176 closed).** Exchange B = L12 h6 2→3 bit, L1 h25 3→2 bit (equal bytes 6,998,368; screened plan A of E-0146). Eq. 8 predicted B worse (+1.88e-6), fixed in `results/pair147.json` before replay. Paired mean post-sampler TV(B) − TV(A) over 32 windows (95% window-bootstrap CI): s0 −0.00048 [−0.00108, +0.00010]; s1 +0.00015 [−0.00035, +0.00067] (≈0.5% of mean TV 0.090). With later K3 payloads fixed to A's: s0 −0.00059 [−0.00117, −0.00003]; s1 +0.00013 [−0.00042, +0.00068]. Signs differ between draws; B−B_fix ≈ 0, so the K3 payload frequency is not supported as the cause. A and B are far apart (mean TV 0.06) but equally far from the reference.
Integrity (non-deciding window): A–A replay and A with fixed payloads give TV exactly 0, payload hashes match. fp16-clamp counts not measured. Deployed vLLM path, wikitext teacher-forced windows (512 prompt + 1536 forced), one exchange only. See `results/probes/p2.md`.


## p3 — cause analysis: step-level x_t, |x_t|, y_t
**Answer: same pattern in both draws — payload changes are not small (mean y = TV(B,Bfix) ≈ 0.048) and move the distance to R step by step (mean |x| ≈ 0.022), but with cancelling signs (mean x = +0.00011 [−0.00024,+0.00044] s0; +0.00002 [−0.00044,+0.00047] s1).** Recorded as the reason payload frequency failed to predict the order for this exchange: outputs move, distance to the reference does not on average. After the first payload difference (83% of steps): |x| 0.026, y 0.058, x ≈ 0 both draws; before it all three are exactly 0 (control trivial). Alignment confirmed (same shape (1536,20) for B, Bfix, R, A; matched by step index). Eq. 8 stays. One exchange, deployed path, top-20 TV; sign-cancellation not decomposed further. See `results/probes/p3.md`.
