# E-0184 D1 on non-benchmark prompts (prereg_d1nb.md sha 83d5d5b6): frozen rule -> STOP-EXIT (Rall rescue < 10 pp), but Rall is not the ceiling here
Jobs d1nbHX_00..02 (R0 / RJ / Rall), d1nbWp / d1nbWc / d1nbWeq (R0 rows), br184q, quad, MF 240 everywhere, plans verified. 200 E-0182 batch-a prompts, p0.
 nostop %: HX R0 65.0 | Rall 60.0 | RJ 52.5 | W+ 53.0 | Wc 64.5 | Weq 59.0   (math 78.1 / 73.1 / 65.6 / 65.0 / 77.5 / 72.5; struct 12.5 / 7.5 / 0 / 5.0 / 12.5 / 5.0)
 rescue vs HX R0 (paired, bootstrap over prompts; results/d1/d1nb_effects.json):
  Rall +5.0 [+0.5, +9.5] | RJ +12.5 [+7.5, +17.5] | W+ +12.0 [+7.5, +17.0] | Wc +0.5 [-3.5, +4.5] | Weq +6.0 [+1.5, +10.5]
Frozen decision: R = Rall rescue = 5.0 < 10 pp -> STOP-EXIT ("state error no longer limits exit under HX1017 + quad" on these prompts).
But the rule's premise fails: stopping quantisation on ALL layers rescues LESS than on J = {11,12,14} alone (Rall - RJ nostop +7.5 [+3.0, +12.5]) and
less than W+ (+7.0 [+1.5, +12.5]). On the benchmark capped histories (D1, p1) the order was Rall > W+ > RJ. So "Rall rescue small" here does not mean
the state error is irrelevant: the J-layer / W+ effect is +12 pp with CIs well clear of 0, the same pattern as D1 (Wc null; Weq keeps about half: +6.0,
CI excl 0, so it is net positive here, unlike D1). Under DB7 (finding_nb.md) Rall 17.0 >= RJ 14.5 on the same prompts.
Open: why exact state on all layers from token 1 under the quad engine stops less often than exact J only. Candidates: (a) exact-state rows on many
fresh hard math prompts are limited by other error sources (W4 / K3 KV; DB7 exact H0 was 70 % nostop on math), and partial quantisation changes
lengths non-monotonically; (b) a quad-specific interaction of the mode-0 path at p0 (the D1 parity gates covered mode 1 only). Not resolved here.
I report the frozen outcome and leave the stop/continue call to the coordinator.

## Follow-up (coordinator: exit line continues; STOP-EXIT premise failed)
(a) Mode-0 parity gate under quad: F32 plan, 16 batch-a prompts, plain fp32-state engine (E126_LS=0) vs LS rows stopped at t=1: 16/16 generations
bitwise equal over 1,023 steps. The mode-0 exact-state path is exact; it does not explain the anomaly.
The investigation found the quad dither-decode bug in stopq (see finding_d1.md correction). Re-run d1nbHXf_00..02 (fixed; R0 rows 200/200 bitwise):
 nostop R0 65.0 | Rall 59.0 | RJ 53.5;  rescue Rall +6.0 [+1.5, +11.0], RJ +11.5 [+7.0, +16.5] (W+ / Wc / Weq unchanged: +12.0 / +0.5 / +6.0).
 Rall - RJ nostop +5.5 [+1.0, +10.5]: the anomaly SURVIVES the fix. Exact state on all layers from token 1 stops less often than exact state on
 J only, on these fresh prompts. Neither the mode-0 path nor the decode explains it; remaining candidates: non-monotone interaction between the
 exact layers and the quantised rest (e.g. exact early/late layers changing output length on hard math prompts where even exact rows rarely finish),
 not tested here. The frozen STOP-EXIT reading stays inapplicable (Rall is not a ceiling).
