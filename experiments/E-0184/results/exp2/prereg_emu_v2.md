# E-0184 Exp 2 decomposition pre-registration v2 (amends prereg_emu.md, sha f9a7df12..., after three 2-group smokes; frozen before the full run)
Why amended (smoke facts, logged 2026-12-21): (1) EN (per-step nearest re-encode, no PW queue) has 3.0x (Q) / 1.8x (F) the deployed forced KL, because the
deployed PureWrite reads out O + the 8 latest fp8 rank-1 updates (state98f S2); the v1 KL validity clause is dropped, validity is behavioural only.
(2) ED (subtractive iid dither) is NOT size-matched in effect: 9-13x EN's KL (fresh independent error random-walks through slowly decaying heads; nearest
re-encoding is nearly idempotent). ED stays as a structure arm but is not read as "same size, decorrelated". (3) EL (lost-update restore) is
non-specific: the lost mask covers 85-88 % of elements per step and a random mask of the same per-row rate (ER) gives the same KL (Q 0.008 vs 0.009,
F 0.0056 vs 0.0052); EL/ER are dropped from the behaviour run. New: size dose arms (emu alpha: written state x + alpha (near(x) - x)).
Design: code/mkemu184.py --arms EN:near,EH:near:0.5,EQ:near:0.25,ED:dith (emu_00..03, emu_manifest.json; emu_03 holds the 40th group, MF 32), br184c, MF 250, Slurm RTXPro6000.
40 histories (24 Qcap, 16 FH), p1, all 24 GDN layers; per arm one forced row (W 512) + K = 2 free full-cap rows; seeds common within a group.
 Q: R0 deployed, R1f (KL ref, forced only), R5 stopq, EN / EH / EQ / ED = stopq + emulator from t_b.   F: H0 exact, H5 reencode, EN / EH / EQ / ED = exact + emulator.
Score: nostop (ana1_184 definition), per history mean over K, paired differences, bootstrap over histories (10,000, seed 0); thresholds unchanged
 (rescue >= 19.44 pp, harm >= 7.7 pp, CI excluding 0).
V (validity): |nostop(EN) - nostop(R0)| < 19.44 pp (Q) and |nostop(EN) - nostop(H5)| < 19.44 pp (F). If V fails, the emulator claim is limited to itself.
H-size (error size drives no-stop, structure fixed): EQ rescues vs EN >= 19.44 pp (Q, CI excl 0) and on F harm(EQ) <= harm(EN) - 7.7 pp; monotone EN >= EH >= EQ.
H-iid (temporal structure matters beyond size): ED nostop >= EN nostop on both Q and F (independent per-step error is worse than sticky nearest error).
Predictions (mine): V passes; H-size holds with a threshold, not a line (EH ~ EN, EQ rescues: forced KL EN 0.031 / EH 0.029 / EQ 0.012 on h00);
 ED -> nostop near 100 % (degenerate output). Falsifier of the size account: EQ (KL at the deployed level) still not stopping like EN.
Diagnosis on benchmark histories; decisions confirmed on non-benchmark prompts afterwards.
