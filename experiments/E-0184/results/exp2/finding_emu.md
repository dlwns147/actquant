# E-0184 Exp 2 emulator decomposition (prereg_emu_v2.md, sha 300863a7 then wording fix): V FAILS -> claims limited to the emulator; line stopped (D1)
Runs emu_00..03 (Slurm, br184c, MF 250 / 32; ~1.35 GPU-h each for 00-02, 3.4 steps/s because the emulator runs per layer per step in torch).
24 Qcap + 16 FH histories, p1, all 24 GDN layers, K = 2 free full-cap rows per arm (results/exp2/emu_effects.json).
 nostop %   Q: R0 70.8 | R5 20.8 | EN 97.9 | EH 95.8 | EQ 81.2 | ED 0.0        F: H0 25.0 | H5 75.0 | EN 100 | EH 93.8 | EQ 65.6 | ED 0.0
 median forced KL Q: R0 0.053, R5 0.020, EN 0.092, EH 0.066, EQ 0.047, ED 3.40;   F: H5 0.024, EN 0.061, EH 0.038, EQ 0.020, ED 3.49
V (validity): EN - R0 = +27.1 [+12.5, +43.8] (Q) and EN - H5 = +25.0 [+9.4, +43.8] (F), both >= 19.44 -> FAILS. Per-step nearest re-encode without
 the PW queue (the deployed readout keeps the 8 latest rank-1 updates in fp8) is WORSE than the deployed codec: emulator claims only.
H-size (within the emulator): EH (alpha 0.5) = EN (-2.1 [-6.2, 0.0] Q; -6.2 [-15.6, 0.0] F); EQ (alpha 0.25) lowers nostop by 16.7 [4.2, 31.2] on Q
 (below the 19.44 threshold) and 34.4 [15.6, 53.1] on F (passes), while still harming vs exact (+40.6 F). Not monotone-linear: halving the error
 changes nothing, quartering it gives a partial effect; EQ's forced KL (0.047 / 0.020) is at the deployed level yet EQ still does not stop like R0 (Q 81 vs 71).
H-iid: ED (iid subtractive dither) collapses: every row stops within ~1,000 tokens (median 978 new tokens; forced KL 3.4-3.5): degenerate output, not a
 rescue. Fresh independent per-step error accumulates through the slowly decaying heads (the E-0180 weylsd failure family); H-iid as worded
 ('ED nostop >= EN') is falsified only nominally -- nostop is not a valid outcome for a collapsed model.
Reading: a structure-preserving per-step error that is quartered in size still holds the model in no-stop more than the deployed codec, so the error
 SIZE alone (as forced KL measures it) does not predict exit; the deployed codec's queue (exact recent updates at readout) matters. Per D1 the
 emulator line is not extended.
