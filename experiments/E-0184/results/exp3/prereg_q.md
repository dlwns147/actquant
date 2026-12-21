# E-0184 Exp 3 pre-registration: where the B2T format loss (missing Zebra solution object) lives in the state (frozen before the run)
Plan B2T (E-0183, 6,997,856 B, quad codec, K3 g128, W4 awqclipstd); same-history branches in ONE B2T engine (br184q = br184b + d170 quad glue in ls126,
gated by the D1 parity smoke: LS vs plain quad engine bitwise 16/16, batch independence at fixed MF 16/16). AMENDED before any Exp 3 run (coordinator
'B2T/HX1017'): the identical spec (q3_00..04, sha 81e45ee9 / ccd1be2d / e7d7265f / 16a4345d / 72df06a9; MF 250) also runs under HX1017.pt (jobs q3H_*):
its R0 rows = arm HX (the B2T history read with HX1017 widths from the prompt on: past AND future widths), its stopq rows reported only.
Added rule (W): HX - R0 retention >= 20 pp with CI excl 0 at a point = the HX1017 widths restore the format when they also shape the history;
compared with Rall at the same point it separates 'width of the whole run' from 'exact future only'. Scoring: code/score_q184.py (gs15 container). Panel results/panelq184.json (code/mkq184.py, seed 184):
 32 format-loss items (B2T finished without a parsed solution while HX1017 parsed; 284 of 546 qualify) + 8 retained items (B2T finished and parsed).
Points: pA = te - 64 (before </think>), pB = te + 1 (answer phase starts); te = position of </think> in the stored B2T history (median 3,764; answer median 293 tokens).
Arms (Q rows only; stopq = exact fp32 state from t_b, past error kept): R0 (B2T), Rall (all 24 GDN layers), RJ (11,12,14: the confirmed no-stop group),
 RL (20-23: coordinator candidate), RB2 (8,11,14,17,20-23: layers B2T puts entirely at 2 bit). K = 3 free rows per arm, seeds common, n_end = t_b + 4,096 (cap 16,384).
Outcome: retention = row finished AND tasks99.zebra_score parsed (unfinished = not retained); per item mean over K; paired difference vs R0;
 bootstrap over the 32 loss items (10,000, seed 0), 95 % CI. Retained items: harm-free check only (Rall must not lower retention by >= 1/3 item mean).
Rules: (S) state carries the format loss at a point iff Rall - R0 >= 20 pp with CI excluding 0 (else: the loss is fixed before that point or lives
 outside the recurrent state: KV / attention / weights path, all identical between B2T and HX1017 except the state widths, so a Rall null at pA
 means the damage is already in the history (accumulated state error, KV written under it) rather than in the ongoing writes).
 (G) a layer group carries it iff its rescue >= 1/3 of Rall's at that point with CI excluding 0.
Predictions (mine): Rall rescues >= 20 pp at pA and less at pB (the answer is written from a state shaped during thinking; part of the damage is in
 the past KV); RB2 carries >= 1/3 of Rall (B2T starves those layers); RL carries >= 1/3 (E-0183 candidate) but RJ < 1/3 (format loss and no-stop
 are different loci). Falsifier of 'ongoing state writes cause format loss': Rall at pB and pA both < 20 pp.
Diagnosis on benchmark items; the format-retention decision is confirmed independently on the non-benchmark struct prompts (required JSON keys).
