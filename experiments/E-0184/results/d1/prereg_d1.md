# E-0184 D1 pre-registration (coordinator, research review 1221-0945, binding): same-history design on the DEPLOYED path, HX1017 widths + quad codec
Engine: br184q (br184b + d170 quad glue in ls126: S-plan launch gets d170.kw, shared count advances once per step via d170.after; reencode disabled)
under env184q.sh (E-0180 quad engine; codeq/gdn126s = E-0180 dither kernel + E-0176 all-fp32-layer fix, because E-0176/code shadows it with an
unpatched copy). TT phase counter during an fp32 phase: it keeps advancing for mode-0 rows (shared per-step add); those rows never re-enter the
codec (no reencode), so their phase is never read again. Gate (before any D1 output is read): smoke d1smoke (LS on) vs d1smokeP (E126_LS = 0, plain
quad engine), MF 512, 16 rows: bitwise equal generations; plus token reproduction of the stored E-0183 HX1017 rows (prefix length, reported).
Panel results/paneld1.json (code/mkd1_184.py, Random(184)): 24 capped HX1017 histories (12 MATH-200, 12 Zebra-546) + 16 finished (8 + 8, n_gen >= 1,536).
Point p1 (t_b = 1,024), K = 2 free full-cap rows, seeds common (184500 + 1000 + k), MF 240, identical spec in four jobs (sha 7b0e8b68...),
each job one plan (an engine holds one plan, so the width arms are separate jobs with an identical row layout; the engine is deterministic and
batch content does not enter a row's logits at fixed MF, so seeds pair across jobs; checked by d1indA/d1indB: 16 forced rows at MF 240 next to 16 other rows that are plain in A and stopq in B must give bitwise-equal per-step stats; if not, the width arms are paired only by seed, not bitwise):
 d1HX  (HX1017.pt):  R0, Rall (stopq all 24), RJ (stopq@11,12,14)
 d1Wp  (W+: layers 10-14 every head one menu step up; +375,808 B, 7,373,664 B): its R0 rows = arm W+  (its Rall/RJ rows reported, not decided on)
 d1Wc  (same +375,808 B in layers 17-23, exact-byte DP, squared-bytes even spread, 219 heads): R0 rows = arm Wc
 d1Weq (W+ funded by down-moves on the 6/8-bit heads of layers 0-6, floor 3 bit, plus 3->2 moves for byte exactness; 6,997,856 B exactly; 75 donor heads)
 Plan sha256 (results/d1/plansw184.json): Wp b4f7d446..., Wc 02292482..., Weq f4e9dcba...
 NOTE: a width arm reads the HX1017 history up to p1 WITH its own widths (past state error differs as well as future writes), unlike stopq.
Score: nostop (full-cap row not stopped). Capped histories (QC, n = 24): rescue X = nostop(R0) - nostop(X); finished (QN, n = 16): harm X = nostop(X) - nostop(R0).
Per history mean over K; bootstrap over histories (10,000, seed 0), 95 % CI.
Frozen decisions (relative to Rall):
 STOP-EXIT: Rall rescue < 10 pp or its CI includes 0 -> state error no longer limits exit under HX1017 + quad: report and stop the exit line (Exp 3 continues).
 Otherwise, with R = Rall rescue:
  DOSE: W+ rescue >= R/3 with CI excluding 0, AND Wc null (CI includes 0 or point < R/3), AND Weq net positive (rescue CI excluding 0 above 0 on QC and
        harm on QN not >= 7.7 pp with CI excluding 0) -> per-layer-group dose response next.
  DONOR: W+ rescue >= R/3 (CI excl 0) but Weq not net positive -> measure donor-head harm next.
  Else (W+ < R/3 or CI incl 0): widths in 10-14 at this menu step do not reproduce the stop-quantising effect; reported, next step from the data.
 RJ is reported as the HX1017 replication of the DB7 group (RJ >= R/3 with CI excl 0 = replicated).
Then the same on E-0182 batch-a non-benchmark prompts (p0).
Predictions (mine): Rall rescue 20-35 pp (quad reduces but does not remove it; HX1017 capped 15.5 % MATH / 13.6 % Zebra vs DB7's higher rate);
 RJ >= R/3; W+ rescues 5-15 pp (one finite step is far from exact; below R/3 is likely); Wc ~0; Weq ~ W+ minus a little.
