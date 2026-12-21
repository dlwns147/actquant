# E-0184 Exp 2 decomposition pre-registration: which property of the per-step state codec error makes the hybrid not stop (frozen before the run)
Design: code/mkemu184.py + code/br184c.py (per-step emulator on the exact fp32 slab, DB7 plan widths, statecodecs.fit_codes scales, group 32 at 2 bit,
no PW queue). Point p1 (t_b = 1024), all 24 GDN layers, histories: every Qcap (QL+QO, 24) and FH (16) history of panel184 (same as the localisation).
Per arm one forced row (W = 512, KL to R1f / H0f) and K = 2 free full-cap rows (n_end 16,384), seeds common to all arms of a group, all in one job set (MF 330).
 Q (rescue): R0 deployed, R5 stopq (exact from t_b), EN/ED/EL = stopq + emulator near / dith / lost.
 F (harm):   H0 exact, H5 reencode (deployed from t_b), EN/ED/EL = exact + emulator.
Arms: near = deterministic nearest codes (the deployed rounding without the PW queue); dith = subtractive iid dither, same scales/clipping
(error size kept, temporal coherence destroyed); lost = near, but elements whose code is unchanged under this step's scales while the exact
value moved (explicit mask, clipped excluded) keep the exact value (lost updates restored, sign = exact increment).
Score: nostop = free full-cap row reaches 16,384 without im_end/eos (Exp 1 definition, ana1_184). Effects = paired differences per history
(mean over K seeds), bootstrap CI over histories (10,000, seed 0). E_pc = 58 pp (Exp 1), thresholds unchanged: rescue >= 19.44 pp, harm >= 7.7 pp.
V (validity, read first): EN reproduces the deployed codec when |nostop(EN) - nostop(R0)| < 19.44 pp (Q) and |nostop(EN) - nostop(H5)| < 19.44 pp (F)
 AND the median per-history ratio of forced mean KL, EN/R0 (Q) and EN/H5 (F), lies in [0.5, 2]. If V fails, ED/EL are read only against EN
 (as an emulator with its own failure) and the claim is limited to the emulator; the missing PW queue is then the first suspect.
H-coh (temporal coherence of the rounding error is the cause; E-0182 s1 input): ED rescues vs EN (nostop(EN) - nostop(ED) >= 19.44 pp, CI excludes 0)
 on Q, and on F ED harms < 7.7 pp while EN harms >= 7.7 pp (CI excluding 0).
H-lost (lost updates are the cause): EL rescues vs EN >= 19.44 pp, CI excludes 0 (Q), and on F nostop(EL) - nostop(H0) < 7.7 pp.
Size control: per-step relative error norms of ED vs EN are recorded (emu_st / forced KL); if ED's forced KL is not >= 0.5x EN's, a rescue by ED is
 not attributed to decorrelation alone (size changed).
Predictions (mine): V passes on behaviour; H-coh holds (ED rescues >= 19.44 pp; dithered error per step is the same size but does not accumulate
 along the state's slow directions); EL rescues partly (>= 19.44 pp on Q). Falsifiers: ED behaves like EN (coherence not the cause), or ED behaves
 like EN while EL rescues (lost updates, not coherence in general).
All of this is diagnosis on benchmark histories; a decision (an ingredient in a cost) is confirmed on non-benchmark prompts afterwards.
