# E-0184 Exp 2 confirmation pre-registration (binding from check c1; frozen before the run)
Specs: code/mkconf184.py -> conf_00, conf_01 (manifest conf_manifest.json; sha256 9d69a04e..., 75c930b3...), br184b, MF 200, Slurm RTXPro6000.
Histories: the 40 localisation histories (24 Qcap QL+QO, 16 FH), point p1 (t_b = 1024). Free full-cap rows (n_end 16,384), K = 2 seeds per arm, common to all arms of a group.
Arms Q (rescue): R0 deployed; RJ = stopq@11,12,14; RC = stopq@19,20,22 (control); Rall = stopq on all 24 (all-layer control, = Exp 1 R5); RM5 = stopq@10-14 (exploratory).
Arms F (harm):   H0 exact;   HJ = reencode@11,12,14; HC = reencode@19,20,22; Hall = reencode all (= Exp 1 H5); HM5 = reencode@10-14.
Score: nostop = full-cap row not stopped (ana1_184 definition); per history the mean over K; paired difference vs R0 / H0; bootstrap over histories (10,000, seed 0), 95 % CI.
Confirmation rule (c1, frozen): J CONFIRMED iff rescue(J) = nostop(R0) - nostop(RJ) >= 19.44 pp with CI excluding 0 AND harm(J) = nostop(HJ) - nostop(H0) >= 7.7 pp with CI excluding 0.
Job validity: Rall rescue >= 19.44 pp and Hall harm >= 7.7 pp (both CIs excluding 0; Exp 1 gave -54 / +38 at p1). If the controls fail the job is uninformative.
If J fails while the all-layer controls pass: distributed effects / layer interactions are tested next (M5 is read as the first such test, then a
 leave-block-out design), before any head-level cost. Control C: expected rescue and harm < 7.7 pp (if C also rescues, width-starved layers matter after all).
Predictions (mine): Rall -50 [CI excl 0], Hall +40; RJ rescues 25-35 pp (about half of Rall: forced-KL share 0.57, but need-shares show redundancy, so
 behaviour may need more layers); HJ harms 10-25 pp; RC and HC < 7.7 pp; RM5 rescues >= RJ.
Diagnosis on benchmark histories only; a decision is confirmed on non-benchmark prompts afterwards (branching at p0 from fresh E-0182 prompts).
