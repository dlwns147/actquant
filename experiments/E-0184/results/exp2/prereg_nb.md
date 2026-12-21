# E-0184 Exp 2 non-benchmark confirmation of J = {11, 12, 14} (frozen before the run)
Prompts: E-0182 batch a (160 DeepScaleR math prompts with benchmark exclusions + 40 programmatic JSON-answer struct prompts); no benchmark item, no history.
Specs: code/mknb184.py -> nb_00..04 (nb_manifest.json; sha256 18165f53, 1c51fdc0, 8228340e, cd786aff, 9a973698), br184b, MF 240, Slurm RTXPro6000.
Per prompt, all free full-cap rows (16,384), branch at p0 (t_b = 1, right after the first sampled token), one seed per prompt common to all arms:
 Q side R0 (deployed DB7), RJ = stopq@11,12,14, Rall = stopq all 24;   F side H0 (exact), HJ = reencode@11,12,14, Hall = reencode all.
Score: nostop (row not stopped by 16,384). Paired differences per prompt, bootstrap over prompts (10,000, seed 0), 95 % CI.
Validity: Rall rescue (nostop R0 - Rall) and Hall harm (Hall - H0) both with CI excluding 0; a side whose all-layer control fails is uninformative.
Rule (base rates differ from the capped benchmark histories, so relative): J confirmed on a side iff its effect has CI excluding 0 AND its point
estimate >= 1/3 of the all-layer effect on that side. J is CONFIRMED overall iff both sides confirm.
Reported also by kind (math / struct); struct rows additionally scored later for the required JSON keys (format retention, read only, no decision).
Predictions (mine): R0 nostop 15-30 %, H0 < 8 %, Hall close to R0; RJ recovers 50-80 % of Rall's rescue, HJ 40-70 % of Hall's harm.
