# E-0184 D1 repeated on non-benchmark prompts (frozen before the run)
Prompts: the 200 E-0182 batch-a prompts (160 DeepScaleR math, 40 JSON struct) of prereg_nb.md, branch at p0 (t_b = 1), 1 free full-cap row per arm,
seed 184900 + prompt index common to all arms. Engine br184q, quad, MF 240 in every job (batch independence at fixed MF checked in D1).
 d1nbHX_00..02 (HX1017.pt): R0, Rall (stopq all), RJ (stopq@11,12,14)      d1nbWp / d1nbWc / d1nbWeq_00 (one plan each): the same R0 rows = arm W+, Wc, Weq.
 Spec sha (d1nb_manifest.json): HX 2d5c59ce / 68f29630 / 6771990c; the three width jobs ac57eb06 (identical).
Score: nostop; rescue X = nostop(HX R0) - nostop(X), paired per prompt, bootstrap over prompts (10,000, seed 0), 95 % CI; also by kind (math / struct).
Frozen decisions = D1's (prereg_d1.md) with R = Rall rescue here: STOP-EXIT if R < 10 pp or CI includes 0; DOSE if W+ >= R/3 (CI excl 0), Wc null
 (CI incl 0 or < R/3) and Weq net positive (CI excl 0, > 0); DONOR if W+ >= R/3 but Weq not net positive; else neither. RJ >= R/3 (CI excl 0) = replicated.
Predictions (mine): HX R0 nostop lower than DB7's 76.5 % (quad), Rall rescue 8-15 pp (may trigger STOP-EXIT on these prompts because many fresh
 math prompts do not finish even with an exact state: DB7 H0 70 % on math); W+ and RJ carry >= 1/3 if R passes; Weq ~ 0 as in D1.
