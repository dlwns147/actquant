# E-0184 Exp 2 step 0 pre-registration: which GDN layers carry the ongoing-quantisation effect (frozen before the run)
Design: code/mkloc184.py + code/br184b.py (per-layer ls126 modes). 40 groups = every Qcap (QL+QO, 24) and FH (16) history of the panel at p1 (t_b = 1024).
Forced rows, W = 512 tokens of the original continuation, metric = mean per-step KL(fp32 reference || row) (R1f for Q, H0f for F):
 Q: R0f, R5f (stopq all), S_j = stopq@j only, O_j = stopq all but j, Glate = stopq@20-23, GB2 = stopq@8,11,14,17,20-23, CHKall (= R5f, path check).
 F: H5f (quantise all from t_b), Q_j = quantise only j, P_j = quantise all but j, Glate, GB2 (reencode@...), CHKall.
Shares (per history, then mean): rescue share s_j = (KL(R0f) - KL(S_j)) / (KL(R0f) - KL(R5f)); need n_j = (KL(O_j) - KL(R5f)) / (KL(R0f) - KL(R5f));
 harm share h_j = KL(Q_j) / KL(H5f).  Additivity = sum_j s_j (and sum_j h_j).
Why KL: Exp 1 forced-read KL ordered the arms as behaviour did (R1 0 < R2 0.009 < R5 0.03 ~ R3 0.03 < R0 0.056 at p2/p3, but R3 behaved like R0),
 so KL is a SCREEN only; the located group is confirmed on behaviour (full-cap nostop) on non-benchmark prompts before it enters any cost.
Decision rule (frozen): candidate group J = smallest set of layers, by descending mean max(s_j, h_j), whose summed rescue share >= 0.5 (cap 8 layers);
 if no 8 layers reach 0.5 the effect is called distributed and Exp 2 decomposes on ALL layers. Control group = the same number of layers
 with the lowest shares and >= as many 2-bit heads.
Predictions (mine): (a) distributed: top-4 single layers reach < 0.6 summed share; (b) near-additive: 0.5 <= sum_j s_j <= 2;
 (c) Glate share < 0.25 and GB2 share < 0.5 (the B2 starved layers are not where the DB7 no-stop comes from);
 (d) rescue and harm shares rank layers alike (Spearman >= 0.6).
