# E-0147 p1 — tvs1 (C-0176) cheapest check of A5: is the K3-on branch-dominated state response flat in width (2 vs 3 bit) per head?
Basis: review process/derivations/tvs1/review_2.md (verdict valid, predictive not ready after one revision; PROCESS.md derivation table: "still not ready -> only the cheapest check of what it lacks"; its first open item, A5, cheapest_check verbatim: "data in hand: E-0145 p1 rows (win,t,layer,head,width,dL) on CPU — paired mean |dL| at width 2 vs 3 per head with bootstrap CI as a flatness proxy").
Follows: E-0145 p1 (saved rows win, t, layer, head, width, dL, lin, op, eta2, do2 for both draws s0 / s1; see experiments/E-0145/report.md and its results/ for where the rows live).
Differs: records-only CPU re-analysis; no new forward pass, no GPU.
Already measured: E-0145 p1 M_K1 +0.094±0.139 (s0) / +0.669±0.526 (s1), response ~100x first-order with K3 writes on, heavy-tailed; K3 off linear ratio 1.03. E-0146: two byte-equal plans one 2<->4 exchange apart disagree on every 32/32 trace (W = 1.000).
Grounding: none — assumption check named by the proof review (D-138). Theorem 4 / A5 of the derivation: in the branch-dominated regime (beta ~ 0) the finite response does not depend on width, so a TV objective cannot move any feasible exchange; if |dL| grows with width gap (beta > 0) the finite-TV candidate stays PARK.
Analysis: per (head, draw) paired difference D = mean|dL|(width 2) - mean|dL|(width 3) over the same windows; flat <=> D/mean|dL|(3) interval contains 0 and its bound is below the review's tolerance.
Derivation: tvs1 review_2 (valid).
Prediction: flat (beta ~ 0) on heads upstream of a K3 write: the tvs1 author's rev_1 says the deployed K3 path is branch-dominated.
Stop if: the rows do not carry both widths on the same windows for a head -> report which heads/draws lack pairing; no substitute measurement.
Executor: sonnet. CPU only (no GPU), read-only on E-0145 data; <= 30 min.
Work:
 1. Load the E-0145 p1 rows; for every (draw, layer, head) with both width 2 and width 3 rows on the same windows, compute mean |dL| per width, the paired ratio r = mean|dL|(2)/mean|dL|(3) and a window-bootstrap 95% CI (2,000 resamples). Also the same for the K3-off rows if they exist (control: there |dL| should scale ~ with the step size, ratio ~2).
 2. Table per head and draw; count heads whose CI contains 1 (flat) vs excludes it; also report the tail (max/median |dL|) per width.
Results (decided before the run): CI of r contains 1 on all K3-on heads in both draws, and the K3-off control is not flat -> A5 holds: TV and Eq. 8 cannot be told apart by width on the deployed path -> C-0176 closed (explanation only, Eq. 8 stays). r CI excludes 1 (r > 1) on any head in both draws -> A5 fails there: C-0176 stays PARK with those heads named. Mixed -> report.
Write results/probes/p1.md (Korean, answer first) + report.md (answer first; table; differs/same). Commit only experiments/E-0147. Clean temp files.
