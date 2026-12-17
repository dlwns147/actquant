# E-0139 p3 — offline (CPU, data in hand): does srp1's A6 hold, i.e. is the replay / one-step price ratio of a head = 1 - a_h^2?
Basis: review process/derivations/srp1/review_3.md (verdict valid, predictive not ready after 3 rounds; open[0] = A6 cheapest check, verbatim below).
Follows: review_3 open A6 cheapest check: "Data in hand: E-0139 p1 prices.npz. Under A6 the per-head replay/one-step ratio equals 1-a_h^2. Compare layer 21 h1 vs h29 (expected ratio <= ~0.23 from p4's k), noting p1 covers widths 2-3 only. Then the weighted E_prev.xi, E^2, eta^2 table for the four (head, width) pairs."
Differs from p1/p2: no GPU, no new replay; existing arrays only (user D-137).
Already measured: results/probes/p1.md (replay vs one-step prices at widths 2-3, 768 heads, 8 traces), results/probes/p2.md (layer 21 per-head layer-output errors, widths 2-4) — leave open whether the replay/one-step ratio is predicted, without fitting, by the head's decay.
Grounding: none — a no-fit check of a reviewed derivation's assumption on data in hand.
Analysis: if replay/one-step = 1 - a_h^2 per head (a_h = the head's mean per-token decay from the same traces), srp1's re-injection price is Eq. 8 divided by a lifetime factor and adds no new allocation information; if the ratio departs from 1 - a_h^2 in a structured way (by width, by layer band, by write statistics), the price carries information beyond Eq. 8.
Derivation: srp1 A6.
Prediction: none stated by the derivation as a point value (review_3); report the fit-free comparison.
Stop if: always stop after this table; it is a single check.
Executor: sonnet. CPU only (no GPU at all). Small budget.
Setup check: reproduce p1's reported replay/one-step ratio range (0.4-0.7%) from prices.npz before anything else.
Work:
 1. From p1's arrays: per head and width (2, 3) the replay price, the one-step price, their ratio; per head a_h (mean decay over the same tokens; state how computed).
 2. Ratio vs 1 - a_h^2: Spearman and Pearson over 768 heads per width; residual by layer band (0-5, 6-11, 12-17, 18-23) and by width; layer 21 h1 vs h29.
 3. If p1/p2 arrays allow: the weighted E_prev.xi, E^2, eta^2 table for (L21 h1, L21 h29) x (w2, w3); else say which array is missing.
Write results/probes/p3.md (Korean) + report.md section; answer first; differs/same. Commit. Clean temp files.
