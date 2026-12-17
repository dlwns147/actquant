# Derivation stb1: ex-ante instability (blow-up) criterion for a low-width quantized GDN state under the GGA+PW codec (D1, deliverable: math)
Source: analysis note process/notes/1218-replayratio (needs_derivation): "prospective bounds on relative radial growth over reachable
codec states and inputs"; srp1 review_2/3 asked for "an ex-ante criterion for low-width instability". User G-81: the state mixed-precision
model must beat the latest best published modeling; none of GGA+PW, PACE, STEPQuant, LoReS models low-width divergence (frontier 2026-12-18).
Question: from quantities available before generation (per head: gates a_t, b_t, key/value statistics, codec width b, group/scale rule,
PW queue length), derive a bound or criterion that says whether the stored state's norm ratio to the fp32 reference grows without bound
over a horizon T (the note's cumulative relative radial growth: max_t log r0 + sum log(g_s / g_s^ref) > log r*), and which heads/widths
cross it. Use the exact identity ||Y+J||^2/||Y||^2 = 1 + 2 u c + u^2 (note section 6) and the delta-rule transition A_t = a_t (I - b_t k_t k_t^T).
Facts: E-0139 p3 (replay diverges in heads (19,14), (19,15), (22,16), (22,17); ratios width-dependent), E-0142 (L22 H16 at 2 bits: median
3,824x at 4K, > 10x in 99.5% of traces; fp32 continuation +29.9 accuracy points), E-0140 p1 (blow-ups even in the best queue-preserving plan).
Prediction obligations: name, before seeing more data, which (head, width) cells cross the criterion at 2, 3, 4 bits; the four observed heads
are the held-out check (do not fit on them); state the rival (PACE / STEPQuant contraction bounds that assume ||A|| <= 1 and decaying error) and
where it predicts no divergence.
Decision it serves: an allocation constraint (forbid unstable cells) or a stability-aware price added to the D1 state model.
