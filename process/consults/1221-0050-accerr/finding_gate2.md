# E-0179 S2: cost variants on the 16 equal-byte plans (12-20 20:1x)
Data: agg2/raw_t{0..11}.npz (S1 agent, 3.85 GPU-h; cost2.npz sha 5df54471...), code/gate2_179.py, gate2b_179.py (CPU), outputs results/agg2/gate2*.json.
Truth as in finding_gate1.md (E-0172 missing-exit share, 16 plans, nearest-rounding runs). Variants fixed in the notebook before scoring (V8 added after, as a control).
2-bit heads priced as nearest (matching the runs) except V0.
| variant | reads | Spearman | resolved pairs | w/o G7 Spearman | pairs |
|---|---|---|---|---|---|
| V0 C2, 2-bit priced as quad (gate 1) | 4016 | 0.40 | 47/63 | 0.27 | 34/50 |
| V1 C2, 2-bit priced as nearest | 4016 | 0.51 | 49/63 | 0.41 | 36/50 |
| V2 repeat-continuation readout | 4016 | 0.05 | 32/63 | -0.16 | 19/50 |
| V3 pivot-word readout (Wait/But/...) | 4016 | 0.22 | 33/63 | 0.05 | 20/50 |
| V4 C2 on boundary reads only | 458 | -0.34 | 22/63 | -0.63 | 9/50 |
| V5 C2 on top-1 % p_close reads | 47 | -0.32 | 20/63 | -0.57 | 8/50 |
| V6 C2 on late reads (t/T > 0.5) | 1978 | 0.48 | 48/63 | 0.37 | 35/50 |
| V7 one-sided signed suppression (plan level) | 4016 | -0.37 | 24/63 | -0.63 | 12/50 |
| V8 control: flat readout error, no gradient | 4016 | 0.26 | 38/63 | 0.10 | 25/50 |
| Eq. 8 | - | -0.22 | 25/63 | -0.45 | 13/50 |
Readings: codec matching helps (V1 > V0). The loop/pivot readouts and every "closing opportunity" restriction do worse; </think> is never inside
the production sampler's support (T 1, top-k 20, top-p 0.95) at any read. So C2 does not work through local closing decisions: it works as a
direction in which head errors are weighted (V1 49/63 vs flat error 38/63). Open: is that direction specific to </think> or would any rare
token's log-prob gradient do as well (needs a random-token control, GPU)? Several variants were scored on the same 16 plans: V1 must pass fresh
equal-byte plans before it is credited. HX1017 vs DB7 known beforehand.
