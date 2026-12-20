# E-0183 plan (research review 1221-0345 F1, F4, F6 taken)
A (0 GPU-h): per-layer width diff of B2 vs HX1017 vs E-0177 d7q; exact comparison of B1 and B2c width vectors (E-0178 dp178.py); if
  B1 != B2c, B2c is scored in C.
B (frozen before generation): 4 hybrid plans = B2 with HX1017 widths restored on one layer block (layers 0-5, 6-11, 12-17, 18-23),
  re-balanced to the identical deployed ledger total (engine ledger, 6,997,760 B arrays + quad counters as E-0182 reconciled).
  Predictions written first: which block restores Zebra 'solution' retention.
C (frozen before generation): DP plans at the same budget from C5 (E-0179 cost3, template+W4 label gradient, quad-priced and
  nearest-priced recorded; DP over the quad-priced one) and DB7; plus B2c if A requires.
Scoring: quad codec, W4, K3 g128, PW-S8, seed 162001, cap 16,384: B-plans on 546 Zebra + 200 MATH (E-0178 PoC set); C-plans on
  200 MATH + 150 Zebra (E-0180 draw). References: B2 / HX1017 quad rows reused only if token-identical on the same engine, else rerun.
  Paired item bootstrap 95% CIs; report acc, cap, finished acc, solution retention. No benchmark item feeds any cost.
Decision: a hybrid that keeps >= 95 % retention and MATH lower bound > 0 vs HX1017 localizes retention heads for a retention term;
  C5 DP that beats HX1017 on MATH with no Zebra loss becomes the cost candidate for the published-method comparison. The 16-plan
  pair gate is retired as a selection criterion (F6).
Budget ~10 GPU-h on up to 2 free gs15 GPUs.
