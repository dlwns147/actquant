# Smoke E-0082 (code hash 275f9c950f619c90f6a774889fb2db16913c838dd91c838f049775c5c9931ee6)
| check | expected | actual | tolerance |
|---|---|---|---|
| re-calibrated GGA plan vs frozen plan: heads that differ | 0 | 0 of 768 (max abs dw 0) | 0 |
| no-op splice, fp and pert snapshots, 64 steps: max abs dNLL | 0 | 0 | 0 |
| this hook vs StateQuant's patch, all 24 layers, 32 docs x 32 steps: max abs dNLL | 0 | 0 | 0 |
| every plan's bytes | 7,465,984 | 7,465,984 | 0 |
| exact byte DP at lambda 0 vs GGA@44 | 0 heads | 0 heads | 0 |
Smoke run E-0082-smoke: layer 0, 32 alloc docs; fp 74 s, pert 82 s, kvswap 38 s per batch; 40.9 GB.
Known-answer contrast (code/known_answer.py, synthetic): /SSD/actquant_rloop/work/rloop/experiments/E-0082/code/analyze.py:32: RuntimeWarning: Mean of empty slice
  M["item4"][a] = dict(nll=float(N[a].mean()), excess=ci((N[a] - N["fp"]).mean(1)), flips=float(fl.mean()), flips_low=float((B["margin"] < 1)[fl].mean()), margin=float(np.median(A[a]["margin"])))
/usr/local/lib/python3.12/dist-packages/numpy/_core/_methods.py:142: RuntimeWarning: invalid value encountered in scalar divide
  ret = ret.dtype.type(ret / rcount)
known answer PASS {'T10': (0.1, 0.1), 'R10': (0.06, 0.06), 'rest10': (0.04, 0.04), 'lam1_gga': (-0.02, -0.0204), 'lam10_gga': (0.01, 0.00993), 'lam1_layer0': (-0.01, -0.01047)} {'lam1': True, 'lam10': False}
score.py: the prereg has no predictions block (feasibility), so there are no win / kill rows to check.
