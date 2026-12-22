"""check190s1.py SMOKE.jsonl LAM0.jsonl: pass criteria of the stage-1 smoke (rows HX / RSR / FLIP of 2 items; second file = the same spec with lam = 0)"""
import json, sys
import numpy as np
L = lambda f: {(r['group'], r['meta']['arm']): r for r in map(json.loads, open(f))}; A, Z = map(L, sys.argv[1:3]); I = sorted({k[0] for k in A}); bad = 0
def ck(c, m):
    global bad; print(('ok   ' if c else 'FAIL ') + m); bad += not c
ck(len(A) == len(Z) == 6 and len(I) == 2, f'{len(A)} + {len(Z)} rows, {len(I)} items')
for i in I:
    h = A[i, 'HX']; t = h['t_b']; k = t - h['stat_from'] + 1                    # steps whose logits no RSR write can reach: emitted tokens stat_from .. t (the step that emits token t makes the first RSR write AFTER its reads)
    for a in ('RSR', 'FLIP'):
        r, z, hz = A[i, a], Z[i, a], Z[i, 'HX']; ck(r['gen'][:t] == h['gen'][:t] and r['st'][:k] == h['st'][:k], f'{i} {a}: forced text and every statistic up to the first RSR write == HX ({k} steps)')
        ck(r['st'][k:] != h['st'][k:], f'{i} {a}: statistics differ from HX after the boundary (largest |d log p| in the first 8 common steps {max(abs(x[0] - y[0]) for x, y in zip(r["st"][k:k + 8], h["st"][k:k + 8])):.3f})')
        ck(z['gen'] == hz['gen'] and z['st'] == hz['st'], f'{i} {a} at lam = 0 == HX of the same batch: {len(z["gen"]) - t} new tokens and all statistics')
    ck(A[i, 'HX']['gen'] == Z[i, 'HX']['gen'] and A[i, 'HX']['st'] == Z[i, 'HX']['st'], f'{i}: the HX row is the same whether the rows beside it use lam 32 or lam 0')
    ck(A[i, 'RSR']['st'] != A[i, 'FLIP']['st'], f'{i}: RSR and FLIP differ')
for f, lo, hi in ((sys.argv[1], 0.01, 0.25), (sys.argv[2], 0.0, 0.0)):
    q = np.load(f + '.rsr.npz'); c = q['st'][..., 0].sum((1, 2)) / (q['writes'] * q['st'].shape[1] * q['st'].shape[2]); m = q['st'][..., 2].sum((1, 2)) / q['st'][..., 1].sum((1, 2)); ck(bool((c >= lo).all() and (c <= hi).all()), f'lam {float(q["lam"]):g}: codes changed {dict(zip(q["rids"].tolist(), c.round(4).tolist()))} (stage 0 at lam 32: 0.065), error energy x {m.round(3).tolist()} (stage 0: 1.56), writes {q["writes"].tolist()}')
print('SMOKE PASS' if not bad else f'SMOKE: {bad} FAILED'); sys.exit(bad > 0)
