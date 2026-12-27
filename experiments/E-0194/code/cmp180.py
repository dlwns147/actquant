"""cmp180.py OLD.jsonl NEW.jsonl: two runs of one spec, value by value: every field of every row (tokens, step records) and every array beside them (counters, ledgers, codes' crc). Last line PASS when all are equal"""
import sys, os, json, glob, numpy as np
a, b = sys.argv[1:3]; bad = []; n = 0; rd = lambda f: {(x['rid'], i): x for i, x in enumerate(sorted((json.loads(l) for l in open(f)), key=lambda x: x['rid']))}; A, B = rd(a), rd(b); assert A.keys() == B.keys(), 'rows differ'
for k in A:
    for q in A[k]:
        if q in ('wall', 'time', 'sec', 't0', 't1'): continue
        n += 1
        if A[k][q] != B[k].get(q): bad.append((k[1], q))
d = np.concatenate([np.abs(np.array(A[k]['st'], float)[:min(len(A[k]['st']), len(B[k]['st']))] - np.array(B[k]['st'], float)[:min(len(A[k]['st']), len(B[k]['st']))]) for k in A]); print(f'[cmp180] {len(A)} rows, {sum(len(x["gen"]) for x in A.values())} tokens, {n} fields, differ {len(bad)} {bad[:6]}; step records: largest distance {d.max()}, unequal {int((d > 0).sum())} of {d.size}')
fa = {f[len(a):] for f in glob.glob(a + '.*.npz')}; fb = {f[len(b):] for f in glob.glob(b + '.*.npz')}; bad += [('files', sorted(fa ^ fb))] if fa != fb else []
for s in sorted(fa & fb):
    X, Y = np.load(a + s, allow_pickle=True), np.load(b + s, allow_pickle=True); r = []
    for k in X.files:
        x, y = X[k], Y[k]; e = x.shape == y.shape and (np.array_equal(x, y, equal_nan=True) if x.dtype.kind in 'fc' else np.array_equal(x, y)); r.append((k, x.shape, e))
        if not e: bad.append((s, k))
    print('[cmp180]', s, 'arrays', len(r), 'differ', [q[:2] for q in r if not q[2]], 'crc of codes, scales, queue', next((q[1] for q in r if q[0] == 'hcrc'), '-'))
print('cmp180', 'PASS' if not bad else 'FAIL'); sys.exit(bool(bad))
