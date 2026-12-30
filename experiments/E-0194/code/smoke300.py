"""smoke300.py [dir] (container or host; numpy; step 300): run s300 (joint300.py, fuse300.py, fill300.py, kern300.py) against run s300v (the present path: joint207.py, kern207.py). -> 'smoke300 PASS' | 'smoke300 FAIL'
 rows 0 to 3 (rule 'each', in one batch with the fill rows): tokens, step records, laws against the reference row, crc32 of every head's codes, scales and queue at every block end, bytes, KV widths, arrivals and errors of
              conversions: equal to the present path, bit for bit
 rows 4 to 7 (rule 'fill'): records finite; heads folded; codes did not move between folds (fill300.probe, layers 0 and 7); X4F, X8F, pathF charge the bytes of X4, X8, path at every token
 KL to the reference row (m nats a token, each | fill at the same widths and bytes) is told, not judged: short text, hand-made times"""
import json, sys, numpy as np

O = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0194/b'
a, b = f'{O}/s300_pk.jsonl', f'{O}/s300v_pk.jsonl'
A, B = ([json.loads(l) for l in open(f)] for f in (a, b))
bad = []
K = 4
z = lambda s: (np.load(a + s, allow_pickle=True), np.load(b + s, allow_pickle=True))
assert len(A) == len(B) == 8 and [x['rid'] for x in A] == [x['rid'] for x in B]


def eq(n, x, y):
    if not (x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == 'f')):
        bad.append((n, 'differs at', int((x != y).sum()) if x.shape == y.shape else (x.shape, y.shape)))


for i in range(K):
    for k in ('gen', 'st', 'prompt_ids', 'seed'):
        if A[i][k] != B[i][k]:
            bad.append((k, 'row', i, 'first at', [q for q, (u, v) in enumerate(zip(A[i][k], B[i][k])) if u != v][:1] if k in ('gen', 'st') else ''))
u, v = z('.sx.npz')
for x in A[:K]:
    eq(('sx', x['rid']), u[x['rid']], v[x['rid']])
p, q = z('.s159.npz')
h = p['hcrc']
assert h.ndim == 4 and h.shape[0] == 8, 'no crc: E300_CRC=1 / E285_CRC=1 are needed'
eq('codes, scales, queue by crc', h[:K], q['hcrc'][:K])
n = int((h[:K] != 0).sum())
if n <= K * 24 * 32 * 4:
    bad.append(('few states looked at', n))
for k in ('arr', 'err'):
    eq(k, p[k][:, :K], q[k][:, :K])
p, q = z('.j107.npz')
for k in ('ledger', 'pw'):
    eq(k, p[k][:K], q[k][:K])
    for i, j in ((1, 4), (2, 5), (3, 6)):
        eq((k, 'fill row against its each row', j, i), p[k][j], p[k][i])
s = np.load(a + '.s300.npz')
looked, moved, folded = s['probe'].tolist()
folds = int(s['folds'])
if not (looked > 0 and moved == 0 and folded > 0 and folds > 0):
    bad.append(('fill rows: looked, codes moved between folds, folded heads that moved, folds', looked, moved, folded, folds))
if not all(np.isfinite(u[x['rid']]).all() and np.isfinite(np.array(x['st'], float)).all() for x in A):
    bad.append(('a record is not finite',))
kl = u['COL'].tolist().index('kl_pq')
m = {x['meta']['arm'][4:]: round(1e3 * float(u[x['rid']][:, kl].mean()), 2) for x in A[1:]}
print(f'[smoke300] rule each: {sum(len(x["gen"]) for x in A[:K])} tokens of {K} rows, {n} head states by crc, step records, laws, bytes against the present path:', 'EQUAL' if not bad else 'see below')
print(f'[smoke300] rule fill: folds of single heads {folds}; heads looked at between folds {looked}, codes moved {moved}; pending writes folded at width steps {int(s["flushed"])}')
print('[smoke300] KL to the reference row, m nats a token, each | fill:', {k: (m[k], m[k + 'F']) for k in ('X4', 'X8', 'path')}, '; cut at the prompt\'s end, fill:', m['promptF'])
for x in bad:
    print('[smoke300]', x)
print('smoke300', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
