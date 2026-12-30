"""smoke317.py [dir] (container or host; numpy; step 317 e): run s317e (kern317.py; rows E, R, X, F, G, U, Q) against s317ev (the present path: kern300.py; the same rows with H, a copy of G, in Q's slot). -> 'smoke317 PASS' | 'smoke317 FAIL'
 rows E R X F G U: tokens, step records, laws against R and against the exact row, crc32 of every head's codes, scales and queue at every block end, bytes, KV widths, arrivals and errors of conversions: equal bit for bit
 row Q: record finite; slots-only steps, steps with slots up, a slots-only step with more pending than the new slots; fill rows folded, codes did not move between folds
 KL(exact || row) of G and Q is told, not judged: short text, hand-made steps"""
import json, sys, numpy as np

O = sys.argv[1] if len(sys.argv) > 1 else '/SSD/actquant_rloop/E-0194/b'
a, b = f'{O}/s317e_pk.jsonl', f'{O}/s317ev_pk.jsonl'
A, B = ([json.loads(l) for l in open(f)] for f in (a, b))
bad = []
K = 6
assert len(A) == len(B) == 7 and [x['rid'] for x in A[:K]] == [x['rid'] for x in B[:K]] and A[K]['rid'].endswith('_s317eQ#1') and B[K]['rid'].endswith('_s317eH#1')


def eq(n, x, y):
    if not (x.shape == y.shape and np.array_equal(x, y, equal_nan=x.dtype.kind == 'f')):
        bad.append((n, 'differs at', int((x != y).sum()) if x.shape == y.shape else (x.shape, y.shape)))


z = lambda s: (np.load(a + s, allow_pickle=True), np.load(b + s, allow_pickle=True))
for i in range(K):
    for k in ('gen', 'st', 'prompt_ids', 'seed'):
        if A[i][k] != B[i][k]:
            bad.append((k, 'row', i))
for s in ('.sx.npz', '.sxe.npz'):
    u, v = z(s)
    for x in A[:K]:
        eq((s, x['rid']), u[x['rid']], v[x['rid']])
p, q = z('.s159.npz')
h = p['hcrc']
assert h.ndim == 4 and h.shape[0] == 7, 'no crc: E300_CRC=1 is needed'
eq('codes, scales, queue by crc', h[:K], q['hcrc'][:K])
n = int((h[:K] != 0).sum())
if n <= K * 24 * 32 * 4:
    bad.append(('few states looked at', n))
for k in ('arr', 'err'):
    eq(k, p[k][:, :K], q[k][:, :K])
p, q = z('.j107.npz')
for k in ('ledger', 'pw'):
    eq(k, p[k][:K], q[k][:K])
steps = np.load(a + '.s317.npz')['steps']
same = steps[:, 0] == steps[:, 2]
got = dict(slots_only=int(same.sum()), slots_up=int((steps[:, 3] > steps[:, 1]).sum()), late=int((same & (steps[:, 4] > steps[:, 3])).sum()), to_0_1_3=[int((steps[:, 3] == s).sum()) for s in (0, 1, 3)])
if not (got['slots_only'] > 0 and got['slots_up'] > 0 and got['late'] > 0 and min(got['to_0_1_3']) > 0):
    bad.append(('the Q row did not take these steps', got))
s = np.load(a + '.s300.npz')
looked, moved, folded = s['probe'].tolist()
if not (looked > 0 and moved == 0 and folded > 0 and int(s['folds']) > 0):
    bad.append(('fill rows: looked, codes moved between folds, folded heads that moved, folds', looked, moved, folded, int(s['folds'])))
if not all(np.isfinite(np.array(x['st'], float)).all() for x in A):
    bad.append(('a record is not finite',))
w = np.load(a + '.sxe.npz')
kl = w['COL'].tolist().index('kl_pq')
m = {x['rid'].rsplit('_', 1)[1][len('s317e'):-2]: round(1e3 * float(w[x['rid']][:, kl].mean()), 3) for x in A}
if not all(np.isfinite(w[x['rid']]).all() for x in A):
    bad.append(('a law is not finite',))
print(f'[smoke317] rows E R X F G U: {sum(len(x["gen"]) for x in A[:K])} tokens, {n} head states by crc, step records, laws, bytes against the present path:', 'EQUAL' if not bad else 'see below')
print(f'[smoke317] Q row and fill rows: {got}; folds {int(s["folds"])}; heads looked at between folds {looked}, codes moved {moved}')
print('[smoke317] KL(exact || row), m nats a token, told only:', m)
for x in bad:
    print('[smoke317]', x)
print('smoke317', 'PASS' if not bad else 'FAIL')
sys.exit(bool(bad))
