"""E-0195, partner p3: dynamic arms against the STRONGER static 2-bit codes on record (qtopics E-0572), same 128 math questions x 2 seeds. usage: rd195s.py QTOPICS_OUT OUT TOK [FR]
KV2 KVarN; KT its constant value offset of the last attention layer removed; KS one random sign pattern a question; KF a pattern a block. Checked first: same prompt, seed, cap and sampling meta as the 4-bit record."""
import os
here = os.path.dirname(os.path.abspath(__file__)); src = open(here + '/rd195.py').read(); exec(src[src.index('import json'):src.index("print('\\n== step 1')")])
META = {}
def norm(r): m = r['meta']; return (r.get('seed'), m['gold'], m['task'])
for s, p in ((1, 'kn_c?'), (2, 'kk_e?')):
    for r in rows(O, p):
        if r['meta']['unit'] not in BL and r['meta']['task'] == 'math5': META[s, r['meta']['unit']] = norm(r)
import glob as _g
SP = {}      # specs: prompt, seed, cap by (seed no, unit)
S0 = sys.argv[5] if len(sys.argv) > 5 else '/login2-data/leesangjun/SJ/qtopics/qtopics/experiments/E-0572/specs'
def spec(p): return {r['meta']['unit']: r for f in sorted(_g.glob(f'{S0}/{p}.json')) for r in json.load(open(f))['rows'] if r['meta']['task'] == 'math5' and r['meta']['unit'] not in BL}
pk = lambda r: json.dumps({k: v for k, v in r.items() if k not in ('meta', 'rid', 'arm', 'id')}, sort_keys=True)
R0 = {1: spec('kn_c?'), 2: spec('kk_e?')}
ST = dict(KV2=('kn_1?', 'kn_3?'), KT=('kn_5?', 'kn_6?'), KS=('ke_2?', 'ke_3?'), KF=('kf_2?', 'kf_3?'))
for a, ps in ST.items():
    for s, p in enumerate(ps, 1):
        q = spec(p); assert set(q) == set(R0[s]) and len(q) == 128, (a, s, len(q)); bad = [u for u in q if pk(q[u]) != pk(R0[s][u])]
        print(f'{a} seed {s}: spec rows equal to the 4-bit record in everything but meta: {128 - len(bad)} of 128', [k for k in q[bad[0]] if k != 'meta' and q[bad[0]][k] != R0[s][bad[0]].get(k)] if bad else '')
        if a == 'KV2': continue
        for r in rows(O, p):
            m = r['meta']
            if m['task'] == 'math5' and m['unit'] not in BL: add((a, s, m['unit']), sc(m, r['gen']))
    X[a] = np.array([[Z[a, s, u] for s in (1, 2)] for u in U])
W = [(r['meta'], r['gen']) for r in rows(D, 'wf17_?')]
if len(W) == 256:
    for m, g in W: add(('A17F', m['seed_no'], m['unit']), sc(m, g))
    X['A17F'] = np.array([[Z['A17F', s, u] for s in (1, 2)] for u in U])
else: print('A17F not complete:', len(W))
W = [(r['meta'], r['gen']) for r in rows(D, 'wsf_?') if r['meta']['unit'] not in BL]
if len(W) == 256:
    for m, g in W: add(('SF', m['seed_no'], m['unit']), sc(m, g))
    X['SF'] = np.array([[Z['SF', s, u] for s in (1, 2)] for u in U])
else: print('SF not complete:', len(W))
print('\n== static 2-bit codes'); [print(f'{a:6s} right {X[a][..., 0].mean():5.1f}  not ended {X[a][..., 1].mean():5.1f}') for a in ST]
def both(a, b):      # right among pairs where both ended, bootstrap over questions
    A, B = X[a], X[b]; w = (A[..., 1] == 0) & (B[..., 1] == 0); d = ((A[..., 0] - B[..., 0]) * w).sum(1); n = w.sum(1); v = d[ix].sum(1) / n[ix].sum(1); return f'{d.sum() / n.sum():+.1f} [{np.percentile(v, 2.5):+.1f}, {np.percentile(v, 97.5):+.1f}] n={n.sum()}'
for a in ('P185', 'U185', 'P159', 'U159', 'A17', 'A17F', 'A8', 'REC'):
    for b in ST:
        if a in X: show(f'{a} - {b}', lambda x, y: x - y, a, b); print(f'{"":10s}both ended: right {both(a, b)}')
        elif b == 'KV2': print(a, 'not complete')
show('CODE at the late switch A17F - A17', lambda x, y: x - y, 'A17F', 'A17'); show('INTERACTION (A17F - KF) - (A17 - KV2)', lambda a, b, c, d: a - b - c + d, 'A17F', 'KF', 'A17', 'KV2')
for a, b in (('SF', 'S'), ('P185', 'SF'), ('U185', 'SF'), ('SF', 'KF'), ('REC', 'SF')): show(f'{a} - {b}', lambda x, y: x - y, a, b)
print('END')
