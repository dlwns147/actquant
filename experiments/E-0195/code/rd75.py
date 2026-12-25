"""E-0573 step 2 (185 MB): right / not ended, 128 math questions x 2 seeds. Texts finished before the cut = the recorded 4-bit text in all branch arms. usage: rd75.py OUT TOK [FR]"""
import json, sys, glob, re, numpy as np
from tokenizers import Tokenizer
here = __file__.rsplit('/', 1)[0]; src = open(here + '/t3.py').read(); exec(src[src.index('sq = lambda'):src.index('for k in (2, 3, 16):')])
s73 = open(here + '/rd73.py').read(); exec(s73[s73.index('fr = lambda'):s73.index('O = sys.argv[1];')])
O = sys.argv[1]; T = Tokenizer.from_file(sys.argv[2]); TE = 248069; C = 32768; BL = {'mt63_138', 'mt63_226'}; Z = {}; GEN = {}; BR = set()
def sc(m, g): g = g[:C]; e = g.index(TE) if TE in g else None; return (100. * bool(right(m, T.decode(g[e + 1:]))) if e is not None else 0., 100. * (e is None), len(g))
for a, s, p in (('REC', 1, 'kn_c?'), ('REC', 2, 'kk_e?'), ('KV2', 1, 'kn_1?'), ('KV2', 2, 'kn_3?'), ('S', 0, 'dy_es?')):
    for f in sorted(glob.glob(f'{O}/{p}.jsonl')):
        for r in map(json.loads, open(f)):
            m = r['meta']; k = (a, s or m['seed_no'], m['unit'])
            if m['task'] != 'math5' or m['unit'] in BL: continue
            assert k not in Z, k; Z[k] = sc(m, r['gen'])
            if a == 'REC': GEN[k[1:]] = r['gen'][:C]
for f in sorted(glob.glob(f'{O}/dy_e[0-9][0-9].jsonl')):
    for r in map(json.loads, open(f)): m = r['meta']; k = (m['arm'][1], m['seed_no'], m['unit']); assert k not in Z, k; Z[k] = sc(m, GEN[k[1:]][:m['cut']] + r['gen']); BR.add(k[1:])
A = ('REC', 'Z', 'U', 'M', 'Q', 'W', 'S', 'KV2'); U = sorted({k[1] for k in GEN})
nS = sum(k[0] == 'S' for k in Z)
if nS < 256: print('STATIC ARM NOT COMPLETE, left out:', nS); A = tuple(a for a in A if a != 'S'); Z = {k: v for k, v in Z.items() if k[0] != 'S'}
for a in 'ZUMQW': Z.update({(a, *k): Z[('REC', *k)] for k in GEN if k not in BR})
print('branched', len(BR), {a: sum(k[0] == a for k in Z) for a in A}); assert len(U) == 128 and len(Z) == 256 * len(A); ix = np.random.default_rng(0).integers(0, 128, (4000, 128))
X = {a: np.array([[Z[a, s, u] for s in (1, 2)] for u in U]) for a in A}; ci = lambda v: f'{v.mean():+.1f} [{np.percentile(v[ix].mean(1), 2.5):+.1f}, {np.percentile(v[ix].mean(1), 97.5):+.1f}]'
for a in A: print(f'{a:4s} right {X[a][..., 0].mean():.1f} not ended {X[a][..., 1].mean():.1f} | by seed right', X[a][..., 0].mean(0).round(1).tolist())
for n, a, b in (('CHECK Z - recorded', 'Z', 'REC'), ('DYNAMIC M - S', 'M', 'S'), ('recorded - S', 'REC', 'S'), ('ALLOC M - U', 'M', 'U'), ('ALLOC W - U', 'W', 'U'), ('REPAIR M - Q', 'M', 'Q'), ('LEFT Z - U', 'Z', 'U'), ('LEFT Z - M', 'Z', 'M'), ('LEFT Z - Q', 'Z', 'Q'), ('S - 2 bit from start', 'S', 'KV2'), ('U - 2 bit from start', 'U', 'KV2')):
    if a not in A or b not in A: continue
    d = (X[a] - X[b]).mean(1); print(f'{n:22s} right {ci(d[:, 0])} | not ended {ci(d[:, 1])}')
for a, r in (('U', 'KV2'), ('M', 'S'), ('U', 'S')):      # amendment 2: each side against its own 4-bit reference, free of the restart
    if r in A: d = (X[a] - X['Z'] + X['REC'] - X[r]).mean(1); print(f'DYNAMIC ({a} - Z) + (REC - {r})'.ljust(32), f'right {ci(d[:, 0])} | not ended {ci(d[:, 1])}')
print('END')
