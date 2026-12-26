"""E-0195 steps 1 and 2: right / not ended, 128 math questions x 2 seeds, readings of plan.md; only arms that are complete. usage: rd195.py QTOPICS_OUT OUT TOK [FR]"""
import json, sys, glob, re, os, numpy as np
from tokenizers import Tokenizer
here = os.path.dirname(os.path.abspath(__file__)); src = open(here + '/t3.py').read(); exec(src[src.index('sq = lambda'):src.index('for k in (2, 3, 16):')])
s73 = open(here + '/rd73.py').read(); exec(s73[s73.index('fr = lambda'):s73.index('O = sys.argv[1];')])      # FR: fractions normalised
O, D = sys.argv[1:3]; T = Tokenizer.from_file(sys.argv[3]); TE = 248069; C = 32768; BL = {'mt63_138', 'mt63_226'}; Z = {}; GEN = {}
rows = lambda d, p: (json.loads(l) for f in sorted(glob.glob(f'{d}/{p}.jsonl')) for l in open(f))
def sc(m, g): g = g[:C]; e = g.index(TE) if TE in g else None; return (100. * bool(right(m, T.decode(g[e + 1:]))) if e is not None else 0., 100. * (e is None))
def add(k, v): assert k not in Z, k; Z[k] = v
for a, s, p in (('REC', 1, 'kn_c?'), ('REC', 2, 'kk_e?'), ('KV2', 1, 'kn_1?'), ('KV2', 2, 'kn_3?'), ('S', 0, 'dy_es?')):
    for r in rows(O, p):
        m = r['meta']; k = (s or m['seed_no'], m['unit'])
        if m['task'] != 'math5' or m['unit'] in BL: continue
        add((a, *k), sc(m, r['gen']))
        if a == 'REC': GEN[k] = r['gen'][:C]
assert len(GEN) == 256
for p, pre in (('dy_e[0-9][0-9]', ''), ('dy_b[0-9][0-9]', 'b')):      # qtopics' branch arms: old restart
    for r in rows(O, p): m = r['meta']; k = (m['seed_no'], m['unit']); add(('old' + pre + m['arm'][1], *k), sc(m, GEN[k][:m['cut']] + r['gen']))
for p in ('a_[0-9][0-9]', 'z_?', 'p185_?', 'p159_?', 'u185_?', 'u159_?', 'w17_?', 'w8_?'):
    for r in rows(D, p):
        m = r['meta']; k = (m['seed_no'], m['unit']); g = r['gen']
        if m['arm'] in ('Z2', 'Z3'): g = GEN[k][:m['cut']] + g[m.get('skip', 0):]
        elif m['arm'][0] not in 'PA': assert g[:m['cut']] == GEN[k][:m['cut']], ('forced prefix differs', r['rid'])
        add((m['arm'], *k), sc(m, g))
U = sorted({k[1] for k in GEN}); want = lambda a: {k for k in GEN if len(GEN[k]) > 0}; ok = []; ix = np.random.default_rng(0).integers(0, 128, (4000, 128)); X = {}
need = dict(REC=256, S=256, KV2=256, P185=256, P159=256, A17=256, A8=256, U159=141, oldbZ=141, oldbO=141, oldbY=141, oldbP=141)
for a in sorted({k[0] for k in Z}):
    n = sum(k[0] == a for k in Z)
    if n != need.get(a, 126): print('NOT COMPLETE, left out:', a, n, 'of', need.get(a, 126)); continue
    X[a] = np.array([[Z.get((a, s, u), Z['REC', s, u]) for s in (1, 2)] for u in U])
ci = lambda v: f'{v.mean():+.1f} [{np.percentile(v[ix].mean(1), 2.5):+.1f}, {np.percentile(v[ix].mean(1), 97.5):+.1f}]'
for a in X: print(f'{a:6s} right {X[a][..., 0].mean():5.1f}  not ended {X[a][..., 1].mean():5.1f}')
def show(n, f, *arms):
    if not all(a in X for a in arms): print(f'{n}: waits for', [a for a in arms if a not in X]); return
    d = f(*(X[a] for a in arms)).mean(1); print(f'{n:58s} right {ci(d[:, 0])} | not ended {ci(d[:, 1])}')
print('\n== step 1')
show('1 BENEFIT mean(M1, M2) - S', lambda a, b, s: (a + b) / 2 - s, 'M1', 'M2', 'S'); show('  M1 - S (recorded seed both)', lambda a, s: a - s, 'M1', 'S')
show('2 LOSS mean(M1 - REC, M2 - R1)', lambda a, r, b, q: (a - r + b - q) / 2, 'M1', 'REC', 'M2', 'R1')
show('  M2 - R1 alone (same job, same draws)', lambda a, b: a - b, 'M2', 'R1')
show('3 RESTART Z2 - mean(R1, R2)', lambda z, a, b: z - (a + b) / 2, 'Z2', 'R1', 'R2'); show('  LUCK mean(R1, R2) - REC', lambda a, b, r: (a + b) / 2 - r, 'R1', 'R2', 'REC'); show('  old form: mean(old Z, Z3) - mean(R1, R2)', lambda z, y, a, b: (z + y - a - b) / 2, 'oldZ', 'Z3', 'R1', 'R2'); show('  PENALTY Z3 - Z2', lambda a, b: a - b, 'Z3', 'Z2')
show('4 CAUSE mean(X1, X2) - mean(R1, R2)', lambda a, b, c, d: (a + b - c - d) / 2, 'X1', 'X2', 'R1', 'R2'); show('  Z2 - mean(X1, X2)', lambda z, a, b: z - (a + b) / 2, 'Z2', 'X1', 'X2')
show('INTERACTION (old M - old Z) - mean(M1 - REC, M2 - R1)', lambda m, z, a, r, b, q: m - z - (a - r + b - q) / 2, 'oldM', 'oldZ', 'M1', 'REC', 'M2', 'R1')
print('\n== step 2')
for b in ('185', '159'): show(f'U{b} - P{b} by age against PM-KVQ whole', lambda u, p: u - p, 'U' + b, 'P' + b); show(f'  P{b} - recorded 4 bit', lambda a, r: a - r, 'P' + b, 'REC'); show(f'  U{b} - recorded 4 bit', lambda a, r: a - r, 'U' + b, 'REC')
show('P185 - S', lambda a, s: a - s, 'P185', 'S'); show('M1 - P185', lambda a, s: a - s, 'M1', 'P185'); show('U185 - S', lambda a, s: a - s, 'U185', 'S'); show('P159 - 2 bit from the start (KVarN)', lambda a, s: a - s, 'P159', 'KV2'); show('U159 - 2 bit from the start (KVarN)', lambda a, s: a - s, 'U159', 'KV2')
print('\n== step 3')
for n, a, b in (('CODE A17 - P159', 'A17', 'P159'), ('TIMING U159 - A17', 'U159', 'A17'), ('A17 - A8', 'A17', 'A8'), ('A8 - 2 bit from the start', 'A8', 'KV2'), ('A17 - 2 bit from the start', 'A17', 'KV2'), ('A17 - 4 bit', 'A17', 'REC')): show(n, lambda x, y: x - y, a, b)
print('END')
