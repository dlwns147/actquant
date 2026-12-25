"""E-0573 step 1: right / not ended, 128 math questions x 2 seeds, and by length of the uncompressed text. usage: rd73.py OUT TOK"""
import json, sys, glob, re, numpy as np
from tokenizers import Tokenizer
here = __file__.rsplit('/', 1)[0]; src = open(here + '/t3.py').read(); exec(src[src.index('sq = lambda'):src.index('for k in (2, 3, 16):')])

fr = lambda b: re.sub(r'\\frac\{([^{}]*)\}\{([^{}]*)\}', r'\1/\2', re.sub(r'\\frac(\d)(\d)', r'\\frac{\1}{\2}', sq(b)))      # fraction forms made equal (partner p4)
if 'FR' in sys.argv:
    right = lambda m, t: (lambda b: float(fr(b) == fr(m['gold'])) if b else 0.)(boxed(t))
    print('FRACTION FORMS NORMALISED')
O = sys.argv[1]; T = Tokenizer.from_file(sys.argv[2]); TE = 248069; C = 32768; BL = {'mt63_138', 'mt63_226'}; Z = {}
def add(a, s, f):
    for r in map(json.loads, open(f)):
        m = r['meta']
        if m['task'] != 'math5' or m['unit'] in BL: continue
        g = r['gen'][:C]; e = g.index(TE) if TE in g else None; assert (a, s, m['unit']) not in Z, (a, s, f); Z[a, s, m['unit']] = (100. * bool(right(m, T.decode(g[e + 1:]))) if e is not None else 0., 100. * (e is None), C if e is None else e)
P = {('S2', 1): ['kn_1?'], ('S2', 2): ['kn_3?'], ('KT', 1): ['kn_5?'], ('KT', 2): ['kn_6?'], ('BF', 1): ['pf_*_n16'], ('BF', 2): ['bf_e?'], ('ZR', 1): ['kn_c?'], ('ZR', 2): ['kk_e?']}
for (a, s), ps in P.items(): [add(a, s, f) for p in ps for f in sorted(glob.glob(f'{O}/{p}.jsonl'))]
GEN = {(s, r['meta']['unit']): r['gen'] for s, p in ((1, 'kn_c?'), (2, 'kk_e?')) for f in glob.glob(f'{O}/{p}.jsonl') for r in map(json.loads, open(f))}
N = dict(BZ='Z4', BO='OLD', BY='YNG', BP='PLN', BN='RND', BK='KEY'); BR = set()      # branch rows: cut tokens + new ones; texts ended before the cut = the recorded text in all four arms
for f in sorted(glob.glob(f'{O}/dy_b*.jsonl') + glob.glob(f'{O}/dy_n?.jsonl') + glob.glob(f'{O}/dy_k?.jsonl')):
    for r in map(json.loads, open(f)):
        m = r['meta']; g = r['gen'][:C - m['cut']]; pre = GEN[m['seed_no'], m['unit']][m['end0'] + 1:m['cut']] if 'end0' in m else None; e = g.index(TE) if TE in g else None; k = (N[m['arm']], m['seed_no'], m['unit']); assert k not in Z; BR.add(k[1:]); Z[k] = (100. * bool(right(m, T.decode(pre + g))), 0., m['end0']) if pre is not None else (100. * bool(right(m, T.decode(g[e + 1:]))) if e is not None else 0., 100. * (e is None), C if e is None else m['cut'] + e)      # end0: thinking had ended before the cut, the answer goes on
for a in N.values():
    for (b, s, u), v in list(Z.items()):
        if b == 'ZR' and (s, u) not in BR: Z[a, s, u] = v
print('branched texts', len(BR))
U = sorted({k[2] for k in Z}); A = ('BF', 'ZR', 'Z4', 'OLD', 'YNG', 'PLN', 'RND', 'KEY', 'KT', 'S2'); print({a: sum(k[0] == a for k in Z) for a in A}); assert len(U) == 128 and len(Z) == 256 * 10; ix = np.random.default_rng(0).integers(0, 128, (4000, 128))
X = {a: np.array([[Z[a, s, u] for s in (1, 2)] for u in U]) for a in A}; ci = lambda v: f'{v.mean():+.1f} [{np.percentile(v[ix].mean(1), 2.5):+.1f}, {np.percentile(v[ix].mean(1), 97.5):+.1f}]'
for a in A: print(f'{a:4s} right {X[a][..., 0].mean():.1f} not ended {X[a][..., 1].mean():.1f} thinking {X[a][..., 2].mean():.0f} | by seed right', X[a][..., 0].mean(0).round(1).tolist(), '| ended by 18K, 23.4K, 32.8K:', [round(100 * (X[a][..., 2] < t).mean(), 1) for t in (18000, 23400, C)])
for n, a, b in (('CHECK Z4 - recorded', 'Z4', 'ZR'), ('LEFT Z4 - PLN', 'Z4', 'PLN'), ('HEADROOM Z4 - S2', 'Z4', 'S2'), ('TAKEN OLD - S2', 'OLD', 'S2'), ('LEFT Z4 - OLD', 'Z4', 'OLD'), ('OLD - YNG', 'OLD', 'YNG'), ('OLD - PLN', 'OLD', 'PLN'), ('PLN - RND', 'PLN', 'RND'), ('RND - OLD', 'RND', 'OLD'), ('Z4 - RND', 'Z4', 'RND'), ('PLN - KEY', 'PLN', 'KEY'), ('KEY - OLD', 'KEY', 'OLD'), ('OLD - KT', 'OLD', 'KT'), ('BF - OLD', 'BF', 'OLD')): d = (X[a] - X[b]).mean(1); print(f'{n:18s} right {ci(d[:, 0])} | not ended {ci(d[:, 1])}')
print('END')
