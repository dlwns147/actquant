"""tok191.py: EXPLORATORY, after the swap verdict. On every swap path both plans' log p of the written token and entropy are saved. Where and on which tokens do r_H and r_D differ? CPU container"""
import json, re, numpy as np, collections
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); M = '/SSD/actquant_rloop/E-0191/out/mix/'; W = {}
CUE = re.compile(r'^\s*(wait|but|however|alternatively|hmm|actually|let|maybe|perhaps|or|check|double|re)$', re.I); CON = re.compile(r'^\s*(so|therefore|thus|hence|final|answer|yes|ok|okay|done|correct)$', re.I)
dec = {}; cl = {}
def cls(i, prev):
    if i not in dec: dec[i] = T.decode([i])
    s = dec[i]
    if CUE.match(s): return 'recheck_cue'
    if CON.match(s): return 'conclude_cue'
    if '\n' in s: return 'newline'
    if re.fullmatch(r'\s*\d+', s): return 'digit'
    if re.fullmatch(r'\s*[A-Za-z]+', s): return 'word'
    return 'symbol'
A = collections.defaultdict(lambda: np.zeros(4)); TK = {c: collections.defaultdict(lambda: np.zeros(2)) for c in ('hH_rD', 'hD_rH')}; B = collections.defaultdict(lambda: np.zeros(5)); CO = []; ST = collections.defaultdict(lambda: np.zeros(3))
for k in (0, 1):
    for g in range(4):
        z = {s: np.load(f'{M}m{k}_{g}.{s}.npz') for s in 'AB'}; off = z['A']['off']; q = {s: {n: z[s][n].astype(np.float64) for n in ('lp', 'ent')} for s in 'AB'}; F = z['A']['flags']
        for r, x in enumerate(map(json.loads, open(f'{M}m{k}_{g}.jsonl'))):
            a, b = off[r], off[r + 1]; m = (F[a:b] & 4) == 0; n = int(m.sum()); c = x['meta']['arm']; d = (q['B']['lp'] - q['A']['lp'])[a:b][m]; e = (q['B']['ent'] - q['A']['ent'])[a:b][m]; eA = q['A']['ent'][a:b][m]; G = x['gen'][:n]; d = np.clip(d, -20, 20)
            for t, (i, u, v) in enumerate(zip(G, d, e)):
                w = cls(i, None); A[c, w] += (1, u, v, abs(u) > .5); TK[c][i] += (1, u)
                start = t > 0 and '\n' in (dec.get(G[t - 1]) or ''); ST[c, start] += (1, u, v)
            for lo, hi in ((0, 1024), (1024, 4096), (4096, 8192), (8192, 16384)): s = slice(lo, min(hi, n)); B[c, lo] += (max(0, min(hi, n) - lo), d[s].sum(), e[s].sum(), eA[s].sum(), 0)
            s = np.sort(d if c == 'hH_rD' else -d)[::-1]; CO.append((c, n, s.sum(), s[:max(1, n // 100)].sum()))
print('lpD - lpH of the written token (nats), entropy D - H; share of tokens |diff| > .5')
for kk, v in sorted(A.items()): print(kk, 'n %d share %.3f' % (v[0], v[0] / sum(u[0] for q, u in A.items() if q[0] == kk[0])), 'lpD-lpH/1000 tok of path %.2f' % (1e3 * v[1] / sum(u[0] for q, u in A.items() if q[0] == kk[0])), 'mean %.4f ent %.4f big %.3f' % tuple(v[1:] / v[0]))
print('by position'); [print(kk, int(v[0]), 'lp %.4f entD-entH %.4f entH %.4f' % tuple(v[1:4] / v[0])) for kk, v in sorted(B.items())]
print('sentence/line start'); [print(kk, int(v[0]), v[1:] / v[0]) for kk, v in sorted(ST.items())]
for c, D in TK.items():
    N = sum(v[0] for v in D.values()); L = sorted(D.items(), key=lambda t: t[1][1]); print(c, 'tokens H prefers most:', [(dec[i], int(v[0]), round(v[1] / v[0], 2)) for i, v in L[:22]]); print(c, 'tokens D prefers most:', [(dec[i], int(v[0]), round(v[1] / v[0], 2)) for i, v in L[::-1][:22]])
R = {c: collections.Counter() for c in TK}; NN = {c: sum(v[0] for v in D.values()) for c, D in TK.items()}
O = sorted(((TK['hH_rD'][i][0] / NN['hH_rD'] * 1e4 - TK['hD_rH'][i][0] / NN['hD_rH'] * 1e4, dec[i]) for i in set(TK['hH_rD']) | set(TK['hD_rH']) if i in dec)); print('written more by r_H (per 10,000)', [(t, round(v, 1)) for v, t in O[:25]]); print('written more by r_D', [(t, round(v, 1)) for v, t in O[::-1][:25]])
