# 11-30 J + AOE COMBINATION READ (registered PROJECT.md 11-30 16:43; built from kvr_read.py). Per-family agreement of J / AOE / C on the verdict arm configs vs s0le;
# C = z(ln J) + z(ln AOE), sd per model from that model's MAD testbed rows (calibration configs only).
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; ALL = []
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read()
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"))
    Jr, Kr = {}, {}
    f = f'save/aoe/{m}_verdict.jsonl'
    if os.path.exists(f): Kr = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f))}
    Jr = {k: x['J'] for k, x in Kr.items()}
    for b in range(10):
        a0, _ = arch(S0[0], b); I0 = items(S0[0], b)
        if I0 is None: continue
        for nm, (D, fi) in A.items():
            if not os.path.exists(D + '/archs.csv'): continue
            a, r = arch(D, fi(b))
            if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
            I = items(D, fi(b))
            if I is None: continue
            dF = {}
            for fm, ts in FAM.items():
                dt = []
                for t in ts:
                    c = set(I[t]) & set(I0[t]); dt.append(np.mean([I[t][k][0] - I0[t][k][0] for k in c]))
                dF[fm] = float(np.mean(dt))
            j1, j0 = Jr.get((D, str(fi(b)))), Jr.get((S0[0], str(b)))
            k1, k0 = Kr.get((D, str(fi(b)))), Kr.get((S0[0], str(b)))
            dk = None if k1 is None or k0 is None else {'AOE': float(np.log(k1['AOE']) - np.log(k0['AOE'])), 'MOE': float(np.log(k1['MOE']) - np.log(k0['MOE']))}
            ALL.append(dict(m=m, b=b, arm=nm, dF=dF, dJ=None if j1 is None or j0 is None else j1 - j0, dK=dk, lJ=None if j1 is None or j0 is None else float(np.log(j1) - np.log(j0))))
F = list(ALL[0]['dF']); mac = np.array([np.mean(list(p['dF'].values())) for p in ALL]); big = np.abs(mac) > 0.5; D = np.array([[p['dF'][f] for f in F] for p in ALL])
ST = {}
for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    Mr = [json.loads(l) for l in open(f'save/aoe/{mo}_mad.jsonl')]; ST[mo] = (np.log([r['J'] for r in Mr]).std(), np.log([r['AOE'] for r in Mr]).std(), len(Mr))
print(f'{len(ALL)} arm-vs-s0le configs; sd (ln J, ln AOE, n) from MAD rows:', {k: (round(v[0], 3), round(v[1], 3), v[2]) for k, v in ST.items()})
dC = lambda p: None if p['dK'] is None or p['lJ'] is None else p['lJ'] / ST[p['m']][0] + p['dK']['AOE'] / ST[p['m']][1]
for sc, get in (('lnJ', lambda p: p['lJ']), ('lnAOE', lambda p: None if p['dK'] is None else p['dK']['AOE']), ('lnMOE', lambda p: None if p['dK'] is None else p['dK']['MOE']), ('C', dC)):
    mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and get(p) is not None]
    per = []
    for i, f in enumerate(F):
        sel = [(get(p) < 0) == (D[n, i] > 0) for n, p in enumerate(ALL) if abs(D[n, i]) > 0.5 and get(p) is not None]; per.append(f'{f} {np.mean(sel):.2f}')
    print(f'  {sc:5s}: macro {sum(mm)} / {len(mm)} = {np.mean(mm):.2f} (p {binomtest(sum(mm), len(mm)).pvalue:.3f}) | ' + ' '.join(per))
    for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
        mm = [(get(p) < 0) == (mac[n] > 0) for n, p in enumerate(ALL) if big[n] and p['m'] == mo and get(p) is not None]
        print(f'      {mo:22s} macro {np.mean(mm):.2f} ({len(mm)})')
print('  knapsack cells (knapsack - s0le; lower score = knapsack better):')
for n, p in enumerate(ALL):
    if p['arm'] == 'knapsack' and p['dK'] is not None: print(f"    {p['m'][:5]} b{p['b']}: macro {mac[n]:+.2f} | dlnJ {p['lJ']:+.3f} dlnAOE {p['dK']['AOE']:+.3f} C {dC(p):+.2f}")
