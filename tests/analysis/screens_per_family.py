# 12-01 (user: never judge by the average alone): re-score this session's closed screens PER FAMILY on the arm-vs-s0le panel at the 4 probe
# budgets. For every (pair, family) with |d family| > 2 points: does the sign of d(score) (lower = better) agree with d(family)? Scores: J, AOE,
# TAIL95 (save/tail), C2 symbolic-opposing S (save/rule panel). Descriptive only; the registered closures stand.
import os, sys, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
A['cpf'] = (f'save/awq_table/2611301900_{m}_{TAG}_cpfpick', lambda i: i)
TL = {(x['dir'], int(x['idx'])): x for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
P = {}
for f in glob.glob('save/rule/Qwen3-8B_panel*.jsonl') + ['save/rule/Qwen3-8B_fresh.jsonl', 'save/rule/Qwen3-8B_fresh6.jsonl']:
    for x in map(json.loads, open(f)):
        if x['gen'] != 'symbolic' or x['L'] != 16384: continue
        t = x['tag']
        if t.startswith('path='): d, i = t[5:].rsplit('#', 1)
        else: w, i = t.split(':'); d = {'s0le': S0[0], 'finals': A['knapsack'][0]}[w]
        P.setdefault((d, int(i)), []).extend([r['S'] for r in x['recs'] if r['maj_acc'] == 0])
SC = {'J': lambda d, i: np.log(TL[(d, i)]['J']) if (d, i) in TL else None, 'AOE': lambda d, i: np.log(TL[(d, i)]['AOE']) if (d, i) in TL else None,
      'TAIL95': lambda d, i: np.log(TL[(d, i)]['TAIL95']) if (d, i) in TL else None, 'C2': lambda d, i: np.mean(P[(d, i)]) if (d, i) in P else None}
AG = {s: {f: [] for f in FAM} for s in SC}
for b in (0, 3, 4, 6):
    I0 = items(S0[0], b)
    for nm, (D, fi) in A.items():
        if not os.path.exists(D + '/archs.csv'): continue
        a, r = arch(D, fi(b)); a0, _ = arch(S0[0], b)
        if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
        I = items(D, fi(b))
        if I is None: continue
        for f, ts in FAM.items():
            dv = np.mean([np.mean([I[t][k][0] for k in set(I[t]) & set(I0[t])]) - np.mean([I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts])
            if abs(dv) <= 2: continue
            for s, fn in SC.items():
                x1, x0 = fn(D, fi(b)), fn(S0[0], b)
                if x1 is None or x0 is None: continue
                AG[s][f].append(float((x1 - x0 < 0) == (dv > 0)))
print('per-family sign agreement on arm-vs-s0le pairs with |d family| > 2 (n): ')
print(f'{"family":10s}' + ''.join(f'{s:>14s}' for s in SC))
for f in FAM: print(f'{f:10s}' + ''.join(f'{np.mean(AG[s][f]) if AG[s][f] else float("nan"):9.2f} ({len(AG[s][f]):2d})' for s in SC))
