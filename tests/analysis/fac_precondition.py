# 12-01 FAC PRECONDITION (registered PROJECT.md 12-01): does a task type's price transfer across DATASETS of that type?
# Verdict arm-vs-s0le configs; per multi-dataset family, leave-one-dataset-out sign agreement vs J and vs the split-half ceiling.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; rng = np.random.default_rng(0)
FT = ('ICL', 'RAG', 'Summ', 'Code'); TOT = {f: [0, 0, 0, 0, 0] for f in FT}; TM = {}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g)
    if m.startswith('Qwen'): g['A']['cpf'] = (f'save/awq_table/2611301900_{m}_{T}_cpfpick', lambda i: i)
    JV = {(x['dir'], str(x['idx'])): x['J'] for x in map(json.loads, open(f'save/aoe/{m}_verdict.jsonl'))}
    S0 = g['S0']; key = lambda a: json.dumps(a, sort_keys=True); TM[m] = [0, 0, 0, 0]; n = 0
    for b in range(10):
        a0, _ = g['arch'](S0[0], b); I0 = g['items'](S0[0], b); j0 = JV.get((S0[0], str(b)))
        if I0 is None: continue
        for nm, (D, fi) in g['A'].items():
            if not os.path.exists(D + '/archs.csv'): continue
            a, r = g['arch'](D, fi(b))
            if a is None or key(a) == key(a0) or r.get('same_as_s0le') == 'True': continue
            I = g['items'](D, fi(b))
            if I is None: continue
            j1 = JV.get((D, str(fi(b)))); n += 1
            dd = {t: np.array([I[t][k][0] - I0[t][k][0] for k in sorted(set(I[t]) & set(I0[t]))]) for t in I}
            for f in FT:
                ts = g['FAM'][f]
                for t in ts:
                    d = dd[t].mean()
                    if abs(d) <= 1: continue
                    pr = np.mean([dd[u].mean() for u in ts if u != t]); ok = np.sign(pr) == np.sign(d)
                    x = dd[t]; hs = [0.0]
                    jok = None if j0 is None or j1 is None else (np.sign(np.log(j0) - np.log(j1)) == np.sign(d))
                    TOT[f][0] += ok; TOT[f][1] += 1; TOT[f][2] += np.mean(hs)
                    TM[m][0] += ok; TM[m][1] += 1
                    if jok is not None: TOT[f][3] += jok; TOT[f][4] += 1; TM[m][2] += jok; TM[m][3] += 1
    print(f'{m}: {n} arm-vs-s0le configs')
W = sum(v[0] for v in TOT.values()); N = sum(v[1] for v in TOT.values()); JJ = sum(v[3] for v in TOT.values()); NJ = sum(v[4] for v in TOT.values())
for f, (o, c, h, j, cj) in TOT.items(): print(f'  {f:5s}: other-datasets-of-type {o} / {c} = {o / max(c, 1):.2f} | J {j} / {cj} = {j / max(cj, 1):.2f}')
print(f'  POOLED: within-type {W} / {N} = {W / N:.2f} (p {binomtest(int(W), int(N)).pvalue:.3f}) | J {JJ} / {NJ} = {JJ / NJ:.2f}')
for m, (o, c, j, cj) in TM.items(): print(f'  {m}: within-type {o / max(c, 1):.2f} (n {c}) | J {j / max(cj, 1):.2f} (n {cj})')
