# 11-30 PROXY-DOMINANCE TEST (registered PROJECT.md 11-30 18:5x): does an arm that dominates / is dominated by s0le on all proxies agree with the verdict?
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; PX = ['lnJ', 'lnAOE', 'lnMOE', 'KVR', 'TSF']
def proxies(m, which):
    A = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/aoe/{m}_{which}.jsonl'))}
    K = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/kvr/{m}_{which}.jsonl'))}
    S = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/taskstate/{m}_{which}.jsonl'))}
    return {k: np.array([np.log(A[k]['J']), np.log(A[k]['AOE']), np.log(A[k]['MOE']), K[k]['KVR'], S[k]['TSF']]) for k in A if k in K and k in S}
SD, MU = {}, {}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'): Z_ = np.array(list(proxies(m, 'mad').values())); SD[m] = Z_.std(0); MU[m] = Z_.mean(0)
# ---- verdict judge ----
ALL = []
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; vl = open('tests/analysis/verdict_len.py').read(); g = {}
    exec(vl[vl.index('import os'):vl.index('P = []')].replace("sys.modules.setdefault", "0 and sys.modules.setdefault"), g)
    P = proxies(m, 'verdict'); S0 = g['S0']
    for b in range(10):
        a0, _ = g['arch'](S0[0], b); I0 = g['items'](S0[0], b); k0 = (S0[0], str(b))
        if I0 is None or k0 not in P: continue
        for nm, (Dd, fi) in g['A'].items():
            if not os.path.exists(Dd + '/archs.csv'): continue
            a, r = g['arch'](Dd, fi(b))
            if a is None or g['key'](a) == g['key'](a0) or r.get('same_as_s0le') == 'True': continue
            I = g['items'](Dd, fi(b)); k1 = (Dd, str(fi(b)))
            if I is None or k1 not in P: continue
            dF = [float(np.mean([np.mean([I[t][k][0] - I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts])) for ts in g['FAM'].values()]
            ALL.append(dict(m=m, b=b, arm=nm, dF=np.array(dF), dz=(P[k1] - P[k0]) / SD[m], z1=(P[k1] - MU[m]) / SD[m], z0=(P[k0] - MU[m]) / SD[m]))
mac = np.array([p['dF'].mean() for p in ALL]); big = np.abs(mac) > 0.5
for nm, idx in (('all5', [0, 1, 2, 3, 4]), ('J+AOE+TSF', [0, 1, 4]), ('J+AOE', [0, 1])):
    dz = np.array([p['dz'][idx] for p in ALL]); better = (dz < 0).all(1); worse = (dz > 0).all(1); dec = better | worse
    ok = (better & (mac > 0)) | (worse & (mac < 0))
    print(f'  {nm:10s}: decided {dec.sum()} / {len(ALL)} ({dec[big].sum()} with |d| > 0.5) | agreement on decided |d| > 0.5: {ok[dec & big].sum()} / {(dec & big).sum()} = {ok[dec & big].mean() if (dec & big).any() else float("nan"):.2f} | on all decided: {ok[dec].mean() if dec.any() else float("nan"):.2f} | J on the same decided |d| > 0.5: {np.mean(((dz[:, 0] < 0) == (mac > 0))[dec & big]) if (dec & big).any() else float("nan"):.2f}')
    for n, p in enumerate(ALL):
        if dec[n] and p['arm'] == 'knapsack': print(f"      knapsack {p['m'][:5]} b{p['b']}: {'dominates' if better[n] else 'dominated'}, verdict {mac[n]:+.2f}")
# ---- 11-30 18:5x registered: dominance on the NON-J proxies within J-ties (|d ln J| <= 0.05) ----
tie = np.array([abs(p['dz'][0] * SD[p['m']][0]) <= 0.05 for p in ALL])
print(f'J-tied configs (|d ln J| <= 0.05): {tie.sum()} ({(tie & big).sum()} with |d| > 0.5)')
for nm, idx in (('AOE+MOE+KVR+TSF', [1, 2, 3, 4]), ('AOE+TSF', [1, 4]), ('AOE+MOE', [1, 2])):
    dz = np.array([p['dz'][idx] for p in ALL]); better = (dz < 0).all(1); worse = (dz > 0).all(1); dec = (better | worse) & tie
    ok = (better & (mac > 0)) | (worse & (mac < 0)); jj = (np.array([p['dz'][0] for p in ALL]) < 0) == (mac > 0)
    print(f'  {nm:16s}: decided {dec.sum()} ({(dec & big).sum()} with |d| > 0.5) | agreement {ok[dec & big].sum()} / {(dec & big).sum()} = {ok[dec & big].mean() if (dec & big).any() else float("nan"):.2f} | J on the same {jj[dec & big].mean() if (dec & big).any() else float("nan"):.2f}')
    for n, p in enumerate(ALL):
        if dec[n] and big[n]: print(f"      {p['m'][:5]} b{p['b']} {p['arm']:9s}: {'arm dominates' if better[n] else 'arm dominated'}, verdict {mac[n]:+.2f}, d ln J {p['dz'][0] * SD[p['m']][0]:+.3f}")
