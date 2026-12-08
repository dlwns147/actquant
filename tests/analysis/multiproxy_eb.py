# 11-30 (+ 17:2x minimax Phi = max_k z_k, registered PROJECT.md) EMPIRICAL-BAYES MULTI-PROXY OBJECTIVE (registered PROJECT.md 11-30 17:0x). Loadings of the verdict macro on 5 error-direction proxies
# estimated on CALIBRATION pairs (MAD testbed, RULER 16K + LBE, both models) by ridge regression; judged on the verdict arm configs.
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from scipy.stats import binomtest
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'; PX = ['lnJ', 'lnAOE', 'lnMOE', 'KVR', 'TSF']
def proxies(m, which):
    A = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/aoe/{m}_{which}.jsonl'))}
    K = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/kvr/{m}_{which}.jsonl'))}
    S = {(x['dir'], str(x['idx'])): x for x in map(json.loads, open(f'save/taskstate/{m}_{which}.jsonl'))}
    return {k: np.array([np.log(A[k]['J']), np.log(A[k]['AOE']), np.log(A[k]['MOE']), K[k]['KVR'], S[k]['TSF']]) for k in A if k in K and k in S}
Xp, Yp, SD, MU = [], [], {}, {}
for m in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'):
    os.environ['M'] = m; src = open('tests/analysis/mad_read.py').read(); g = {}
    exec(src[src.index('import os'):src.index('X = {}')], g)
    P = proxies(m, 'mad'); Z = np.array(list(P.values())); SD[m] = Z.std(0); MU[m] = Z.mean(0); DS = json.load(open(g['D'] + '/design.json')); n = 0
    for e in DS:
        kh, kl = (g['D'], str(e['hi'])), (g['D'], str(e['lo']))
        if kh not in P or kl not in P: continue
        Ih, Il = g['items'](e['hi']), g['items'](e['lo'])
        if Ih is None or Il is None: continue
        (Rh, Lh), (Rl, Ll) = Ih, Il; com = lambda a_, b_: {t: set(a_[t]) & set(b_[t]) for t in a_}
        cR, cL = com(Rh, Rl), com(Lh, Ll); Rh, Rl = ({t: {k: v[t][k] for k in cR[t]} for t in v} for v in (Rh, Rl)); Lh, Ll = ({t: {k: v[t][k] for k in cL[t]} for t in v} for v in (Lh, Ll))
        Yp.append((g['fams'](Rh, Lh) - g['fams'](Rl, Ll)).mean()); Xp.append((P[kh] - P[kl]) / SD[m]); n += 1
    print(f'{m}: {len(P)} MAD configs with all proxies, {n} pairs')
X, Y = np.array(Xp), np.array(Yp)
print(f'calibration pairs {len(Y)}; single-proxy sign agreement with the calibration macro (lower proxy = better): ' + ' '.join(f'{p} {np.mean((X[:, j] < 0) == (Y > 0)):.2f}' for j, p in enumerate(PX)))
ridge = lambda X_, Y_, l: np.linalg.solve(X_.T @ X_ + l * np.eye(X_.shape[1]), X_.T @ Y_)
best = None
for l in (0.1, 0.3, 1, 3, 10, 30, 100):
    pr = np.array([X[i] @ ridge(np.delete(X, i, 0), np.delete(Y, i), l) for i in range(len(Y))]); sse = ((pr - Y) ** 2).sum(); ag = np.mean(np.sign(pr) == np.sign(Y))
    print(f'  lambda {l:5}: LOO SSE {sse:8.2f} (zero-model {(Y ** 2).sum():.2f}), LOO sign agreement {ag:.2f}')
    if best is None or sse < best[0]: best = (sse, l)
w = ridge(X, Y, best[1]); print(f'chosen lambda {best[1]}; loadings (macro per +1 sd of proxy): ' + ' '.join(f'{p} {x:+.3f}' for p, x in zip(PX, w)))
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
F = list(g['FAM']); mac = np.array([p['dF'].mean() for p in ALL]); D = np.array([p['dF'] for p in ALL]); big = np.abs(mac) > 0.5
print(f'verdict: {len(ALL)} arm-vs-s0le configs, {big.sum()} with |macro| > 0.5')
scores = {p: (lambda q, j=j: q['dz'][j]) for j, p in enumerate(PX)}; scores['S'] = lambda q: -(q['dz'] @ w); scores['MAX5'] = lambda q: q['z1'].max() - q['z0'].max(); scores['MAXJA'] = lambda q: q['z1'][:2].max() - q['z0'][:2].max()
for nm, f in scores.items():
    v = np.array([f(q) for q in ALL]); ok = (v[big] < 0) == (mac[big] > 0)
    per = ' '.join(f'{F[i]} {np.mean((v[np.abs(D[:, i]) > 0.5] < 0) == (D[np.abs(D[:, i]) > 0.5, i] > 0)):.2f}' for i in range(len(F)))
    pm = ' '.join(f"{mo[:5]} {np.mean([((v[n] < 0) == (mac[n] > 0)) for n, q in enumerate(ALL) if big[n] and q['m'] == mo]):.2f}" for mo in ('Qwen3-8B', 'Llama-3.1-8B-Instruct'))
    print(f'  {nm:5s}: macro {ok.sum()} / {ok.size} = {ok.mean():.2f} (p {binomtest(int(ok.sum()), int(ok.size)).pvalue:.3f}) | {pm} | {per}')
print('  knapsack cells (S, lower = knapsack better): ' + ' '.join(f"{q['m'][:1]}b{q['b']} {mac[n]:+.2f}/{-(q['dz'] @ w):+.2f}" for n, q in enumerate(ALL) if q['arm'] == 'knapsack'))
# ---- 11-30 19:0x: 4-proxy dominance (AOE, MOE, KVR, TSF) on the CALIBRATION J-tied MAD pairs (X, Y above) ----
for nm, idx in (('AOE+MOE+KVR+TSF', [1, 2, 3, 4]), ('AOE+TSF', [1, 4])):
    better = (X[:, idx] < 0).all(1); worse = (X[:, idx] > 0).all(1); dec = better | worse; ok = (better & (Y > 0)) | (worse & (Y < 0))
    print(f'  calibration dominance {nm:16s}: decided {dec.sum()} / {len(Y)} | agreement {ok[dec].sum()} / {dec.sum()} = {ok[dec].mean() if dec.any() else float("nan"):.2f} | |dY| > 0.5 decided: {ok[dec & (np.abs(Y) > 0.5)].mean() if (dec & (np.abs(Y) > 0.5)).any() else float("nan"):.2f} ({(dec & (np.abs(Y) > 0.5)).sum()})')
