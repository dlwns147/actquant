# A1 (registered PROJECT.md 11-18 18:0x): local per-family prices, leave-one-budget-out, on the top-5 pools.
import sys, glob, csv, json, numpy as np
exec(open('/home1/leesangjun/SJ/actquant/search/tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
m = sys.argv[1]; rg = np.random.default_rng(0)
S = glob.glob(f'save/awq_table/2611130100_{m}_{TAG}_top5')[0]; R = list(csv.DictReader(open(S + '/archs.csv')))
LP = {}
for f in glob.glob(f'save/awq_table/2611130200_logitP/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): LP[x['id']] = float(np.mean(np.log(np.clip(x['J'], 1e-6, None))))
if not m.startswith('Qwen'):
    sys.path.insert(0, '/home1/leesangjun/SJ/actquant/twin'); import io, contextlib
    with contextlib.redirect_stdout(io.StringIO()): import _metric_common as MC
JP = {}
for f in glob.glob(f'save/awq_table/2611180800_jpreT5/{m}/shard*.jsonl'):
    for x in map(json.loads, open(f)): JP[x['id']] = float(np.log(np.mean(x['jpre'])))
def feats(a, mem):
    w = a['q']['w']; L = len(w['mlp.up_proj']); th = [range(0, L // 3), range(L // 3, 2 * L // 3), range(2 * L // 3, L)]
    att = np.mean([w[k] for k in w if 'self_attn' in k], 0); mlp = np.mean([w[k] for k in w if 'mlp' in k], 0)
    f = [att[list(t)].mean() for t in th] + [mlp[list(t)].mean() for t in th]
    f += [np.mean([x[0] for x in a['q']['k']]), np.mean([x[0] for x in a['q']['v']]), np.mean(a['p']['k']), np.mean(a['p']['v']), mem]
    return f
C = []
for r in R:
    rid = 'top5:' + r['who']; a = json.loads(r['arch_json'])
    j = LP.get(rid)
    if j is None and not m.startswith('Qwen'):
        alt = MC.K2I.get(MC.key(a)); j = LP.get(alt)
    if j is None or rid not in JP: continue
    X = load(S, H, L, int(r['idx']))
    if not all(t in X for ts in FAM.values() for t in ts): continue
    C.append(dict(b=r['budget'], who=r['who'], knap='knap' in r['who'], x=np.array(feats(a, float(r['memory_gib'])) + [j, JP[rid]]), X=X, J=j))
print(m, len(C), 'configs with all readings and 8-family rows')
FN = ['attnE', 'attnM', 'attnL', 'mlpE', 'mlpM', 'mlpL', 'K', 'V', 'Kp', 'Vp', 'mem', 'lnJ', 'lnJPRE']
P = []
for b in sorted({c['b'] for c in C}, key=float):
    cs = [c for c in C if c['b'] == b]
    for i in range(len(cs)):
        for k in range(i + 1, len(cs)):
            a, c = cs[i], cs[k]; Pd = per(a['X'], c['X'])
            for f, Pp in Pd.items():
                d = np.mean([p.mean() for p in Pp]); bs = [np.mean([p[rg.integers(len(p), size=len(p))].mean() for p in Pp]) for _ in range(500)]
                lo, hi = np.percentile(bs, [2.5, 97.5])
                P.append(dict(b=b, f=f, d=d, clear=(lo > 0 or hi < 0), dx=a['x'] - c['x'], dJ=a['J'] - c['J'], kn=a['knap'] != c['knap'], ours=(not a['knap'] and not c['knap'])))
DX = np.array([p['dx'] for p in P]); sd = DX.std(0) + 1e-9
def ridge(Xs, y, lam):
    return np.linalg.solve(Xs.T @ Xs + lam * np.eye(Xs.shape[1]), Xs.T @ y)
B = sorted({p['b'] for p in P}, key=float); FAMS = list(FAM)
pred = np.zeros(len(P)); W = {}
for f in FAMS:
    idx_f = [i for i, p in enumerate(P) if p['f'] == f]
    for b in B:
        tr = [i for i in idx_f if P[i]['b'] != b]; te = [i for i in idx_f if P[i]['b'] == b]
        if not te or len(tr) < 10: continue
        Xtr = DX[tr] / sd; ytr = np.array([P[i]['d'] for i in tr])
        best = None
        for lam in [0.1, 1, 10, 100, 1000]:   # inner leave-one-budget-out on the training budgets
            err = 0
            for b2 in {P[i]['b'] for i in tr}:
                t2 = [k for k, i in enumerate(tr) if P[i]['b'] != b2]; v2 = [k for k, i in enumerate(tr) if P[i]['b'] == b2]
                wv = ridge(Xtr[t2], ytr[t2], lam); err += ((Xtr[v2] @ wv - ytr[v2]) ** 2).sum()
            if best is None or err < best[0]: best = (err, lam)
        w = ridge(Xtr, ytr, best[1]); pred[te] = (DX[te] / sd) @ w; W.setdefault(f, []).append(w)
cl = [i for i, p in enumerate(P) if p['clear']]
okA = np.array([0.5 if pred[i] == 0 else float((pred[i] > 0) == (P[i]['d'] > 0)) for i in cl])
okJ = np.array([0.5 if P[i]['dJ'] == 0 else float((P[i]['dJ'] < 0) == (P[i]['d'] > 0)) for i in cl])
Bc = np.array([P[i]['b'] for i in cl]); KN = np.array([P[i]['kn'] for i in cl]); OU = np.array([P[i]['ours'] for i in cl]); FF = np.array([P[i]['f'] for i in cl])
def boot(mask=None, n=2000):
    o = []
    for _ in range(n):
        ix = np.concatenate([rg.choice(np.where(Bc == b)[0], size=(Bc == b).sum()) for b in np.unique(Bc)])
        if mask is not None: ix = ix[mask[ix]]
        o.append(okA[ix].mean() - okJ[ix].mean())
    return np.percentile(o, [2.5, 97.5])
ci = boot(); harm = [f for f in FAMS if (FF == f).any() and okJ[FF == f].mean() >= .75 and okA[FF == f].mean() < okJ[FF == f].mean() - .10]
cio = boot(OU)
print(f'clear pair-families {len(cl)}: share J {okJ.mean():.3f}  A1 {okA.mean():.3f}  A1-J [{ci[0]:+.3f}, {ci[1]:+.3f}] harmed {harm}')
print(f'  knapsack-vs-ours n {KN.sum()}: J {okJ[KN].mean():.3f} A1 {okA[KN].mean():.3f} | within-ours n {OU.sum()}: J {okJ[OU].mean():.3f} A1 {okA[OU].mean():.3f} [{cio[0]:+.3f}, {cio[1]:+.3f}]')
for f in FAMS:
    s = FF == f
    if s.any():
        wm = np.mean(W.get(f, [np.zeros(len(FN))]), 0); top = np.argsort(-abs(wm))[:3]
        print(f'  {f:14s} n {s.sum():3d} J {okJ[s].mean():.2f} A1 {okA[s].mean():.2f} | main features ' + ', '.join(f'{FN[t]} {wm[t]:+.2f}' for t in top))
print('VERDICT', 'PASS' if (ci[0] > 0 and not harm and okA[OU].mean() >= okJ[OU].mean()) else 'FAIL', '(this model)')
