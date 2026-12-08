# 12-02 R8 (user: 'is it impossible to use benchmark free metrics?'): is the between-config outcome variation at equal memory ONE-dimensional
# (one same-sign factor -> a scalar benchmark-free metric is possible in principle) or MULTI-dimensional with opposite-sign loadings (trades ->
# any scalar metric implies a task weighting)? Panel (40 configs, 4 budgets), 18 tasks, common items per budget; noise-corrected covariance
# Sigma = Cov_configs(task means) - diag(mean over configs of item variance / n); first-factor share of the positive spectrum; config bootstrap.
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json')); rng = np.random.default_rng(0)
TASKS = [t for ts in FAM.values() for t in ts]
def fac(M, NV):
    C = np.cov(M.T) - np.diag(NV); w, V = np.linalg.eigh(C); w = w[::-1]; V = V[:, ::-1]; pos = w[w > 0].sum()
    return (w[0] / pos if pos > 0 else np.nan), V[:, 0], pos
for b in (0, 3, 4, 6):
    arms = [(S0[0], b, 's0le')] + [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    It = [items(d, i) for d, i, _ in arms]
    common = {t: set.intersection(*[set(I[t]) for I in It]) for t in TASKS}
    X = {t: np.array([[I[t][k][0] for k in sorted(common[t])] for I in It]) for t in TASKS}   # configs x items, paired
    M = np.array([[X[t][a].mean() for t in TASKS] for a in range(len(It))])
    # PAIRED noise: item variance of each config's deviation from the per-item config mean (shared item difficulty removed), / n
    NV = np.array([np.mean([np.var(X[t][a] - X[t].mean(0), ddof=1) / X[t].shape[1] for a in range(len(It))]) for t in TASKS])
    share, v, pos = fac(M, NV); tot = np.trace(np.cov(M.T))
    bs = []
    for _ in range(500):
        j = rng.integers(0, len(arms), len(arms))
        if len(set(j)) < 3: continue
        bs.append(fac(M[j], NV)[0])
    v = v * np.sign(v[np.argmax(np.abs(v))]); neg = [TASKS[k] for k in range(len(TASKS)) if v[k] < -0.15]; poss = [TASKS[k] for k in range(len(TASKS)) if v[k] > 0.15]
    print(f'budget {b} ({len(arms)} configs): raw between-config var {tot:.1f}, noise {NV.sum():.1f}, reliable (positive spectrum) {pos:.1f}; first-factor share {share:.2f} [{np.nanpercentile(bs, 2.5):.2f}, {np.nanpercentile(bs, 97.5):.2f}]')
    print(f'   loadings > +0.15: {poss}\n   loadings < -0.15: {neg}')
    # family-space version (8 families, equal weights = the macro's space)
    Mf = np.array([[np.mean([M[a][TASKS.index(t)] for t in ts]) for ts in FAM.values()] for a in range(len(arms))])
    NVf = np.array([np.mean([NV[TASKS.index(t)] for t in ts]) / len(ts) for ts in FAM.values()])
    sf, vf, pf = fac(Mf, NVf); vf = vf * np.sign(vf[np.argmax(np.abs(vf))])
    print(f'   family space: reliable {pf:.1f}, first-factor share {sf:.2f}; loadings ' + ' '.join(f'{f[:5]} {x:+.2f}' for f, x in zip(FAM, vf)))
