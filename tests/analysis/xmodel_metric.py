# 11-28 (zero GPU) NOT a J variant: a LEARNED, MODEL-TRANSFERRED quality predictor. For the target model no benchmark label is used: a
# pair-level ridge model of d(RULER) on d(features) is fitted on the OTHER two models' equal-memory pairs (leave-one-model-out), then
# orders the target model's pairs. Features are model-agnostic: part composition (attention W, MLP W, K bits, V bits, K keep, V keep) and
# the per-depth-third attention / MLP / KV bits (where the bits go), plus the free readings of the same pass (ln J, reverse KL, entropy
# gap). Related: performance predictors for compressed LLMs (PPF, arXiv 2508.02381; 'Pruning Laws' 2504.04342) -- trained per model
# there; here transferred across models (one procedure for any model). Judge: held-out-model pair agreement vs raw J, config bootstrap.
import os, sys, csv, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
src = open('tests/analysis/mm_read.py').read(); exec(src[:src.index('R = {n: read')])
sm = open('tests/analysis/stack_mf.py').read(); exec(sm[sm.index('def agree'):sm.index('def crossfit')])
CF = {'Qwen3-8B': 'config/qwen3.json', 'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
def comp(a, cfg):
    sh = cfg['linear_shape']; HD = cfg.get('head_dim', 128); nL = len(a['q']['k']); th = np.array_split(np.arange(nL), 3)
    ATT = [k for k in sh if 'self_attn' in k]; MLP = [k for k in sh if 'mlp' in k]
    wm = lambda ks, ls: sum(sh[k][0] * sh[k][1] * np.mean([a['q']['w'][k][l] for l in ls]) for k in ks) / sum(sh[k][0] * sh[k][1] for k in ks)
    kv = lambda ls: np.mean([a['q']['k'][l][0] + a['q']['v'][l][0] for l in ls]) / 2
    allL = range(nL); f = [wm(ATT, allL), wm(MLP, allL), np.mean([x[0] for x in a['q']['k']]), np.mean([x[0] for x in a['q']['v']]), 1 - np.mean(a['p']['k']) / HD, 1 - np.mean(a['p']['v']) / HD]
    for t in th: f += [wm(ATT, t), wm(MLP, t), kv(t)]
    return f
_f = feats
def feats(x):
    o = _f(x); s = x['src']['chat:gov_report']; o['_X'] = [o['J'], o['reverse KL'], float(np.mean(s['dH']))]; return o
def arch_rows(nm, rows_fn):
    return rows_fn()
P = {}
# Qwen3 pool with archs
m = 'Qwen3-8B'; cfg = json.load(open(CF[m]))[m]; S_ = load(m); rows, seen = [], set()
for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt', f'save/awq_table/2611250200_{m}_{T}_selm_prbf'):
    for r in csv.DictReader(open(D + '/archs.csv')):
        fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'; a = json.loads(r['arch_json']); k = json.dumps(a, sort_keys=True); x = S_.get((D, r['idx']))
        if k in seen or (r.get('who') or '').startswith(('knap', 'grid')) or x is None or not os.path.exists(fe): continue
        R_ = {}
        for y in map(json.loads, open(fe)): R_.setdefault(y['task'], []).append(float(y['score']))
        if not all(t in R_ for ts in FAM for t in ts): continue
        seen.add(k); M = get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
        rows.append((M, 100 * np.mean([np.mean([np.mean(R_[t]) for t in ts]) for ts in FAM]), feats(x)['_X'] + comp(a, cfg)))
P['Qwen3'] = rows
for nm, m, st in (('Llama', 'Llama-3.1-8B-Instruct', '2609281800'), ('Qwen2.5', 'Qwen2.5-7B-Instruct', '2609280220')):
    cfg = json.load(open(CF[m]))[m]; D = f'save/awq_table/{st}_{m}_{T}_rotpool'; S_ = load(m); C = {r['idx']: r for r in csv.DictReader(open(D + '/archs.csv'))}; rows = []
    for (d, i), x in S_.items():
        f = f'{D}/m_rot_s1/result_{i}.json'
        if d != D or not os.path.exists(f): continue
        R_ = json.load(open(f)).get('ruler', {})
        if all(t in R_ for ts in FAM for t in ts):
            rows.append((float(C[i]['memory_gib']), 100 * np.mean([np.mean([float(R_[t]) for t in ts]) for ts in FAM]), feats(x)['_X'] + comp(json.loads(C[i]['arch_json']), cfg)))
    P[nm] = rows
def pairs_of(rows):
    M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); X = np.array([r[2] for r in rows]); n = len(y)
    pr = np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01]); A, B = pr.T
    return X[A] - X[B], y[A] - y[B], A, B, n
names = ['lnJ', 'revKL', 'dH', 'attnW', 'mlpW', 'Kb', 'Vb', 'Kkeep', 'Vkeep'] + [f'{p}{t}' for t in ('_early', '_mid', '_late') for p in ('attnW', 'mlpW', 'KV')]
print(f'== leave-one-model-out pair model (ridge, origin, penalty by inner CV on the training models); features: {", ".join(names)}')
for tgt in P:
    tr = [k for k in P if k != tgt]; Xt = np.vstack([pairs_of(P[k])[0] for k in tr]); yt = np.concatenate([pairs_of(P[k])[1] for k in tr])
    sd = Xt.std(0) + 1e-9; Z = Xt / sd; rg = np.random.default_rng(0); best = None
    for lam in np.logspace(-2, 4, 13):           # inner CV: one training model predicts the other
        e = 0
        for h in tr:
            Xa = np.vstack([pairs_of(P[k])[0] for k in tr if k != h]) / sd; ya = np.concatenate([pairs_of(P[k])[1] for k in tr if k != h]); Xh, yh = pairs_of(P[h])[0] / sd, pairs_of(P[h])[1]
            w = np.linalg.solve(Xa.T @ Xa + lam * np.eye(Xa.shape[1]), Xa.T @ ya); e -= agree(yh, Xh @ w)
        best = (e, lam) if best is None or e < best[0] else best
    w = np.linalg.solve(Z.T @ Z + best[1] * np.eye(Z.shape[1]), Z.T @ yt) / sd
    dX, dy, A, B, n = pairs_of(P[tgt]); pm, pj = dX @ w, -dX[:, 0]
    bs = []
    for _ in range(2000):
        u = np.bincount(rg.integers(n, size=n), minlength=n); ww = (u[A] * u[B]).astype(float)
        if ww.sum(): bs.append(agree(dy, pm, ww) - agree(dy, pj, ww))
    top = sorted(zip(names, w * sd), key=lambda t: -abs(t[1]))[:5]
    print(f'  target {tgt:8s} ({n} configs, {len(dy)} pairs; trained on {"+".join(tr)}, lambda {best[1]:.3g}): transferred model {agree(dy, pm):+.3f} vs J {agree(dy, pj):+.3f}, '
          f'minus J {agree(dy, pm) - agree(dy, pj):+.3f} [{np.percentile(bs, 2.5):+.3f}, {np.percentile(bs, 97.5):+.3f}] | largest weights ' + ' '.join(f'{k} {v:+.2f}' for k, v in top))
