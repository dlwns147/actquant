# 11-25 SELECTION MODEL BY EVIDENCE (user 11-24: prior knowledge only as a fitted probability model, structure chosen by evidence,
# no hand-set partitions). Gaussian empirical Bayes for a NON-verdict benchmark score y (RULER 16K macro over 4 families) of a config x:
#     y(x) = a_pool - c * ln J(x) + f(x) + eps
# J = the search objective measured on x. Structures for the correction f (each a Gaussian-process prior, scales by type-II ML):
#   none  : f = 0                                     (J alone = the current s0le rule)
#   parts : f = sum_p beta_p * B_p(x), beta_p ~ N(0, s_p^2)  (B_p = part totals: attention-W bits, MLP-W bits, K bits, V bits,
#           K kept channels, V kept channels; numel-weighted means; one ARD scale per part)
#   depth : f = sum_p sum_l g_p(l) * b_{p,l}(x), g_p ~ GP over layer index (squared exponential, ONE length scale fitted;
#           ell -> large = parts, ell -> 0 = per layer)
# Compared by log marginal likelihood, 10-fold CV predictive log density / RMSE and - the decision-relevant number - CV
# SAME-MEMORY PAIR ORDER (pairs within 1 % memory and |y gap| > 2; share ordered right by the CV mean). A structure is used for
# selection only if it beats 'none' on CV log density AND pair order (registered in PROJECT.md 11-25).
# Data: POOL=llama_rotpool (94 Llama configs, m_rot_s1, J = gov_jsd_pp512_s128_chat) or POOL=qwen3_nvbed (76 Qwen3 configs of the
# 11-24 testbed, RULER from m_ruler16k_pro, J = gov_tok_pp512_s128_chat). Usage: POOL=<p> python3 tests/analysis/sel_model.py
import os, sys, json, csv, glob, types, numpy as np
from scipy.optimize import minimize
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
from utils.func import get_net_info
T = 'awq_kivi_think_w234k234v234_g128r128_sk8_t16384'
POOL = os.environ.get('POOL', 'llama_rotpool')
FAM = {'retrieval': [f'niah_{x}' for x in ('single_1', 'single_2', 'single_3', 'multikey_1', 'multikey_2', 'multikey_3', 'multivalue', 'multiquery')],
       'tracing': ['ruler_vt'], 'aggregation': ['ruler_cwe', 'ruler_fwe'], 'qa': ['ruler_qa_squad', 'ruler_qa_hotpot']}
macro = lambda t2s: 100 * np.mean([np.mean([t2s[t] for t in ts]) for ts in FAM.values()])
rows = []                                                     # (arch, J, y)
if POOL == 'llama_rotpool':
    m = 'Llama-3.1-8B-Instruct'; D = f'save/awq_table/2609281800_{m}_{T}_rotpool'
    for r in csv.DictReader(open(D + '/archs.csv')):
        f = f'{D}/m_rot_s1/result_{r["idx"]}.json'
        if not os.path.exists(f): continue
        d = json.load(open(f)); R = d.get('ruler', {}); j = d.get(os.environ.get('JKEY', 'gov_jsd_pp512_s128_chat'))
        if j is None or not all(t in R for ts in FAM.values() for t in ts): continue
        rows.append((json.loads(r['arch_json']), float(j), macro({t: float(R[t]) for ts in FAM.values() for t in ts})))
else:                                                         # Qwen3: testbed + designed set; J = the SEARCH J (archive value)
    m = 'Qwen3-8B'; key = lambda a: json.dumps(a, sort_keys=True)
    ARC = {}
    for e in json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']: ARC.setdefault(key(e[0]), float(e[1]))
    KNAP = os.environ.get('KNAP', '0') == '1'                  # 1 = sensitivity row: knapsack / grid configs in, testbed J for all
    for D in (f'save/awq_table/2611241930_{m}_{T}_nvbed', f'save/awq_table/2611250100_{m}_{T}_dopt'):
        for r in csv.DictReader(open(D + '/archs.csv')):
            a = json.loads(r['arch_json']); f = f'{D}/m_ruler16k_pro/result_{r["idx"]}.json'
            fe = f'{D}/m_ruler16k_pro/ruler_{r["idx"]}_len16384_s50/per_example_s0.jsonl'
            if not (os.path.exists(f) and os.path.exists(fe)): continue
            if KNAP: j = json.load(open(f)).get('gov_tok_pp512_s128_chat')
            else:
                if r['who'].startswith(('knap', 'grid')): continue
                j = ARC.get(key(a))
            S = {}
            for x in map(json.loads, open(fe)): S.setdefault(x['task'], []).append(float(x['score']))
            if j is None or not all(t in S for ts in FAM.values() for t in ts): continue
            rows.append((a, float(j), macro({t: np.mean(v) for t, v in S.items()})))
cfg = json.load(open('config/qwen3.json' if m.startswith('Qwen3') else 'config/llama.json'))[m]; sh = cfg['linear_shape']; HD = cfg.get('head_dim', 128)
mem = lambda a: get_net_info(a, cfg, {'w': 128, 'k': 128, 'v': 128}, n_token=16384, residual_length=128, attn_sink=8)['memory'] / 2 ** 30
ATT = [k for k in sh if 'self_attn' in k]; MLP = [k for k in sh if 'mlp' in k]
PARTS = ['attn_w', 'mlp_w', 'k_bits', 'v_bits', 'k_keep', 'v_keep']
def per_layer(a):                                             # (6, L): per-layer part values
    nl = len(a['q']['w'][ATT[0]]); wm = lambda ks, l: sum(sh[k][0] * sh[k][1] * a['q']['w'][k][l] for k in ks) / sum(sh[k][0] * sh[k][1] for k in ks)
    return np.array([[wm(ATT, l) for l in range(nl)], [wm(MLP, l) for l in range(nl)],
                     [a['q']['k'][l][0] for l in range(nl)], [a['q']['v'][l][0] for l in range(nl)],
                     [1 - a['p']['k'][l] / HD for l in range(nl)], [1 - a['p']['v'][l] / HD for l in range(nl)]], float)
n = len(rows); Xl = np.stack([per_layer(a) for a, _, _ in rows]); L = Xl.shape[2]
lnJ = np.log([j for _, j, _ in rows]); y = np.array([v for _, _, v in rows]); M = np.array([mem(a) for a, _, _ in rows])
XMU = Xl.mean(0); XSD = np.maximum(Xl.std((0, 2), keepdims=True)[0], 1e-9)
Xl = (Xl - XMU) / XSD                                         # centred per part x layer, one scale per part (pool stats)
Xp = Xl.mean(2)                                               # part totals
MEMFX = os.environ.get('MEMFX', '0') == '1'                  # 1 = memory as a fixed effect too: is the correction more than memory?
F = np.column_stack([np.ones(n), -lnJ] + ([(M - M.mean()) / M.std()] if MEMFX else []))   # fixed effects (broad prior)
print(f'== {m} ({POOL}): {n} configs, memory {M.min():.2f}-{M.max():.2f} GiB, y = RULER 16K macro {y.min():.1f}-{y.max():.1f}')
lid = np.arange(L)
def cov(th, kind, ia, ib=None):
    ib = ia if ib is None else ib; C = 1e4 * F[ia] @ F[ib].T
    if kind == 'parts': C = C + (Xp[ia] * np.exp(2 * th[1:7])) @ Xp[ib].T
    if kind == 'prbf':                                        # STATIONARY ARD kernel over part totals: far from data f -> 0, J decides
        d2 = sum(((Xp[ia, p][:, None] - Xp[ib, p][None, :]) / np.exp(th[2 + p])) ** 2 for p in range(6))
        C = C + np.exp(2 * th[1]) * np.exp(-0.5 * d2)
    if kind == 'depth':
        Kd = np.exp(-0.5 * (lid[:, None] - lid[None, :]) ** 2 / np.exp(2 * th[7]))
        for p in range(6): C = C + np.exp(2 * th[1 + p]) * Xl[ia, p] @ Kd @ Xl[ib, p].T / L
    return C
NP = {'none': 1, 'parts': 7, 'depth': 8, 'prbf': 8}
def nlml(th, kind, ia):
    C = cov(th, kind, ia) + np.exp(2 * th[0]) * np.eye(len(ia))
    try: Lc = np.linalg.cholesky(C)
    except np.linalg.LinAlgError: return 1e10
    al = np.linalg.solve(Lc, y[ia]); return 0.5 * al @ al + np.log(np.diag(Lc)).sum() + 0.5 * len(ia) * np.log(2 * np.pi)
def fit(kind, ia):
    best = None
    for s0 in (0.5, 1.5, 2.5):
        x0 = np.full(NP[kind], 0.0); x0[0] = s0
        if kind == 'depth': x0[7] = np.log(4.0)
        if kind == 'prbf': x0[1] = 1.0; x0[2:] = 0.5
        bd = [(-3, 4)] + [(-6, 4)] * (NP[kind] - 1 - (kind == 'depth')) + ([(np.log(0.5), np.log(4 * L))] if kind == 'depth' else [])
        if kind == 'prbf': bd = [(-3, 4), (-3, 5)] + [(np.log(0.1), np.log(20.0))] * 6
        r = minimize(nlml, x0, args=(kind, ia), method='L-BFGS-B', bounds=bd)
        if best is None or r.fun < best.fun: best = r
    return best
def predict(th, kind, ia, ib):
    C = cov(th, kind, ia) + np.exp(2 * th[0]) * np.eye(len(ia)); Kab = cov(th, kind, ib, ia)
    mu = Kab @ np.linalg.solve(C, y[ia]); V = np.diag(cov(th, kind, ib) - Kab @ np.linalg.solve(C, Kab.T)) + np.exp(2 * th[0])
    return mu, V
pairs = [(i, k) for i in range(n) for k in range(i + 1, n) if abs(M[i] - M[k]) / max(M[i], M[k]) <= 0.01 and abs(y[i] - y[k]) > 2]
rg = np.random.default_rng(0); folds = rg.permutation(n) % 10; ALL = np.arange(n); OUT = {}
for kind in ('none', 'parts', 'depth', 'prbf'):
    r = fit(kind, ALL); lp, se = np.zeros(n), np.zeros(n); mu_cv = np.zeros(n)
    for k in range(10):
        tr, te = ALL[folds != k], ALL[folds == k]; rr = fit(kind, tr); mu, V = predict(rr.x, kind, tr, te)
        mu_cv[te] = mu; lp[te] = -0.5 * np.log(2 * np.pi * V) - 0.5 * (y[te] - mu) ** 2 / V; se[te] = (y[te] - mu) ** 2
    po = np.mean([np.sign(mu_cv[i] - mu_cv[k]) == np.sign(y[i] - y[k]) for i, k in pairs]) if pairs else float('nan')
    sc = ' '.join(f'{p} {np.exp(r.x[1 + i]):.2f}' for i, p in enumerate(PARTS)) if kind in ('parts', 'depth') else ''
    if kind == 'prbf': sc = f'amp {np.exp(r.x[1]):.2f} | length ' + ' '.join(f'{p} {np.exp(r.x[2 + i]):.2f}' for i, p in enumerate(PARTS))
    ex = f' | ell {np.exp(r.x[7]):.1f} layers' if kind == 'depth' else ''
    print(f'  {kind:6s}: logML {-r.fun:8.2f} | CV log density {lp.mean():7.3f} RMSE {np.sqrt(se.mean()):.2f} | same-memory pair order '
          f'{po:.3f} (n {len(pairs)}) | scales {sc}{ex}', flush=True)
    OUT[kind] = dict(logml=-float(r.fun), cv_lp=float(lp.mean()), rmse=float(np.sqrt(se.mean())), pair_order=float(po), n_pairs=len(pairs), theta=r.x.tolist())
json.dump(OUT, open(f'tests/analysis/sel_model_{POOL}{os.environ.get("JKEY", "")}{"_knap" if os.environ.get("KNAP") == "1" else ""}{"_memfx" if MEMFX else ""}.json', 'w'), indent=1)
# PICK=<kind>: per verdict budget, the archive config with memory <= b of highest posterior mean (the registered selection step)
PK = os.environ.get('PICK', ''); assert not (PK and MEMFX), 'PICK with MEMFX not implemented'
if PK:
    key = lambda a: json.dumps(a, sort_keys=True); Ua = {}
    for e in json.load(open(f'save/awq_table/bo3/{m}_eps_moo4_keep/iter_200.stats'))['archive']: Ua.setdefault(key(e[0]), e)
    Ua = list(Ua.values()); na = len(Ua)
    Ma = np.array([mem(e[0]) for e in Ua]); Bud = [float(r['budget']) for r in csv.DictReader(open(f'save/awq_table/2611231600_{m}_{T}_s0le/archs.csv'))]
    Xa = (np.stack([per_layer(e[0]) for e in Ua]) - XMU) / XSD; Ja = np.log([float(e[1]) for e in Ua])
    th = np.array(OUT[PK]['theta']); Xl_all = np.concatenate([Xl, Xa]); Xp_all = Xl_all.mean(2); F_all = np.column_stack([np.ones(n + na), -np.r_[lnJ, Ja]])
    Xl, Xp, F = Xl_all, Xp_all, F_all; ia = np.arange(n); mu_a = np.zeros(na)
    for s0 in range(0, na, 2000):
        ib = n + np.arange(s0, min(na, s0 + 2000)); mu_a[s0:s0 + len(ib)] = predict(th, PK, ia, ib)[0]
    od = f'save/awq_table/2611250200_{m}_{T}_selm_{PK}'; os.makedirs(od, exist_ok=True)
    with open(od + '/archs.csv', 'w', newline='') as f:
        w = csv.writer(f); w.writerow(['idx', 'arch_json', 'budget', 'who'])
        for bi, b in enumerate(Bud):
            ok = np.flatnonzero(Ma <= b); j0 = ok[np.argmin(Ja[ok])]
            inb = (M <= b) & (M >= 0.97 * b)                     # registered: picks only inside the measured ln J support of this box
            if inb.any(): ok = ok[Ja[ok] <= lnJ[inb].max()]
            i = ok[np.argmax(mu_a[ok])]
            w.writerow([bi, json.dumps(Ua[i][0]), b, f'selm_{PK}_b{bi}'])
            pr = lambda k: ' '.join(f'{v:.2f}' for v in per_layer(Ua[k][0]).mean(1))
            print(f'  pick {b}: support {len(ok)} configs (box rows {inb.sum()}) | lnJ {Ja[i] - Ja[j0]:+.3f} vs s0le | predicted {mu_a[i]:.1f} vs s0le {mu_a[j0]:.1f} | parts {pr(i)} (s0le {pr(j0)})', flush=True)
    print(f'picks -> {od}/archs.csv')
