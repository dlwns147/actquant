"""DOES ANOTHER SURROGATE CLASS RANK THE KV SEARCH'S CANDIDATES BETTER? (PROJECT.md section 6 item (82), SURROGATE half; rule fixed
11-01 12:06 before any value).
Why: item (82) (`cpu_jobs/actquant_twin/inner_opt.py`, MIXED) -- on the log arm's iteration-30 archive the search's own surrogate
(logy_rbf) over-predicts MCKP-FP16's KV parts by +13 ... +56 (100 ln J^ / J, median +25.5 Llama / +41.4 Qwen) and ranks them below
the front at only 15 / 30 (Llama) and 3 / 25 (Qwen) parts. Those parts sit 35 ... 68 genes (of 128 / 112) from the nearest front
member, in a region the archive barely visits (V kept at 2-bit gs128 with fewer pruned V channels, K bits higher). The cubic RBF
is isotropic in the option-index encoding: every gene gets the same length scale, although K / V bits and K / V pruned dims have
very different effects. A per-gene length scale (ARD) or a different function class can learn that from the archive itself.
Test (the search's own data, no MCKP information used for the decision): the log arm's iteration-30 archive (300 DOE + 31 blocks
of 50 in evaluation order). Per block, every candidate surrogate among the search's predictor options on ln J (logy_<base>) is fit
on everything evaluated before the block and predicts it; pair concordance within block and cost tercile (as item (79)).
Feasibility (cost, not a hand threshold): a surrogate is refit every iteration, so one whose fit on the first block takes longer
than the search's measured iteration time (456 s, log arm iterations 33-36) would at least double the search's wall time ->
reported as infeasible and not tested further.
RULE: ADOPT, in place of logy_rbf, the feasible candidate with the largest pooled concordance gain over logy_rbf (the smaller of
the two models' gains) among those whose block-bootstrap 95 % CI of the gain has lower > 0 in both models and no cost tercile with upper < 0 in either model; else keep
logy_rbf. Reported, not decided on: each candidate's 100 (ln J^ - ln J) at MCKP's parts and B (fit on the full archive).
ADOPT -> the KV search refits with it (resumed A/B on the same kvab.py rule). NOT -> no surrogate class among the search's options
ranks the unvisited region better; the gap is on where candidates are proposed (exploration), which the inner-optimizer arm
(GA_N_GEN=0, 1291321 / 22) tests.
Prediction (now): ADOPT logy_ard_gp (per-gene length scales; the v5 study's most robust surrogate).
    sbatch ... sbatch/actquant/awq_table.sh script tests/surr_class.py   (GPU, from the search repo)"""
import os, sys, json, glob, time, numpy as np
sys.path.insert(0, '.')
import torch
from predictor.factory import get_predictor
from utils.func import get_net_info
KO = [(2, 128), (2, 64), (2, 32), (3, 128), (3, 64), (3, 32), (4, 128)]; PO = [0, 16, 32, 48, 64]
CF = {'Llama-3.1-8B-Instruct': 'config/llama.json', 'Qwen2.5-7B-Instruct': 'config/qwen2.json'}
CAND = os.environ.get('CAND', 'logy_rbf logy_ard_gp logy_mlp logy_gp logy_carts logy_badd_quad logy_gam').split()
IT_S = float(os.environ.get('IT_S', 456)); DEV = 'cuda' if torch.cuda.is_available() else 'cpu'; OUT = {}


def enc(a):
    return np.concatenate([[KO.index(tuple(x)) for x in a['q']['k']], [KO.index(tuple(x)) for x in a['q']['v']],
                           [PO.index(int(d)) for d in a['p']['k']], [PO.index(int(d)) for d in a['p']['v']]]).astype(float)


def conc(p, y, g):
    c = n = 0.0
    for t in np.unique(g):
        i = np.where(g == t)[0]
        if len(i) < 2: continue
        dp = np.sign(p[i][:, None] - p[i][None]); dy = np.sign(y[i][:, None] - y[i][None]); m = np.triu(dy != 0, 1)
        c += ((dp == dy) & m).sum() + 0.5 * ((dp == 0) & m).sum(); n += m.sum()
    return c, n


def fit(name, X, y, ub):
    kw = dict(lb=np.zeros_like(ub), ub=ub) if name.split('_')[-1] == 'rbf' else {}
    P = get_predictor(name, X, y, device=DEV, **kw)
    return lambda Z: np.log(np.clip(np.asarray(P.predict(Z), float).ravel(), 1e-12, None))


for m in CF:
    cfg = json.load(open(CF[m]))[m]; nb = cfg['n_block']; ub = np.array([6.0] * (2 * nb) + [4.0] * (2 * nb))
    lg = sorted(glob.glob(f'save/search/think/26110*_{m}_eff_kvbits_*_bg16_plogy_rbf'))[0]
    A = json.load(open(f'{lg}/iter_30.stats'))['archive']
    X = np.array([enc(a[0]) for a in A]); J = np.array([a[1] for a in A]); C = np.array([a[2] for a in A])
    blocks = [np.arange(s, s + 50) for s in range(300, len(A) - 49, 50)]; allc = np.concatenate([C[i] for i in blocks])
    q = np.quantile(allc, [1 / 3, 2 / 3]); terc = lambda c: np.digitize(c, q)
    # MCKP-FP16's distinct KV parts (the (69) cells) rescored on this protocol -- reporting only
    D = glob.glob(f'save/awq_table/2611010820_{m}_kvjsd')[0]; Ac = json.load(open(f'{D}/cand.stats'))['archive']
    Rr = {x['u']: np.mean(x['per_doc']) for f in glob.glob(f'{D}/proxy/jsd_shard*.jsonl') for x in map(json.loads, open(f))}
    parts = {}
    for e in json.load(open(glob.glob(f'save/awq_table/2611010430_{m}_kvflip/map.json')[0])):
        i = e['s1_mckp']; c = get_net_info(Ac[i][0], cfg, {'w': 128, 'k': 128, 'v': 128})['eff_kvbits']; parts.setdefault(round(c, 4), (c, i))
    XM = np.array([enc(Ac[i][0]) for c, i in parts.values()]); JM = np.array([Rr[i] for c, i in parts.values()]); CM = np.array([c for c, i in parts.values()])
    per, res = {}, {}
    for name in CAND:
        per[name] = []; t0 = time.time()
        try:
            for b, i in enumerate(blocks):
                f = fit(name, X[:i[0]], J[:i[0]], ub); p = f(X[i]); g = terc(C[i])
                per[name].append([conc(p[g == t], J[i][g == t], g[g == t]) for t in range(3)])
                if b == 0:
                    ft = time.time() - t0; print(f'{m[:5]} {name}: first-block fit + predict {ft:.0f} s', flush=True)
                    if ft > IT_S: raise TimeoutError(f'fit {ft:.0f} s > iteration {IT_S:.0f} s')
            f = fit(name, X, J, ub); lm = f(XM); lX = f(X)
            B = [float(100 * (lX[C <= c * (1 + 1e-3)].min() - l)) for c, l in zip(CM, lm)]
            res[name] = dict(time_s=time.time() - t0, err_mckp_median=float(np.median(100 * (lm - np.log(JM)))), B_pos=int(sum(x > 0 for x in B)),
                             n_parts=len(B), B_median=float(np.median(B)))
        except Exception as ex:
            res[name] = dict(infeasible=repr(ex)[:300]); per.pop(name); print(f'{m[:5]} {name}: {repr(ex)[:200]}', flush=True)
    rg = np.random.default_rng(0); nbk = len(blocks); ix = [rg.integers(nbk, size=nbk) for _ in range(2000)]
    ref = np.array(per['logy_rbf'])                                           # blocks x terciles x (concordant, pairs)
    for name in per:
        P = np.array(per[name]); g = lambda S, T: S[:, T, 0].sum() / S[:, T, 1].sum()
        row = {}
        for tag, T in (('all', [0, 1, 2]), ('T0', [0]), ('T1', [1]), ('T2', [2])):
            d = g(P, T) - g(ref, T); bt = [g(P[k], T) - g(ref[k], T) for k in ix]; lo, hi = np.percentile(bt, [2.5, 97.5])
            row[tag] = dict(conc=float(g(P, T)), gain=float(d), ci=[float(lo), float(hi)])
        res[name].update(row)
        print(f"{m[:5]} {name}: conc {row['all']['conc']:.4f} gain {row['all']['gain']:+.4f} [{row['all']['ci'][0]:+.4f}, {row['all']['ci'][1]:+.4f}] | "
              + ' '.join(f"{t} {row[t]['gain']:+.4f} [{row[t]['ci'][0]:+.4f}, {row[t]['ci'][1]:+.4f}]" for t in ('T0', 'T1', 'T2'))
              + f" | MCKP err {res[name]['err_mckp_median']:+.1f}, B > 0 at {res[name]['B_pos']} / {res[name]['n_parts']} | {res[name]['time_s']:.0f} s", flush=True)
    OUT[m] = dict(run=lg.split('/')[-1], blocks=nbk, rows=res)
ok = [n for n in CAND if n != 'logy_rbf' and all('all' in OUT[m]['rows'].get(n, {}) and OUT[m]['rows'][n]['all']['ci'][0] > 0 and
      all(OUT[m]['rows'][n][t]['ci'][1] >= 0 for t in ('T0', 'T1', 'T2')) for m in OUT)]
best = max(ok, key=lambda n: min(OUT[m]['rows'][n]['all']['gain'] for m in OUT)) if ok else None
OUT['DECISION'] = f'ADOPT {best}' if best else 'NOT ADOPTED (logy_rbf stays)'; print('DECISION', OUT['DECISION'])
json.dump(OUT, open('tests/surr_class_judge.json', 'w'), indent=1)
