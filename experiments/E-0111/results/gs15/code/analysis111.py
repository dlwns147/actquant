"""E-0111 accept_if analysis (Revision 2).  python analysis111.py --units U1.jsonl[,U2.jsonl] --cov cov111.json --out analysis111.json [--B 10000]
                                          python analysis111.py --selftest
Units: per_unit rows (score111 / score111b): arm, set, id, k, value (MATH correct, Zebra cell_acc, RULER score). Arms: incumbents 1-3 = K3S5, K2, PK;
candidates 4 = LS, 5 = LSP (--arm5 names the arm-5 rows: LSP_pm = PM-KVQ block allocation, LSP = exec_1 uniform stand-in, labelled).
Covariates (--cov): {item id: {a0_len, a0_correct, source}} from an A0 run independent of production (new pools: the exec_2 screen, seed 111000 + idx;
exec_1 items: E-0098 exec_17 A0 rows). Bins are A0 length: lt4 < 4,096 <= b4_8 < 8,192 <= b8_16 < 16,384.
Per read (MATH 8-16K = the accept_if endpoint; MATH 4-16K, Zebra 4-16K, pooled 4-16K = Revision 2 pools):
  1. within-item seed averaging: y[arm][item] = mean over k of value; an item enters only if every arm in the read has all seeds (count dropped items).
  2. whole-item bootstrap (B draws, seed 111): each draw resamples items with replacement, recomputes the three incumbent means, selects the best
     incumbent IN THAT DRAW, and records cand - best; 95 % interval = 2.5 / 97.5 percentiles; point = full-sample cand - full-sample best.
  3. locked CUPED: item order = sha256(id) (fixed before any production row); the first 25 % of the ordered items fit, per arm, the OLS
     coefficients of y[arm] on X = (A0 correct, A0 length / 16,384); the remaining 75 % are the estimation sample: adj mean_a = mean_a - theta_a .
     (mean X - mu), mu = the estimation sample's mean X (fixed; in every draw the draw's mean X is used). Unadjusted on the same 75 % and on 100 %.
Decision (accept_if verbatim in prereg.md): qualify(arm) = point >= +0.04 AND selection-aware lower bound > 0 AND both guardrails (MATH < 8K point
>= -0.02 vs the best STATIC arm (K3S5, K2); RULER-hard: within 0.02 at every length, from --ruler if given); both qualify -> arm 5 only if its paired
95 % lower bound vs arm 4 > 0; retire(arm) = selection-aware upper bound < +0.04; otherwise unresolved (upper bound reported).
The primary read is reported for the CUPED-adjusted estimate (Revision 2) with the unadjusted beside it; both are printed."""
import argparse, collections, hashlib, json, math, random, sys
import numpy as np
INC = ['K3S5', 'K2', 'PK']; STATIC = ['K3S5', 'K2']
def bin_of(n):
    return 'lt4' if n < 4096 else ('b4_8' if n < 8192 else ('b8_16' if n < 16384 else 'cap'))
SEEDS = (0, 1)
def item_matrix(units, arms, ids, seeds=None):
    seeds = SEEDS if seeds is None else seeds
    v = collections.defaultdict(dict)
    for u in units: v[(u['arm'], u['id'])][u.get('k', 0)] = u['value']
    keep, drop = [], []
    for i in ids:
        if all(all(s in v.get((a, i), {}) for s in seeds) for a in arms): keep.append(i)
        else: drop.append(i)
    Y = np.array([[np.mean([v[(a, i)][s] for s in seeds]) for i in keep] for a in arms])
    return keep, drop, Y
def order(ids): return sorted(ids, key=lambda i: hashlib.sha256(i.encode()).hexdigest())
def ols(Y, X):                                    # per arm theta (no intercept term returned), X centered on the fit sample
    Xc = X - X.mean(0); out = []
    for y in Y:
        th, *_ = np.linalg.lstsq(Xc, y - y.mean(), rcond=None); out.append(th)
    return np.array(out)
def boot(Y, arms, cand, B, rng, X=None, theta=None, mu=None, ref=None):
    """Y [arms, n]. Returns point, draws of (cand - best incumbent in draw) or (cand - ref) if ref given."""
    n = Y.shape[1]; ia = {a: j for j, a in enumerate(arms)}
    def stat(idx):
        m = Y[:, idx].mean(1)
        if theta is not None: m = m - theta @ (X[idx].mean(0) - mu)
        if ref is not None: return m[ia[cand]] - m[ia[ref]], ref
        b = max(INC, key=lambda a: m[ia[a]]); return m[ia[cand]] - m[ia[b]], b
    pt, best = stat(np.arange(n)); dr = np.empty(B); picks = collections.Counter()
    for t in range(B):
        idx = rng.integers(0, n, n); dr[t], b = stat(idx); picks[b] += 1
    return dict(point=float(pt), best_full=best, lo=float(np.percentile(dr, 2.5)), hi=float(np.percentile(dr, 97.5)), se=float(dr.std(ddof=1)),
                half=float((np.percentile(dr, 97.5) - np.percentile(dr, 2.5)) / 2), picks=dict(picks), n=int(n))
def read(units, cov, ids, arms, cand_list, B, seed):
    keep, drop, Y = item_matrix(units, arms, ids)
    res = dict(n_items=len(keep), dropped=len(drop), means={a: float(Y[j].mean()) for j, a in enumerate(arms)} if keep else {})
    if len(keep) < 8: res['note'] = 'too few items'; return res
    X = np.array([[float(cov[i]['a0_correct']), cov[i]['a0_len'] / 16384] for i in keep])
    od = order(keep); pos = {i: j for j, i in enumerate(keep)}; nf = len(od) // 4
    fit = np.array([pos[i] for i in od[:nf]]); est = np.array([pos[i] for i in od[nf:]])
    theta = ols(Y[:, fit], X[fit]); mu = X[est].mean(0)
    res['cuped'] = dict(n_fit=int(nf), n_est=int(len(est)), theta={a: theta[j].tolist() for j, a in enumerate(arms)})
    # Revision 4 (exec_4): EXTERNAL adjustment. Coefficient fit on the independent A0 screen outcomes of the same items (A0 correct regressed on A0 length / 16,384;
    # the A0 run is a different arm and run), the same coefficient for every arm; all items are evaluation items; mean X of the draw vs the full-sample mean X.
    # NB: a coefficient common to all arms cancels in every arm contrast, so this read equals the unadjusted one up to float error (flagged in the report).
    ya0 = np.array([float(cov[i]['a0_correct']) for i in keep]); g = ols(ya0[None, :], X[:, 1:2])[0]
    theta_ext = np.array([[0.0, g[0]] for _ in arms]); mu_all = X.mean(0)
    res['external'] = dict(theta_len=float(g[0]), n=int(len(keep)))
    for c in cand_list:
        if c not in arms: continue
        rng = np.random.default_rng(seed)
        res[c] = dict(ext_all=boot(Y, arms, c, B, np.random.default_rng(seed), X=X, theta=theta_ext, mu=mu_all), unadj_all=boot(Y, arms, c, B, rng), unadj_est=boot(Y[:, est], arms, c, B, np.random.default_rng(seed)),
                      cuped_est=boot(Y[:, est], arms, c, B, np.random.default_rng(seed), X=X[est], theta=theta, mu=mu))
    return res
def decide(main, guard_lt8, ruler, a4, a5, key):
    out = {}
    for c in (a4, a5):
        if c not in main: out[c] = dict(status='missing'); continue
        r = main[c][key]; g = guard_lt8.get(c)
        gl = g is not None and g >= -0.02; gr = ruler.get(c) if ruler else None
        q = r['point'] >= 0.04 and r['lo'] > 0 and gl and (gr is True)
        out[c] = dict(point=r['point'], lo=r['lo'], hi=r['hi'], guard_lt8=g, guard_lt8_ok=gl, guard_ruler_ok=gr, qualifies=q, retire=r['hi'] < 0.04,
                      status='qualifies' if q else ('retire' if r['hi'] < 0.04 else 'unresolved'))
    return out
def main():
    ap = argparse.ArgumentParser(); ap.add_argument('--units', default=''); ap.add_argument('--cov', default=''); ap.add_argument('--out', default='')
    ap.add_argument('--B', type=int, default=10000); ap.add_argument('--arm5', default='LSP_pm'); ap.add_argument('--ruler', default=''); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--seeds', default='0,1,2')
    a = ap.parse_args(); global SEEDS
    if a.selftest: return selftest()
    SEEDS = tuple(int(x) for x in a.seeds.split(','))
    units = [json.loads(l) for f in a.units.split(',') for l in open(f)]
    cov = json.load(open(a.cov)); arms = INC + ['LS', a.arm5]
    isz = lambda u: u['set'] in ('zebra', 'pz'); ism = lambda u: u['set'] in ('pm', 'short200', 'e90')
    ids = collections.defaultdict(set)
    for u in units:
        if u['id'] not in cov or not (isz(u) or ism(u)): continue
        b = bin_of(cov[u['id']]['a0_len']); s = 'zebra' if isz(u) else 'math'
        ids[(s, b)].add(u['id'])
    R = {}
    R['math_8_16 (accept_if endpoint)'] = read(units, cov, sorted(ids[('math', 'b8_16')]), arms, ['LS', a.arm5], a.B, 111)
    R['math_4_16'] = read(units, cov, sorted(ids[('math', 'b4_8')] | ids[('math', 'b8_16')]), arms, ['LS', a.arm5], a.B, 111)
    R['zebra_4_16'] = read(units, cov, sorted(ids[('zebra', 'b4_8')] | ids[('zebra', 'b8_16')]), arms, ['LS', a.arm5], a.B, 111)
    R['pooled_4_16'] = read(units, cov, sorted(ids[('math', 'b4_8')] | ids[('math', 'b8_16')] | ids[('zebra', 'b4_8')] | ids[('zebra', 'b8_16')]), arms, ['LS', a.arm5], a.B, 111)
    lt8 = sorted(ids[('math', 'lt4')] | ids[('math', 'b4_8')])
    keep, _, Y = item_matrix(units, arms, lt8) if lt8 else ([], [], None)
    g = {}
    if keep:
        m = {x: float(Y[j].mean()) for j, x in enumerate(arms)}; bs = max(m[s] for s in STATIC)
        g = {c: m[c] - bs for c in ('LS', a.arm5)}
    R['guard_math_lt8'] = dict(n_items=len(keep), diff_vs_best_static=g)
    ruler = json.load(open(a.ruler)) if a.ruler else None
    for key in ('ext_all', 'cuped_est', 'unadj_all'):
        d = decide(R['math_8_16 (accept_if endpoint)'], g, ruler, 'LS', a.arm5, key)
        both = all(d.get(c, {}).get('qualifies') for c in ('LS', a.arm5))
        ship = None
        if both:
            keep2, _, Y2 = item_matrix(units, arms, sorted(ids[('math', 'b8_16')]))
            r54 = boot(Y2, arms, a.arm5, a.B, np.random.default_rng(111), ref='LS'); d['arm5_vs_arm4'] = r54
            ship = a.arm5 if r54['lo'] > 0 else 'LS'
        elif d.get('LS', {}).get('qualifies'): ship = 'LS'
        elif d.get(a.arm5, {}).get('qualifies'): ship = a.arm5
        else: ship = 'best incumbent (arms 1-3)'
        R[f'decision_{key}'] = dict(arms=d, ship=ship)
    json.dump(R, open(a.out, 'w'), indent=1); print(json.dumps({k: v for k, v in R.items() if k.startswith('decision') or k.startswith('guard')}, indent=1))
def selftest():
    """synthetic: 600 items, item difficulty p_i ~ U(.2, .95) drives every arm; A0 correct ~ Bern(p_i) is the covariate; LS = best incumbent + 0.05 + 0.8 (A0 len / 16,384 - 0.75) (mean ~ +0.05; effect varies with the covariate).
    Checks: (a) point recovers +0.05 within 2 SE; (b) the selection-aware lower bound <= the lower bound against the fixed full-sample best (selection only lowers it); (c) CUPED SE < the
    unadjusted SE on the same items; (d) a null candidate (= K2) gives an interval covering 0; (e) seed averaging drops items missing a seed."""
    rng = random.Random(7); units = []; cov = {}
    for i in range(600):
        iid = f'math|{i}'; p = rng.uniform(.2, .95); ln = rng.randint(8192, 16383); cov[iid] = dict(a0_correct=float(rng.random() < p), a0_len=ln)
        h = 0.8 * (ln / 16384 - 0.75)                       # heterogeneous effect: the switch gains more on longer items (what CUPED can remove)
        for k in (0, 1):
            for arm, d in (('K3S5', -0.10), ('K2', 0.0), ('PK', -0.02), ('LS', 0.05 + h), ('LSP_pm', 0.0)):
                if iid == 'math|5' and arm == 'PK' and k == 1: continue
                units.append(dict(arm=arm, set='pm', id=iid, k=k, value=float(rng.random() < min(1, max(0, p + d)))))
    arms = INC + ['LS', 'LSP_pm']; ids = sorted(cov)
    r = read(units, cov, ids, arms, ['LS', 'LSP_pm'], 4000, 1)
    ls = r['LS']; fixed = boot(*item_matrix(units, arms, ids)[2:], arms, 'LS', 4000, np.random.default_rng(1), ref='K2')
    ok = dict(dropped_one=r['dropped'] == 1, point=abs(ls['unadj_all']['point'] - 0.05) < 2 * ls['unadj_all']['se'] + 0.01,
              sel_lo_conservative=ls['unadj_all']['lo'] <= fixed['lo'] + 1e-12, cuped_smaller=ls['cuped_est']['se'] < ls['unadj_est']['se'],
              null_covers=r['LSP_pm']['unadj_all']['lo'] < 0 < r['LSP_pm']['unadj_all']['hi'])
    print(json.dumps(dict(ok=ok, PASS=all(ok.values()), LS=ls, fixed_K2=fixed), indent=1)); sys.exit(0 if all(ok.values()) else 1)
if __name__ == '__main__': main()
