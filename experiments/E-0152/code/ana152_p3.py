"""E-0152 p3. stage 'fc': frozen forecasts C and S per exchange/cost table -> results/p3_forecasts.json (no distributions touched).
stage 'run': M/P/D decomposition. numpy only. usage: python ana152_p3.py fc|run"""
import sys, os, json, numpy as np
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0152/results'
WID = [2, 3, 4, 6, 8, 16, 32]
def fc():
    import torch
    E = torch.load('/SSD/actquant_rloop/E-0138/p2_E_h2048.pt', weights_only=False, map_location='cpu')['cost'].numpy().astype(float)
    F4 = torch.load('/SSD/actquant_rloop/E-0138/p2_F4_h4096.pt', weights_only=False, map_location='cpu')['cost'].numpy().astype(float)
    C0 = np.load('/SSD/actquant_rloop/work/rloop/experiments/E-0144/results/costs.npz')['clean_s0'].astype(float)
    T = {'eq8_2K': E, 'eq8_4K': F4, 'clean_s0': C0}
    ex = json.load(open(f'{R}/forecasts.json'))['exchanges']; out = []
    for e in ex:
        u, d = e['up'], e['down']; iu = u['layer'] * 32 + u['head']; idn = d['layer'] * 32 + d['head']
        lo, hi = u['w_from'], u['w_to']; r = dict(id=e['id'], group=e['group'], step=e['step'], growth_head=e['growth_head'])
        for n, t in T.items():
            c = lambda k, w: t[k, WID.index(w)]
            cun, cuo, cdn, cdo = c(iu, hi), c(iu, lo), c(idn, lo), c(idn, hi)   # up head lo->hi, down head hi->lo
            r[n] = dict(C=cun - cuo + cdn - cdo, S=cun + cuo + cdn + cdo)
        r['rival_width_energy'] = 2 * (4.0 ** -lo + 4.0 ** -hi)
        r['rival_min_layer'] = min(u['layer'], d['layer'])
        out.append(r)
    for r, e in zip(out, ex):   # check C equals forecasts.json
        for n, k in (('eq8_2K', 'eq8_2K_dcost'), ('eq8_4K', 'eq8_4K_dcost'), ('clean_s0', 'eq8_clean_s0_dcost')):
            assert abs(r[n]['C'] - e[k]) < 1e-9 * max(1, abs(e[k])), (r['id'], n, r[n]['C'], e[k])
    json.dump(dict(note='C = c_up(new)-c_up(old)+c_down(new)-c_down(old); S = sum of the four; checked C == forecasts.json', exchanges=out), open(f'{R}/p3_forecasts.json', 'w'), indent=1)
    print('ok', len(out))
if __name__ == '__main__' and sys.argv[1] == 'fc': fc()

# ---------------- stage run ----------------
def jsdv(ia, pa, ib, pb):
    """vectorised JSD over union support of two top-20 sets (ids unique per row assumed, checked in run)."""
    eq = ia[:, :, None] == ib[:, None, :]
    pb_a = (eq * pb[:, None, :]).sum(2); pa_b = (eq * pa[:, :, None]).sum(1)
    def t(p, q):
        k = p > 0; return np.where(k, p * np.log(np.where(k, 2 * p / np.where(k, p + q, 1), 1)), 0).sum(1)
    return 0.5 * (t(pa, pb_a) + t(pb, pa_b))
O = '/SSD/actquant_rloop/E-0152/out'
def L(tag, w):
    z = np.load(f'{O}/{tag}/d{w:02d}.npz'); return z['ids'], z['probs'].astype(np.float64)
def uniq(ids): s = np.sort(ids, 1); return bool((s[:, 1:] != s[:, :-1]).all())
def rank(v):
    from scipy.stats import rankdata; return rankdata(v)
def sp(a, b):
    if np.std(a) == 0 or np.std(b) == 0: return np.nan
    return float(np.corrcoef(rank(a), rank(b))[0, 1])
def run():
    rng = np.random.default_rng(1523); NB = 14; NX = 24
    fcj = json.load(open(f'{R}/p3_forecasts.json'))['exchanges']
    fore = {}
    for n in ('eq8_2K', 'eq8_4K', 'clean_s0'):
        fore[f'{n}_C'] = np.array([r[n]['C'] for r in fcj]); fore[f'{n}_S'] = np.array([r[n]['S'] for r in fcj])
    fore['rival_width_energy'] = np.array([r['rival_width_energy'] for r in fcj], float); fore['rival_min_layer'] = np.array([r['rival_min_layer'] for r in fcj], float)
    Mt = np.zeros((2, NX, 14336)); Dt = np.zeros_like(Mt); chk = {}
    for w in (0, 1):
        Rr = L('ref', w); A = L('base', w)
        assert Rr[0].shape == A[0].shape == (14336, 20)
        assert uniq(Rr[0]) and uniq(A[0])
        JAR = jsdv(*A, *Rr); chk[f'JSD(A,A) max doc{w}'] = float(np.abs(jsdv(*A, *A)).max())
        Bs = [L(f'x{n:02d}', w) for n in range(NX)]
        assert all(b[0].shape == (14336, 20) and uniq(b[0]) for b in Bs)
        JB = [jsdv(*Bs[n], *Rr) for n in range(NX)]
        Mt[w] = [jsdv(*Bs[n], *A) for n in range(NX)]; Dt[w] = [JB[n] - JAR for n in range(NX)]
        # Hilbert check on 200 random tokens: Gram form with a third origin point O3 (next exchange), independent of the identity
        idx = rng.choice(14336, 200, replace=False); sub = lambda d: (d[0][idx], d[1][idx]); err = 0.
        for n in range(NX):
            O3 = sub(Bs[(n + 1) % NX]); a, b, r = sub(A), sub(Bs[n]), sub(Rr)
            J = lambda x, y: jsdv(*x, *y); g = lambda x, y: 0.5 * (J(x, O3) + J(y, O3) - J(x, y))
            P_gram = 2 * (g(a, b) - g(a, a) - g(r, b) + g(r, a))     # 2<A-R, B-A> with origin O3
            P_id = Dt[w][n][idx] - Mt[w][n][idx]
            err = max(err, float(np.abs(P_gram - P_id).max()))
        chk[f'max|P_gram - (D-M)| doc{w}'] = err
        del Bs
    P = Dt - Mt
    chk['min M'] = float(Mt.min())
    # D vs scores.json
    sc = json.load(open(f'{R}/scores.json'))['table'][0]['mean_dJSD']
    Dm = Dt.reshape(2, NX, NB, 1024).mean(3).mean((0, 2)); chk['max|D mean - scores.json|'] = float(np.abs(Dm - np.array(sc)).max())
    print(chk)
    assert chk['min M'] >= -1e-12 and max(v for k, v in chk.items() if 'JSD(A,A)' in k or 'P_gram' in k) < 1e-6 and chk['max|D mean - scores.json|'] < 1e-6, 'identity check failed'
    json.dump(chk, open(f'{R}/p3_checks.json', 'w'), indent=1)
    blk = lambda X: X.reshape(2, NX, NB, 1024).mean(3)          # [doc, ex, block]
    BM, BP, BD = blk(Mt), blk(P), blk(Dt)
    wins = dict(all=list(range(NB)), early=[0, 1, 2, 3], late=list(range(8, 14)))
    units = dict(doc1=[0], doc2=[1], pooled=[0, 1])
    out = dict(checks=chk, means={}, varcov={}, spearman=[], agreement={}, temporal={})
    def stat(X, un, wn):  # [ex] mean, se over blocks
        v = X[un][:, :, wins[wn]]  # [d, ex, b]
        v = v.transpose(1, 0, 2).reshape(NX, -1); return v.mean(1), v.std(1, ddof=1) / np.sqrt(v.shape[1])
    for un in units:
        for wn in wins:
            m, sm = stat(BM, units[un], wn); p, sp_ = stat(BP, units[un], wn); d, sd = stat(BD, units[un], wn)
            out['means'][f'{un}|{wn}'] = dict(M_mean=float(m.mean()), P_mean=float(p.mean()), D_mean=float(d.mean()), M=m.tolist(), P=p.tolist(), D=d.tolist(), M_se=sm.tolist(), P_se=sp_.tolist(), D_se=sd.tolist())
            cov = lambda a, b: float(np.cov(a, b)[0, 1])
            vc = dict(VarD=float(d.var(ddof=1)), VarM=float(m.var(ddof=1)), VarP=float(p.var(ddof=1)), CovMP=cov(m, p))
            vc['VarM+VarP+2Cov'] = vc['VarM'] + vc['VarP'] + 2 * vc['CovMP']
            vc['cov_forecast'] = {k: dict(CovCD=cov(f, d), CovCM=cov(f, m), CovCP=cov(f, p)) for k, f in fore.items()}
            out['varcov'][f'{un}|{wn}'] = vc
            rows = []
            for k, f in fore.items():
                for tn, t in (('M', m), ('D', d), ('P', p)):
                    r = sp(f, t); bs = []
                    for _ in range(4000):
                        i = rng.integers(0, NX, NX); x = sp(f[i], t[i])
                        if x == x: bs.append(x)
                    # permutation p-value
                    pm = np.array([sp(f, t[rng.permutation(NX)]) for _ in range(4000)])
                    pv = float((np.sum(np.abs(pm) >= abs(r) - 1e-12) + 1) / (len(pm) + 1))
                    rows.append(dict(unit=un, window=wn, forecast=k, target=tn, rho=r, lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)), p=pv))
            o = np.argsort([r['p'] for r in rows]); mm = len(rows); run_max = 0
            for rank_i, j in enumerate(o):
                run_max = max(run_max, min(1, (mm - rank_i) * rows[j]['p'])); rows[j]['p_holm'] = run_max
            out['spearman'] += rows
    for wn in wins:
        a = lambda X: (stat(X, [0], wn)[0], stat(X, [1], wn)[0])
        out['agreement'][wn] = {t: sp(*a(X)) for t, X in (('M', BM), ('D', BD), ('P', BP))}
    out['temporal']['M_by_block_all_ex'] = BM.mean(1).tolist()   # [doc][block]
    out['temporal']['M_by_block_pooled'] = BM.mean((0, 1)).tolist()
    gi = [r['id'] for r in fcj if r['growth_head']]; out['temporal']['growth_ids'] = gi
    out['temporal']['M_by_block_growth_each'] = {str(i): BM[:, i].mean(0).tolist() for i in gi}
    out['temporal']['M_by_block_nongrowth'] = BM[:, [i for i in range(NX) if i not in gi]].mean((0, 1)).tolist()
    json.dump(out, open(f'{R}/p3_results.json', 'w'), indent=1)
    print('done')
if __name__ == '__main__' and sys.argv[1] == 'run': run()
