"""E-0111 exec_5: VARIANCE TERMS ONLY for the lock rule (no contest point estimate is printed or stored).
python varhw111.py --units per_unit.jsonl --cov cov111.json --out varhw.json [--B 4000]
For each switch policy c in {LS, LSP_pm}: within-item seed correlation of d = c - b (b in K3S5, K2, PK), per-item SD (one seed), then the whole-item bootstrap
selection-aware 95 % half-width of (c - best incumbent re-selected per draw) for the comparison set given, unadjusted and with the external A0-screen adjustment
(analysis111.boot with theta_ext, same construction as analysis111.read), at the measured n and projected to 3 seeds / the final n (SE ~ sqrt(var factor / n))."""
import argparse, json, math, sys, numpy as np
sys.path.insert(0, __file__.rsplit('/', 1)[0]); import analysis111 as A
ap = argparse.ArgumentParser(); ap.add_argument('--units'); ap.add_argument('--cov'); ap.add_argument('--out'); ap.add_argument('--B', type=int, default=4000); ap.add_argument('--n-final', type=int, default=556); a = ap.parse_args()
cov = json.load(open(a.cov)); units = [json.loads(l) for l in open(a.units)]
units = [u for u in units if u['set'] == 'pm' and u['id'] in cov and 8192 <= cov[u['id']]['a0_len'] < 16384 and u['contest'] == 'math']
ids = sorted({u['id'] for u in units}); out = dict(n_ids_pm_8_16k=len(ids))
def vf(s, rho): return (1 + (s - 1) * rho) / s
for c in ('LS', 'LSP_pm'):
    for cs_name, cs in (('static{K3S5,K2}', ['K3S5', 'K2']), ('all{K3S5,K2,PK}', ['K3S5', 'K2', 'PK'])):
        A.INC = cs; arms = [c] + cs
        keep, drop, Y = A.item_matrix(units, arms, ids, seeds=(0, 1))
        n = len(keep); r = dict(n=n)
        if n < 30: out[f'{c}|{cs_name}'] = dict(n=n, note='too few'); continue
        # seed correlation per contrast, one-seed SD
        per = {}
        for b in cs:
            _, _, Y1 = A.item_matrix(units, [c, b], keep, seeds=(0,)); _, _, Y2 = A.item_matrix(units, [c, b], keep, seeds=(1,))
            d0 = Y1[0] - Y1[1]; d1 = Y2[0] - Y2[1]; rho = float(np.corrcoef(d0, d1)[0, 1]); sd1 = float((d0.std(ddof=1) + d1.std(ddof=1)) / 2)
            per[b] = dict(rho=rho, sd_one_seed=sd1)
        r['contrasts'] = per
        X = np.array([[float(cov[i]['a0_correct']), cov[i]['a0_len'] / 16384] for i in keep]); ya0 = X[:, 0]
        g = A.ols(ya0[None, :], X[:, 1:2])[0]; th = np.array([[0.0, g[0]] for _ in arms]); mu = X.mean(0)
        for nm, kw in (('unadjusted', {}), ('external_adjusted', dict(X=X, theta=th, mu=mu))):
            b2 = A.boot(Y, arms, c, a.B, np.random.default_rng(7), **kw)
            h2 = b2['half']; rho_w = max(per[b]['rho'] for b in cs)  # worst (largest) rho: fewer gains from extra seeds
            # project: seeds 2 -> 3 with the measured rho of the contrast vs the largest-SD comparator; n -> n_final
            bb = max(cs, key=lambda b: per[b]['sd_one_seed']); rho = per[bb]['rho']
            f3 = math.sqrt(vf(3, rho) / vf(2, rho)); fn = math.sqrt(n / a.n_final)
            r[nm] = dict(half_2seeds_at_n=h2, se=b2['se'], half_3seeds_at_n=h2 * f3, half_3seeds_final_n=h2 * f3 * fn, half_2seeds_final_n=h2 * fn, proj_rho_used=rho, proj_vs=bb, picks_frac={k: v / a.B for k, v in b2['picks'].items()})
        out[f'{c}|{cs_name}'] = r
json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))
