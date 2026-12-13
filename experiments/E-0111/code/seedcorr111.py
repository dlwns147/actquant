"""E-0111 exec_4: within-item seed correlation of the paired contrast and the recomputed projected half-width. Run when seeds 0 and 1 are scored (BEFORE seed 2 is scored).
python seedcorr111.py --units U.jsonl[,..] --cov cov111.json --out seedcorr.json [--n-target 556]
Contrasts: LS, LSP_pm minus each of K3S5 / K2 / PK on MATH A0 8-16K items having k=0 and k=1 in both arms. Reports corr(d_k0, d_k1), per-item SD of one seed,
projected SD of the s-seed mean = SD1 * sqrt((1 + (s-1) rho) / s), SE = SD / sqrt(n), 95 % half-width = 1.96 SE (no selection widening, no adjustment)."""
import argparse, json, math, collections, numpy as np
ap = argparse.ArgumentParser(); ap.add_argument('--units'); ap.add_argument('--cov'); ap.add_argument('--out'); ap.add_argument('--n-target', type=int, default=556); a = ap.parse_args()
cov = json.load(open(a.cov)); v = collections.defaultdict(dict)
for f in a.units.split(','):
    for l in open(f):
        u = json.loads(l)
        if u['set'] == 'pm' and u['id'] in cov and 8192 <= cov[u['id']]['a0_len'] < 16384 and u.get('k', 0) in (0, 1): v[(u['arm'], u['id'])][u.get('k', 0)] = u['value']
ids = sorted({i for (_, i) in v}); out = {}
for c in ('LS', 'LSP_pm'):
    for b in ('K3S5', 'K2', 'PK'):
        it = [i for i in ids if all(len(v.get((x, i), {})) == 2 for x in (c, b))]
        if len(it) < 10: out[f'{c}-{b}'] = dict(n=len(it), note='too few'); continue
        d = np.array([[v[(c, i)][k] - v[(b, i)][k] for k in (0, 1)] for i in it]); rho = float(np.corrcoef(d[:, 0], d[:, 1])[0, 1]); sd1 = float(d.std(0, ddof=1).mean())
        r = {}
        for s in (2, 3):
            sd = sd1 * math.sqrt((1 + (s - 1) * rho) / s); r[f'seeds{s}'] = dict(sd=sd, se_at_n_target=sd / math.sqrt(a.n_target), half_width=1.96 * sd / math.sqrt(a.n_target))
        out[f'{c}-{b}'] = dict(n=len(it), rho=rho, sd_one_seed=sd1, **r)
json.dump(out, open(a.out, 'w'), indent=1); print(json.dumps(out, indent=1))
