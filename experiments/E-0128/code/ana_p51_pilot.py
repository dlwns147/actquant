"""E-0128 p51 pilot analysis (cwd E-0128 on gs15): head costs (paired over 128 windows vs U_base of the same run), SE, |cost|<2SE per width, repeat agreement, sum of 8 head costs vs p47 group cost."""
import json, numpy as np, sys
P = lambda d, t: np.array(json.load(open(f'{d}/PLAN_{t}_m1000_s128.json'))['per_item_whole'], float)
U = json.load(open('p51/uplans/units_pilot.json')); base = P('p51/cells_pilot', 'U_base'); b47 = P('p47/cells', 'U_base')
print('U_base pilot vs p47: max|diff|', np.abs(base - b47).max(), 'mean', base.mean(), b47.mean())
cs = lambda d, t, b: ((lambda x: (x.mean(), x.std(ddof=1) / len(x) ** .5))(P(d, t) - b))
out = {}; heads = sorted({m['head'] for m in U.values()}, key=lambda h: [m['u'] for m in U.values() if m['head'] == h][0])
for w in (2, 4, 6, 8, 16):
    c = []; s = []
    for h in heads: m, se = cs('p51/cells_pilot', f'H_st_0_{h}_{w}', base); c.append(m); s.append(se)
    c = np.array(c); s = np.array(s); g = P('p47/cells', f'U_st_0_0_{w}') - b47; gm, gse = g.mean(), g.std(ddof=1) / len(g) ** .5
    sumw = P('p51/cells_pilot', f'H_st_0_{heads[0]}_{w}') * 0
    out[w] = dict(costs_e4=(c * 1e4).round(4).tolist(), se_e4=(s * 1e4).round(4).tolist(), frac_lt2se=float((np.abs(c) < 2 * s).mean()), frac_neg=float((c < 0).mean()), median_se_e4=float(np.median(s) * 1e4),
                  sum_heads_e4=float(c.sum() * 1e4), group_p47_e4=float(gm * 1e4), group_se_e4=float(gse * 1e4), sum_se_e4=float(np.sqrt((s ** 2).sum()) * 1e4))
    print(w, json.dumps(out[w]))
rep = {}
for r in ('rep1', 'rep2'):
    try:
        for t in open('p51/pilot_rep.txt').read().split():
            a = cs('p51/cells_pilot', t, base)[0]; b = cs(f'p51/cells_{r}', t, P(f'p51/cells_{r}', 'U_base') if False else base)[0]
            rep.setdefault(t, {})[r] = (a * 1e4, b * 1e4, float(np.abs(P('p51/cells_pilot', t) - P(f'p51/cells_{r}', t)).max()))
    except FileNotFoundError as e: print('missing', e)
print(json.dumps(rep, indent=1)); json.dump(dict(out=out, rep=rep), open('p51/pilot_result.json', 'w'), indent=1)
