"""E-0162 p1 step 4: contest sizes. Formulas of E-0157 p1 step 6 / E-0159 p1 section 5: SE^2 = vb/n + vw/(n*s); simultaneous half-width = z*SE, z = z_{1-0.05/(2m)} for m planned comparisons;
power for a true difference d = Phi(d/SE - z); minimal detectable difference at 80 % = (z + 0.8416) * SE. Variances (per-item-seed, in unit^2) are the E-0159 p1 proxies. CPU only.
usage: python design162.py <class162_summary.json> <out.json>"""
import json, sys
from statistics import NormalDist
N = NormalDist(); Phi = N.cdf
V = dict(math=dict(low=(0.0046, 0.2062), high=(0.0360, 0.2049), gga=(0.0328, 0.1604)), zebra=dict(low=(0.0079, 0.2208), high=(0.0184, 0.2715), gga=(0.0052, 0.1139)))
CM, CZ, RULER7 = 0.00133, 0.00196, 0.96      # GPU-h per item-seed-plan (E-0159 p1 section 5); RULER-hard for seven plans
def se(task, p, n, s): vb, vw = V[task][p]; return (vb / n + vw / (n * s)) ** 0.5 * 100      # points
def zc(m): return N.inv_cdf(1 - 0.05 / (2 * m))
def power(d, S, z): return Phi(d / S - z)
def mdd(S, z): return (z + 0.8416) * S
res = {}
setsz = {'A': 1104, 'B': 1314, 'Bplus': 1524}
def mdesigns(arms, comps, tgt, setn):
    z = zc(comps); out = []
    for n in range(60, setn + 1, 30):
        for s in range(1, 13):
            row = dict(n=n, s=s, gpuh=round(CM * arms * n * s, 2))
            row['hw_ab'] = round(z * se('math', 'high', n, s), 2); row['hw_parent'] = round(z * se('math', 'low', n, s), 2); row['hw_gga'] = round(z * se('math', 'gga', n, s), 2)
            row['pow_ab4'] = round(power(4, se('math', 'high', n, s), z), 3)
            row['pow_cHX3_low'] = round(power(3, se('math', 'low', n, s), z), 3); row['pow_cHX3_high'] = round(power(3, se('math', 'high', n, s), z), 3)
            out.append(row)
    return out, z
for arms, comps, name in [(7, 5, 'seven'), (4, 3, 'four')]:
    for sk, setn in setsz.items():
        rows, z = mdesigns(arms, comps, None, setn)
        for case, cond in [('mixed', lambda r: r['pow_ab4'] >= .8 and (r['pow_cHX3_low'] >= .8 or arms == 4)), ('high', lambda r: r['pow_ab4'] >= .8 and (r['pow_cHX3_high'] >= .8 or arms == 4))]:
            ok = sorted([r for r in rows if cond(r)], key=lambda r: r['gpuh'])
            res[f'math_{name}_{sk}_{case}'] = dict(z=round(z, 3), set_size=setn, cheapest=ok[:3], max_supply_rows=[r for r in rows if r['n'] == (setn // 30) * 30 and r['s'] in (3, 4, 5, 6, 8)])
# at fixed shapes the PI plan named: 480 x 4 and 480 x 8, 960 x 3, 1,080 x 3 (seven arms)
z7 = zc(5); fixed = []
for n, s in [(480, 4), (480, 8), (600, 5), (960, 3), (960, 4), (1080, 3), (1104, 3), (1104, 4), (1314, 3), (1314, 4), (1524, 3)]:
    fixed.append(dict(n=n, s=s, gpuh7=round(CM * 7 * n * s, 2), hw_ab=round(z7 * se('math', 'high', n, s), 2), hw_cHX_low=round(z7 * se('math', 'low', n, s), 2), hw_cHX_high=round(z7 * se('math', 'high', n, s), 2),
                      pow_ab4=round(power(4, se('math', 'high', n, s), z7), 3), pow_cHX3_low=round(power(3, se('math', 'low', n, s), z7), 3), pow_cHX3_high=round(power(3, se('math', 'high', n, s), z7), 3)))
res['math_fixed_seven'] = fixed
zz = []
for n in (26, 120, 186, 240, 360, 546):
    for s in (2, 4, 6, 8):
        for arms, comps in ((7, 5), (4, 3)):
            z = zc(comps)
            zz.append(dict(arms=arms, n=n, s=s, gpuh=round(CZ * arms * n * s, 2), hw_parent=round(z * se('zebra', 'low', n, s), 2), hw_ab=round(z * se('zebra', 'high', n, s), 2), hw_gga=round(z * se('zebra', 'gga', n, s), 2),
                           mdd_parent=round(mdd(se('zebra', 'low', n, s), z), 2), mdd_ab=round(mdd(se('zebra', 'high', n, s), z), 2), mdd_gga=round(mdd(se('zebra', 'gga', n, s), z), 2)))
res['zebra'] = zz
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for k in res:
    if k.startswith('math_') and k != 'math_fixed_seven': print(k, 'z', res[k]['z'], 'cheapest', [(r['n'], r['s'], r['gpuh'], r['pow_ab4'], r['pow_cHX3_low'], r['pow_cHX3_high']) for r in res[k]['cheapest']])
for r in fixed: print(r)
