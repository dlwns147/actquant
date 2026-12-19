"""E-0164 step 5: variances of the paired differences DP-GGA579 and DP-STEP579 from E-0156 acc156 (120 items x seeds 0-3 per contest), sizes for a 4-point
difference at 80 % power (two-sided alpha 0.05 per comparison; also Bonferroni z for 2 comparisons), GPU-h. CPU only."""
import json, math, collections, sys
A = '/SSD/actquant_rloop/E-0156/acc156'
def load(contest, arm):
    d = {}
    for ks in ('k01', 'k23'):
        for l in open(f'{A}/pu_{contest}_{arm}_{ks}.jsonl'):
            r = json.loads(l); d[(r['id'], r['k'])] = float(r['value']) if 'value' in r else (0.0 if r.get('hit_cap') else float(r['exact']))
    return d
Z = {0.05: 1.959964, 0.025: 2.241403}; ZB = 0.841621
out = {}
for contest in ('math', 'zebra'):
    D = {a: load(contest, a + '579') for a in ('DP', 'GGA', 'STEP')}
    ids = sorted({i for i, k in D['DP']}); seeds = sorted({k for i, k in D['DP']})
    acc = {a: sum(D[a].values()) / len(D[a]) for a in D}
    for other in ('GGA', 'STEP'):
        d = {(i, k): D['DP'][(i, k)] - D[other][(i, k)] for (i, k) in D['DP'] if (i, k) in D[other]}
        its = sorted({i for i, k in d}); S = len(seeds)
        mean = sum(d.values()) / len(d)
        im = {i: sum(d[(i, k)] for k in seeds if (i, k) in d) / S for i in its}
        # one-way random effects: within-item seed variance and between-item variance of the item mean
        sw = sum(sum((d[(i, k)] - im[i]) ** 2 for k in seeds) for i in its) / (len(its) * (S - 1))
        vm = sum((im[i] - mean) ** 2 for i in its) / (len(its) - 1)
        sb = max(vm - sw / S, 0.0)
        res = dict(n_items=len(its), seeds=S, acc_DP=acc['DP'], acc_other=acc[other], mean_diff=mean, var_within_seed=sw, var_between_item=sb, var_item_mean_S=vm)
        for alpha, name in ((0.05, 'a05'), (0.025, 'a025')):
            z = Z[alpha]
            for s in (1, 2, 3, 4, 5, 8):
                v = sb + sw / s     # variance of one item's s-seed mean difference
                n = (z + ZB) ** 2 * v / 0.04 ** 2
                res[f'items_{name}_s{s}'] = math.ceil(n)
        out[f'{contest}_DP-{other}'] = res
json.dump(out, open('/SSD/actquant_rloop/E-0164/results/power164.json', 'w'), indent=1)
for k, v in out.items(): print(k, {a: (round(b, 4) if isinstance(b, float) else b) for a, b in v.items()})
