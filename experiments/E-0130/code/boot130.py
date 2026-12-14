"""E-0130: paired item bootstrap of the modeled req/s ratios (K3 family, B = 128, scenarios engine / device). Resamples the 120 k=0 items (same items for all arms).
usage: python3 boot130.py bench130.json sim_in_k0.json out.json [n_boot]"""
import sys, json, random
import numpy as np
sys.argv = [sys.argv[0], sys.argv[1], sys.argv[2], 'x'] + sys.argv[3:]
import sim130 as S
out = sys.argv[4]; nb = int(sys.argv[5]) if len(sys.argv) > 5 else 40
R = json.load(open(sys.argv[2])); arms = ['K3-fp32', 'K3-ALL16', 'K3-S20']
ids = None
# rows were saved in the same item order? align by index (all arms sorted by (id) in the pu files for k=0? not guaranteed) -> resample indices independently per arm is NOT paired; use ids file
ids = json.load(open(sys.argv[2].replace('sim_in_k0', 'sim_ids_k0')))
res = []
rng = random.Random(1)
for b in range(nb):
    pick = [rng.randrange(120) for _ in range(120)]; row = {}
    for scen in ('engine', 'device'):
        r = {}
        for a in arms:
            byid = {i: x for i, x in zip(ids[a], R['reqs'][a])}
            reqs = [tuple(byid[ids['items'][j]]) for j in pick]
            r[a] = S.run(reqs, {'fp32': 'R32', 'ALL16': 'R16', 'S20': 'J'}[a.split('-')[1]], 128, scen, R['c_prof'], R['t_pref_s'], 0.14, passes=6, seed=b)
        row[scen] = dict(J_over_R32=r['K3-S20']['req_per_s'] / r['K3-fp32']['req_per_s'], J_over_R16=r['K3-S20']['req_per_s'] / r['K3-ALL16']['req_per_s'], R16_over_R32=r['K3-ALL16']['req_per_s'] / r['K3-fp32']['req_per_s'])
    res.append(row)
summ = {}
for scen in ('engine', 'device'):
    for k in ('J_over_R32', 'J_over_R16', 'R16_over_R32'):
        v = np.array([r[scen][k] for r in res]); summ[f'{scen}|{k}'] = dict(mean=round(float(v.mean()), 3), lo=round(float(np.percentile(v, 2.5)), 3), hi=round(float(np.percentile(v, 97.5)), 3), p_ge_115=round(float((v >= 1.15).mean()), 3), p_ge_105=round(float((v >= 1.05).mean()), 3))
json.dump(summ, open(out, 'w'), indent=1); print(json.dumps(summ, indent=1))
