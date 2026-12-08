# E-0041 secondary diagnostic: edit-distance structure of each round's children relative to the entering tight-cap and
# larger-cap incumbents and to the nearest prior row. Reuses the E-0041 runner's loading/encoding (no scores used).
import os, sys, json, numpy as np
sys.path.insert(0, '.'); sys.path.insert(0, 'tests/rloop')
import cross_cap_repair_replay as R
import csv
OUT = '/home1/leesangjun/SJ/actquant/rloop/experiments/E-0041/results'
caps = [r['budget'] for r in csv.DictReader(open(R.CSV))]
res = {}
rows = []
for nm in R.ARCHIVES:
    D = R.load_archive(nm, caps, None)
    X, B, J, bnd = D['X'], D['B'], D['J'], D['bnd']
    kinds = np.array([n.split('.')[0] for n in D['names']])
    agg = {}
    for k in range(1, D['R'] + 1):
        lo, hi = bnd[k - 1], bnd[k]
        Xc = X[lo:hi]
        # nearest prior row (any)
        dmin = np.array([(X[:lo] != x).sum(1).min() for x in Xc])
        for t in R.TARGET_CAPS:
            L = caps[caps.index(t) + 1]
            okT = [i for i in range(lo) if R.cap_bytes_ok(B[i], t)]; okL = [i for i in range(lo) if R.cap_bytes_ok(B[i], L)]
            pT = min(okT, key=lambda i: (J[i], i)); pL = min(okL, key=lambda i: (J[i], i))
            dT = (Xc != X[pT]).sum(1); dL = (Xc != X[pL]).sum(1)
            rows.append({'archive': nm, 'round': k, 'target_cap_gib': t, 'min_dist_tight_parent': int(dT.min()),
                         'median_dist_tight_parent': float(np.median(dT)), 'min_dist_larger_parent': int(dL.min()),
                         'median_dist_larger_parent': float(np.median(dL)), 'parent_hamming': int((X[pT] != X[pL]).sum()),
                         'min_dist_any_prior': int(dmin.min()), 'median_dist_any_prior': float(np.median(dmin)),
                         'n_children_dist1_any_prior': int((dmin == 1).sum()), 'n_children': int(hi - lo)})
    r = [x for x in rows if x['archive'] == nm]
    res[nm] = {t: {'rounds': sum(x['target_cap_gib'] == t for x in r),
                   'min_over_rounds_dist_tight_parent': min(x['min_dist_tight_parent'] for x in r if x['target_cap_gib'] == t),
                   'min_over_rounds_dist_larger_parent': min(x['min_dist_larger_parent'] for x in r if x['target_cap_gib'] == t),
                   'median_of_round_min_dist_tight': float(np.median([x['min_dist_tight_parent'] for x in r if x['target_cap_gib'] == t])),
                   'median_of_round_min_dist_larger': float(np.median([x['min_dist_larger_parent'] for x in r if x['target_cap_gib'] == t])),
                   'median_parent_hamming': float(np.median([x['parent_hamming'] for x in r if x['target_cap_gib'] == t]))}
               for t in R.TARGET_CAPS}
    rr = [x for x in r if x['target_cap_gib'] == R.TARGET_CAPS[0]]
    res[nm]['children_total'] = sum(x['n_children'] for x in rr)
    res[nm]['children_dist1_any_prior'] = sum(x['n_children_dist1_any_prior'] for x in rr)
    res[nm]['min_dist_any_prior_over_all'] = min(x['min_dist_any_prior'] for x in rr)
    res[nm]['median_of_round_median_dist_any_prior'] = float(np.median([x['median_dist_any_prior'] for x in rr]))
    print(nm, json.dumps(res[nm]), flush=True)
with open(f'{OUT}/distance_diag_rows.jsonl', 'w') as f:
    for x in rows: f.write(json.dumps(x) + '\n')
json.dump(res, open(f'{OUT}/distance_diag_summary.json', 'w'), indent=1)
