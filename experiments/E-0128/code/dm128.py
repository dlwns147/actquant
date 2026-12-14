"""E-0128 p3b: for every already measured plan A (plans_p2 + tok16 cells; E-0124 plans, K3-fp32, K3-S20) write the DP-v1 front plan with the lowest predicted cost at f2' <= f2(A), f3' <= f3(A)
-> <out>/dm_<A>.json (same-evaluator measurement then answers 'does A dominate the DP front point at its bytes').  usage: python3 dm128.py <out dir>"""
import sys, os, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E, dp128 as P, dom128h as H
out = sys.argv[1]; os.makedirs(out, exist_ok=True); E.set_ring(P.os.path.join(P.HERE, 'reservation.json')); rank = E.load_rank(os.path.join(P.RES, 'calib128.npz'))
z = np.load(os.path.join(P.RES, 'costs_v1.npz')); r = P.run(z['kv'], z['st'], rank, None); n = 0; seen = {}
for f in sorted(glob.glob(os.path.join(P.RES, 'p3b', 'plans_p2', '*.json'))):
    nm = os.path.basename(f)[:-5]
    if not os.path.exists(os.path.join(P.RES, 'p3b', 'tok16', nm + '.json')): continue
    f2, f3 = H.f23(json.load(open(f))); ok = (r['f2'] <= f2) & (r['f3'] <= f3)
    i = int(np.flatnonzero(ok)[np.argmin(r['cost'][ok])]); d = E.plan_json(P.X_of(r, i), rank); d.update(cost=float(r['cost'][i]), idx=i, id='dm_' + nm, for_plan=nm, A_f2=f2, A_f3=f3)
    json.dump(d, open(os.path.join(out, f'dm_{nm}.json'), 'w')); n += 1
print('wrote', n)
