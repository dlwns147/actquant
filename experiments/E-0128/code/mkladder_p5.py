"""E-0128 p5: results/p5/ladder_v2.json -> results/p5/plans/m<M>_s<k>.json + lad_m<M>.json (same format as p4). Also the static stage-0 / K3-LS20-like plans are not made here."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import enc128 as E
RES = os.path.join(HERE, '..', 'results'); E.set_ring(os.path.join(HERE, 'reservation.json')); rank = E.load_rank(os.path.join(RES, 'calib128.npz'))
O = os.path.join(RES, 'p5'); lad = json.load(open(os.path.join(O, 'ladder_v2.json'))); os.makedirs(os.path.join(O, 'plans'), exist_ok=True)
for M, st in lad.items():
    st = [s for s in st if not s.get('infeasible')]; tags = []
    for k, s in enumerate(st):
        x = np.array(s['x']); d = E.plan_json(x, rank); d.update(cost=s['cost'], id=f"m{M}_s{k}")
        json.dump(d, open(os.path.join(O, 'plans', f'm{M}_s{k}.json'), 'w')); tags.append(f'm{M}_s{k}')
    T = [s['T'] for s in st[1:]]
    for k, s in enumerate(st):
        x = np.array(s['x']); t1 = st[k + 1]['T'] if k + 1 < len(st) else None
        assert E.total(x, max(t1 if t1 else 1024, 128)) <= float(M) * 1e6, (M, k, t1)
    json.dump(dict(M=float(M), T=T, tags=tags, f2=[E.f2(np.array(s['x'])) for s in st], f3=[E.f3(np.array(s['x'])) for s in st]), open(os.path.join(O, f'lad_m{M}.json'), 'w'))
    print(M, len(st), 'stages, T', T)
