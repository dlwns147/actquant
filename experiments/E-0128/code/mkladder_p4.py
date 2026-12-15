"""E-0128 p4 mkladder_p4 (login node, numpy): results/p4/ladder.json -> results/p4/plans/m<M>_s<k>.json (enc128 plan json per stage) + results/p4/lad_m<M>.json
(T list = switch lengths, plan tags). Then, in aqrl_main (torch): python mkrun128.py <calib118.pt> <out> m96_s0=<json> ... -> kv_<tag>.json, plan_<tag>.pt, runs.json."""
import json, os, sys
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); import enc128 as E
RES = os.path.join(HERE, '..', 'results'); E.set_ring(os.path.join(HERE, 'reservation.json')); rank = E.load_rank(os.path.join(RES, 'calib128.npz'))
lad = json.load(open(os.path.join(RES, 'p4', 'ladder.json'))); os.makedirs(os.path.join(RES, 'p4', 'plans'), exist_ok=True)
for M, st in lad.items():
    st = [s for s in st if not s.get('infeasible')]; tags = []
    for k, s in enumerate(st):
        x = np.array(s['x']); d = E.plan_json(x, rank); d.update(cost=s['cost'], id=f"m{M}_s{k}")
        json.dump(d, open(os.path.join(RES, 'p4', 'plans', f'm{M}_s{k}.json'), 'w')); tags.append(f'm{M}_s{k}')
    T = [s['T'] for s in st[1:]]
    # ledger: every stage must fit M from its switch length to the next one's
    for k, s in enumerate(st):
        x = np.array(s['x']); t0 = 1024 if k == 0 else st[k]['T']; t1 = st[k + 1]['T'] if k + 1 < len(st) else None
        assert E.total(x, max(t1 if t1 else t0, 128)) <= float(M) * 1e6, (M, k, t1)
    json.dump(dict(M=float(M), T=T, tags=tags, f2=[E.f2(np.array(s['x'])) for s in st], f3=[E.f3(np.array(s['x'])) for s in st]), open(os.path.join(RES, 'p4', f'lad_m{M}.json'), 'w'))
    print(M, len(st), 'stages, T', T)
