"""E-0128: write inbox JSON jobs from encodings. usage: python3 mkplans128.py <out inbox dir> <calib128.npz> <reservation.json> name=spec ...   spec: z (all level 0), r<seed> (random), c<kv>_<state> (uniform levels)"""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
out, calib, res = sys.argv[1:4]; E.set_ring(res); rank = E.load_rank(calib); lo, hi = E.bounds(); os.makedirs(out, exist_ok=True)
for a in sys.argv[4:]:
    name, spec = a.split('=')
    if spec == 'z': x = np.zeros(E.NX, int)
    elif spec[0] == 'r': x = np.random.default_rng(int(spec[1:])).integers(lo, hi + 1)
    else: kv, st = map(int, spec[1:].split('_')); x = np.array([kv] * 16 + [st] * 96)
    json.dump(dict(id=name, W=E.kv_widths(x), state_bits=E.state_bits(x, rank).tolist(), x=[int(v) for v in x]), open(f'{out}/{name}.json', 'w'))
    print(name, 'f2', E.f2(x), 'f3', E.f3(x))
