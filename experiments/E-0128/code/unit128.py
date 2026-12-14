"""E-0128 p3 unit128: v1 costs from single-unit perturbation plans (start x = 0 = KV 4/4 bit, all state fp32) evaluated by fast128 (cells/<id>.json key 'last512').
  mk  : python3 unit128.py mk <inbox dir> <calib128.npz> <reservation.json>   -> base + 16*2 KV + 96*5 state plans (u_kv<g>_<o>, u_st<g>_<o>, base)
  col : python3 unit128.py col <cells dir> <out.npz> [--noise-clamp]            -> kv [16,3] (widths 4,3,2), st [96,6] (32,16,8,6,4,2) = max(0, JSD(unit) - JSD(base)); option 0 = 0
"""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
if sys.argv[1] == 'mk':
    out, calib, res = sys.argv[2:5]; E.set_ring(res); rank = E.load_rank(calib); os.makedirs(out, exist_ok=True); n = 0
    def put(name, x):
        json.dump(dict(id=name, W=E.kv_widths(x), state_bits=E.state_bits(x, rank).tolist(), x=[int(v) for v in x]), open(f'{out}/{name}.json', 'w'))
    put('u_base', np.zeros(E.NX, int)); n += 1
    for g in range(16):
        for o in (1, 2): x = np.zeros(E.NX, int); x[g] = o; put(f'u_kv{g}_{o}', x); n += 1
    for g in range(96):
        for o in range(1, 6): x = np.zeros(E.NX, int); x[16 + g] = o; put(f'u_st{g}_{o}', x); n += 1
    print('wrote', n, 'plans to', out)
else:
    cells, out = sys.argv[2:4]; base = json.load(open(f'{cells}/u_base.json'))['last512']; kv = np.zeros((16, 3)); st = np.zeros((96, 6)); raw = []; miss = 0
    def get(n):
        global miss
        f = f'{cells}/{n}.json'
        if not os.path.exists(f): miss += 1; return None
        return json.load(open(f))['last512'] - base
    for g in range(16):
        for o in (1, 2):
            d = get(f'u_kv{g}_{o}'); kv[g, o] = np.nan if d is None else d
    for g in range(96):
        for o in range(1, 6):
            d = get(f'u_st{g}_{o}'); st[g, o] = np.nan if d is None else d
    raw = np.concatenate([kv[:, 1:].ravel(), st[:, 1:].ravel()]); print('missing', miss, 'negative deltas', int((raw < 0).sum()), 'of', len(raw), 'base JSD', base)
    np.savez(out, kv=np.maximum(kv, 0), st=np.maximum(st, 0), kv_raw=kv, st_raw=st, base=base)
