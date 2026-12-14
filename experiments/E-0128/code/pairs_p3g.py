"""E-0128 p3g: 24 designed pair plans (+3 repeat plans for noise) -> inbox JSON (eval128 format). usage: python3 pairs_p3g.py <inbox dir>
Units = enc128 group index u (0..15 KV: 2l+k, 16..111 state: 16+4j+g); option = index into KVB (2 = 2 bit) / SWL (5 = 2 bit, 4 = 4 bit). Singles come from costs_v1.npz (kv_raw / st_raw)."""
import sys, os, json
import numpy as np
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
E.set_ring(H + '/code/reservation.json'); rank = E.load_rank(H + '/results/calib128.npz')
S = lambda g, o=5: (16 + g, o); K = lambda g: (g, 2)
PAIRS = {  # class -> list of ((u, o), (u', o'))
 'kv_st': [(K(8), S(44)), (K(15), S(32)), (K(6), S(40)), (K(4), S(56)), (K(7), S(52)), (K(10), S(20)), (K(8), S(1)), (K(15), S(49)), (K(6), S(4))],
 'st_st_same': [(S(44), S(45)), (S(32), S(33)), (S(40), S(41)), (S(56), S(57)), (S(52), S(53)), (S(0, 4), S(1)), (S(36), S(37))],
 'st_st_diff': [(S(44), S(32)), (S(40), S(56)), (S(52), S(20)), (S(40), S(44)), (S(1), S(56))],
 'kv_kv': [(K(8), K(9)), (K(14), K(15)), (K(6), K(7)), (K(4), K(12))]}
if __name__ == '__main__':
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); meta = []
    def put(name, units):
        x = np.zeros(E.NX, int)
        for u, o in units: x[u] = o
        json.dump(dict(id=name, W=E.kv_widths(x), state_bits=E.state_bits(x, rank).tolist(), x=[int(v) for v in x]), open(f'{out}/{name}.json', 'w'))
    for c, L in PAIRS.items():
        for i, (a, b) in enumerate(L): n = f'pr_{c}_{i}'; put(n, [a, b]); meta.append(dict(id=n, cls=c, a=list(a), b=list(b)))
    put('rep_base', []); put('rep_kv8', [K(8)]); put('rep_st44', [S(44)])
    json.dump(meta, open(out + '/pairs_meta.json.txt', 'w')); print(len(meta), 'pairs')
