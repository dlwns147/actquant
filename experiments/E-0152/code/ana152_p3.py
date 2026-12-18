"""E-0152 p3. stage 'fc': frozen forecasts C and S per exchange/cost table -> results/p3_forecasts.json (no distributions touched).
stage 'run': M/P/D decomposition. numpy only. usage: python ana152_p3.py fc|run"""
import sys, os, json, numpy as np
R = '/SSD/actquant_rloop/work/rloop/experiments/E-0152/results'
WID = [2, 3, 4, 6, 8, 16, 32]
def fc():
    import torch
    E = torch.load('/SSD/actquant_rloop/E-0138/p2_E_h2048.pt', weights_only=False, map_location='cpu')['cost'].numpy().astype(float)
    F4 = torch.load('/SSD/actquant_rloop/E-0138/p2_F4_h4096.pt', weights_only=False, map_location='cpu')['cost'].numpy().astype(float)
    C0 = np.load('/SSD/actquant_rloop/work/rloop/experiments/E-0144/results/costs.npz')['clean_s0'].astype(float)
    T = {'eq8_2K': E, 'eq8_4K': F4, 'clean_s0': C0}
    ex = json.load(open(f'{R}/forecasts.json'))['exchanges']; out = []
    for e in ex:
        u, d = e['up'], e['down']; iu = u['layer'] * 32 + u['head']; idn = d['layer'] * 32 + d['head']
        lo, hi = u['w_from'], u['w_to']; r = dict(id=e['id'], group=e['group'], step=e['step'], growth_head=e['growth_head'])
        for n, t in T.items():
            c = lambda k, w: t[k, WID.index(w)]
            cun, cuo, cdn, cdo = c(iu, hi), c(iu, lo), c(idn, lo), c(idn, hi)   # up head lo->hi, down head hi->lo
            r[n] = dict(C=cun - cuo + cdn - cdo, S=cun + cuo + cdn + cdo)
        r['rival_width_energy'] = 2 * (4.0 ** -lo + 4.0 ** -hi)
        r['rival_min_layer'] = min(u['layer'], d['layer'])
        out.append(r)
    for r, e in zip(out, ex):   # check C equals forecasts.json
        for n, k in (('eq8_2K', 'eq8_2K_dcost'), ('eq8_4K', 'eq8_4K_dcost'), ('clean_s0', 'eq8_clean_s0_dcost')):
            assert abs(r[n]['C'] - e[k]) < 1e-9 * max(1, abs(e[k])), (r['id'], n, r[n]['C'], e[k])
    json.dump(dict(note='C = c_up(new)-c_up(old)+c_down(new)-c_down(old); S = sum of the four; checked C == forecasts.json', exchanges=out), open(f'{R}/p3_forecasts.json', 'w'), indent=1)
    print('ok', len(out))
if __name__ == '__main__' and sys.argv[1] == 'fc': fc()
