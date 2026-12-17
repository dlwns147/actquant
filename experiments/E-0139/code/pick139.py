"""E-0139 p2 (CPU): recompute E-0138 p3 A-vs-C strict two-head exchanges per layer (A-conditional optimum at A's layer total) by width pair; choose the
layer in 7-23 with most 3<->4; save its A-optimal background widths. usage: python pick139.py <out json>"""
import sys, json, numpy as np
from collections import Counter
src = open('/SSD/actquant_rloop/work/rloop/experiments/E-0138/code/p3.py').read()
ns = {}; sys.argv, out = ['p3'], sys.argv[1]
exec(src.split("res = dict(budget_units")[0].replace('from scipy.optimize import linprog', ''), ns)
menu, M, P, units = ns['menu'], ns['M'], ns['P'], ns['units']; res = {}
for l in range(24):
    sl = slice(l * 32, (l + 1) * 32); t = sum(units[j] for j in P['A'][l])
    A = ns['layer_dp'](M['A'][sl], M['C'][sl]); b = ns['trace'](A[3], t); cnt = Counter(); lst = []
    for i in range(32):
        for j in range(32):
            if menu[b[i]] < menu[b[j]]:   # i goes up, j goes down
                h, g, x, y = l * 32 + i, l * 32 + j, b[i], b[j]
                d = {k: float(M[k][h, y] + M[k][g, x] - M[k][h, x] - M[k][g, y]) for k in 'AC'}
                if d['C'] < 0 and d['A'] > 0:
                    key = f'{menu[x]}<>{menu[y]}'; cnt[key] += 1; lst.append([i, j, menu[x], menu[y], d['A'], d['C']])
    res[l] = dict(disputed=dict(cnt), bits_A_opt=[menu[v] for v in b], bits_A_saved=[menu[v] for v in P['A'][l]], lst=lst)
best = max(range(7, 24), key=lambda l: res[l]['disputed'].get('3<>4', 0))
json.dump(dict(layer=best, layers=res), open(out, 'w'))
for l in range(7, 24): print(l, res[l]['disputed'], 'Aopt', dict(sorted(Counter(res[l]['bits_A_opt']).items())), 'saved', dict(sorted(Counter(res[l]['bits_A_saved']).items())))
print('chosen', best)
