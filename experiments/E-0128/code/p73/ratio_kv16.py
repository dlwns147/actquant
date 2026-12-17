import json, numpy as np, sys
sys.argv = ['x', 'results/p73']
exec(open('code/p73/ana_p73a.py').read().split("band = lambda")[0])
band = lambda j: j // 6
r = {}
for b in range(4):
    row = []
    for w in (2, 3, 4):
        R = [x for x in rows if x['w'] == w and band(x['j']) == b]
        row.append(float(sum(x['kv16'].mean() for x in R) / sum(x['base'].mean() for x in R)))
    row += [row[2], row[2]]   # w6,w8 not measured: carry the w4 ratio
    r[b] = row
json.dump(dict(b=[r[b] for b in range(4)], note='kv16 (stride16+K3 KV, minus KV-only) / p69 base; w6,w8 = w4 ratio'), open('results/p73/ratio_kv16.json', 'w')); print(r)
