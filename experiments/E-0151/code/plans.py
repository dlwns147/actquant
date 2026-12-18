import json, random
rng = random.Random(151)
units = [(l, k) for l in range(8) for k in 'KV']
def mk(up, down):
    w = [[3, 3] for _ in range(8)]
    for (l, k), d in ((up, 1), (down, -1)):
        w[l]['KV'.index(k)] += d
    return w
want = ['KK']*4 + ['VV']*4 + ['KV']*4 + ['VK']*3   # (up kind, down kind)
plans = {'K3V3': [[3, 3]]*8}; seen = set()
for t in want:
    while True:
        ul, dl = rng.sample(range(8), 2)
        key = ((ul, t[0]), (dl, t[1]))
        if key in seen: continue
        seen.add(key); break
    plans[f'X{len(plans):02d}_{t[0]}{ul}up_{t[1]}{dl}dn'] = mk((ul, t[0]), (dl, t[1]))
plans['MIX_oddK4V2'] = [[3, 3] if l % 2 == 0 else [4, 2] for l in range(8)]
json.dump(plans, open('../results/plans.json', 'w'), indent=1)
for n, w in plans.items(): print(n, sum(a + b for a, b in w))
