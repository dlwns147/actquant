"""CPU test of plan121 with a synthetic kvcal (K costlier than V in later layers, decreasing in width) and alpha = beta = 1:
checks plan bytes == ledger bytes (sched121 ptok vs sum (32 w + 8); joint total <= M), the KV DP optimum against brute force on a 6-unit toy,
and that joint plans are written. usage: python plan121_test.py <tmp dir>"""
import itertools, json, os, sys
import numpy as np, torch
import plan121 as P, sched121 as S
d = sys.argv[1]; os.makedirs(d, exist_ok=True)
rng = np.random.default_rng(0)
base = rng.uniform(1e-4, 1e-3, size=(64, 1)); cost = np.concatenate([base * 16, base * 4, base], 1)        # w 2 / 3 / 4
torch.save(dict(cost=torch.tensor(cost)), f'{d}/kvcal.pt')
P.kv_plans(f'{d}/kvcal.pt', d)
for m in (25, 30, 35):
    J = json.load(open(f'{d}/kv_mix{m}.json')); W = J['W']
    assert J['ptok'] == S.plan_tok(W) == 2048 * J['avg'] + 512, (J['ptok'], S.plan_tok(W)); assert abs(J['avg'] - m / 10) < 1e-9
# brute force on 6 units
c6 = cost[:6]; best = min(itertools.product(range(3), repeat=6), key=lambda js: (sum(c6[i, j] for i, j in enumerate(js)) if sum(P.KW[j] for j in js) <= 18 else 9e9))
P.U = 6; b6 = P.kv_dp(c6); P.U = 64
s_opt = min((s for s in b6 if s <= 18), key=lambda s: b6[s][0])
assert abs(b6[s_opt][0] - sum(c6[i, j] for i, j in enumerate(best))) < 1e-15
json.dump(dict(alpha=1.0, beta=1.0), open(f'{d}/fit.json', 'w'))
P.joint(f'{d}/kvcal.pt', 'calib118.pt', f'{d}/fit.json', 'code/reservation.json', d, [96, 128, 160], [8192, 16384], 400)
J = json.load(open(f'{d}/joint121.json'))['plans']
for k, r in J.items():
    if not r.get('feasible', True): continue
    assert r['total'] <= r['M'] * 1e6 and r['kv_bytes'] == S.BY.Ledger(json.load(open('code/reservation.json'))['model']).RING + S.BY.up(r['n_live']) * S.plan_tok(r['W']), k
print('PLAN121 TEST PASS', {k: (r['kv_avg'], r['state_kind'], r.get('state_hist')) for k, r in J.items()})
