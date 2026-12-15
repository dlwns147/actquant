"""E-0136 A arm (A2): DP over 96 state groups (24 layers x 4 head-octets) x widths {2,4,6,8,16,32} on MEASURED unit costs (chunked-forward JSD vs original-model teacher, D-123/D-124):
unit cost(g, w) = JSD(all fp32 except group g at width w) - JSD(FLOOR = all fp32), 'all' window mean over the 40 traces; negative values clipped to 0; width 32 = 0 by definition.
Costs made monotone in width (running max from the wide end) and ties broken by a 1e-12/unit bonus for spending bytes. Exact multiple-choice knapsack in bytes (head_bytes as plan118, 8 heads per group, queue bytes charged first like plan118). usage: python mkplansA2.py <cells/units dir> <floor json> <plans dir> [window]"""
import json, sys, glob
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8)
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
U, FL, PL = sys.argv[1:4]; win = sys.argv[4] if len(sys.argv) > 4 else 'all'
W = [2, 4, 6, 8, 16, 32]; floor = json.load(open(FL))['win'][win]['mean']
raw = np.zeros((96, 6)); 
for g in range(96):
    for j, w in enumerate(W[:5]): raw[g, j] = json.load(open(f'{U}/u{g}_{w}_s128.json'))['win'][win]['mean'] - floor
cost = np.clip(raw, 0, None)
for j in range(4, -1, -1): cost[:, j] = np.maximum(cost[:, j], cost[:, j + 1])      # monotone: wider never costs more (noise-level deltas)
np.savez(f'{PL}/costs136.npz', raw=raw, cost=cost, floor=floor, widths=np.array(W), win=win)
d0 = torch.load(f'{PL}/plan_ALL32f.pt', map_location='cpu', weights_only=False) if False else None
d0 = torch.load('/SSD/actquant_rloop/E-0118/plans/plan_ALL32f.pt', map_location='cpu', weights_only=False); keys = list(d0['plan'].keys()); n = 768
queue = n * QPH + 4 * len(keys); units = [8 * hb(w) // 128 for w in W]
def dp(cost, units, budget):
    nn = cost.shape[0]; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((nn, budget + 1), -1, dtype=np.int8)
    for i in range(nn):
        nx = np.full_like(v, np.inf)
        for j, u in enumerate(units):
            if u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; b = t < nx[u:]; nx[u:][b] = t[b]; back[i, u:][b] = j
        v = nx
    rem = int(np.argmin(v)); out = np.empty(nn, dtype=np.int64)
    for i in range(nn - 1, -1, -1): j = back[i, rem]; out[i] = j; rem -= units[j]
    return out, float(v.min())
res = {}
for mb, name in ((9.088096, 'A2_9'), (20.0, 'A2_20'), (30.0, 'A2_30')):
    tgt = int(mb * 1e6); full = cost - 1e-12 * np.array(units)[None, :]      # tie-break: spend the byte budget (costs below noise are ties)
    j, tot = dp(full, units, (tgt - queue) // 128)
    bits = np.repeat(np.array([W[x] for x in j]), 8); plan = {}
    for li, k in enumerate(keys): plan[k] = (torch.tensor(bits[li * 32:(li + 1) * 32]), d0['plan'][k][1])
    torch.save({'class': 'GGA', 'bits': 4, 'group': d0['group'], 'pivots': int((bits == 16).sum()), 'candidates': W, 'plan': plan}, f'{PL}/plan_{name}.pt')
    by = int(sum(hb(int(b)) for b in bits) + queue)
    res[name] = dict(target=tgt, bytes=by, hist={int(w): int((bits == w).sum()) for w in W}, pred_cost=tot, groups=[int(W[x]) for x in j])
json.dump(res, open(f'{PL}/plans136_A2.json', 'w'), indent=1); print(json.dumps({k: {a: b for a, b in v.items() if a != 'groups'} for k, v in res.items()}, indent=1))
