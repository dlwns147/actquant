"""E-0118 p1 (2): S-20 / S-30 state plans = exact byte-budget DP over the per-head menu {2, 4, 6, 8, 16, 32} on calib118's Eq. 8 costs.
Bytes per head (statecodecs.bytes_formula, extended: 32 -> fp32 4 d_k d_v): b in {2,4,6,8}: b d_k d_v / 8 + 2 d_v + (2 d_k d_v / 32 if b == 2 else 2 d_k);
16: 2 d_k d_v; 32: 4 d_k d_v. Every width is a multiple of 128 B (DP unit). PW queue m = 8 for every head (pivots / fp32 included, the formula's layout)
+ an int32 counter per layer is charged before the DP: head budget = target - queue. Deviation from GGA's two-stage DP (32 fixed fp16 pivots
chosen by risk, then the integer DP at budget 4|U| - 8 P): one exact multiple-choice knapsack over all six widths (16 and 32 are menu items with
their own measured cost), because at 20 / 30 MB the pivot count is itself what the budget should decide.
usage: python plan118.py <calib118.pt> <out_dir> [MB,...]"""
import json, sys
import numpy as np
import torch
D = 128; QUEUE_PER_HEAD = 8 * (D + D + 8)
def head_bytes(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def dp(cost, units, budget):
    n, C = cost.shape; dpv = np.full(budget + 1, np.inf); dpv[0] = 0.; back = np.full((n, budget + 1), -1, dtype=np.int8)
    for i in range(n):
        nxt = np.full_like(dpv, np.inf)
        for j, u in enumerate(units):
            if u > budget: continue
            trial = dpv[:budget + 1 - u] + cost[i, j]; better = trial < nxt[u:]
            nxt[u:][better] = trial[better]; back[i, u:][better] = j
        dpv = nxt
    rem = int(np.argmin(dpv)); best = float(dpv[rem]); out = np.empty(n, dtype=np.int64)
    for i in range(n - 1, -1, -1):
        j = back[i, rem]; out[i] = j; rem -= units[j]
    return out, best
C = torch.load(sys.argv[1], map_location='cpu'); out = sys.argv[2]; MBS = [float(x) for x in (sys.argv[3] if len(sys.argv) > 3 else '20,30').split(',')]
W = C['widths']; cost = C['cost'].numpy().astype(np.float64); n = cost.shape[0]; names = C['names']
units = [head_bytes(b) // 128 for b in W]; assert all(head_bytes(b) % 128 == 0 for b in W)
queue = n * QUEUE_PER_HEAD + 4 * len(names)
res = {}
for mb in MBS:
    tgt = int(mb * 1e6); hb = (tgt - queue) // 128
    j, tot = dp(cost, units, hb)
    bits = torch.tensor([W[i] for i in j]); plan = {}; off = 0
    for nm, H in zip(names, C['H']):
        plan[nm] = (bits[off:off + H].clone(), C['w'][nm]); off += H
    by = sum(head_bytes(int(b)) for b in bits) + queue
    hist = {int(b): int((bits == b).sum()) for b in W}
    name = f'S{int(mb)}'
    torch.save({'class': 'GGA', 'bits': 4, 'group': C['group'], 'pivots': hist[16], 'candidates': W, 'plan': plan}, f'{out}/plan_{name}.pt')
    res[name] = dict(target_bytes=tgt, bytes=by, slack=tgt - by, head_bytes=by - queue, queue_bytes=queue, hist=hist, cost=tot,
                     per_layer={nm: {int(b): int((plan[nm][0] == b).sum()) for b in W} for nm in names})
    print(name, json.dumps({k: v for k, v in res[name].items() if k != 'per_layer'}))
json.dump(res, open(f'{out}/plans118.json', 'w'), indent=1)
