"""E-0128 p64 (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, needs torch+numpy): head-raise plans from the all-2-bit base B2 (K3 KV).
Tags: B2 (all heads 2) | H_<j>_<h>_<w> (head h of layer j at w in 3,4,6,8; other 767 at 2) | G_<j>_<g>_<w> (the 8 heads of calib128 group g of layer j at w in 3,4; additivity check, 12 groups).
Writes p64/urun/{plan_<tag>.pt, kv_K3.json, runs.json}, p64/shards128/s<i>.txt (48 tags; B2 first, in shard 0), p64/shards16/s<i>.txt (stride 16: w 3,4 on every second head of each layer + B2 + groups).
Plan layout copied from p52/urun/plan_U_st_0_0_3.pt (names, per-layer scale tensors); state_bytes = sum head_bytes + 24*32*QPH + 4*24 (mkrun128)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, 'code'); import enc128 as E
D = 128; QPH = 8 * (D + D + 8)
hb = lambda b: 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
out = 'p64/urun'; os.makedirs(out, exist_ok=True); os.makedirs('p64/shards128', exist_ok=True); os.makedirs('p64/shards16', exist_ok=True)
T = torch.load('p52/urun/plan_U_st_0_0_3.pt', weights_only=False); names = list(T['plan'].keys()); assert len(names) == 24
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p64 K3'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p9/urun/runs.json')); base = dict(R9['U_base']); runs = {}
E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz')
def put(tag, bits):
    plan = {nm: (torch.tensor(bits[i].copy(), dtype=T['plan'][nm][0].dtype), T['plan'][nm][1]) for i, nm in enumerate(names)}
    torch.save({'class': 'GGA', 'bits': 4, 'group': T['group'], 'pivots': 0, 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/plan_{tag}.pt')
    sb = int(sum(hb(int(x)) for x in bits.reshape(-1)) + 24 * 32 * QPH + 4 * 24)
    r = dict(base); r.update(kvplan='kv_K3.json', state='P64' + tag.replace('_', ''), s32=f'plan_{tag}.pt', state_bytes=sb, idx=tag, ledger_ok=True); runs[tag] = r
B = np.full((24, 32), 2); put('B2', B); tags = {}
for j in range(24):
    for h in range(32):
        for w in (3, 4, 6, 8):
            b = B.copy(); b[j, h] = w; put(f'H_{j}_{h}_{w}', b)
grp = [(j, g) for j in (2, 6, 10, 14, 18, 22) for g in (0, 3)]
for j, g in grp:
    for w in (3, 4):
        b = B.copy(); b[j, rank[j, g * 8:(g + 1) * 8]] = w; put(f'G_{j}_{g}_{w}', b)
json.dump(runs, open(f'{out}/runs.json', 'w'), indent=1)
s128 = ['B2'] + [f'H_{j}_{h}_{w}' for w in (3, 4, 6, 8) for j in range(24) for h in range(32)] + [f'G_{j}_{g}_{w}' for j, g in grp for w in (3, 4)]
s16 = ['B2'] + [f'H_{j}_{h}_{w}' for w in (3, 4) for j in range(24) for h in range(0, 32, 2)] + [f'G_{j}_{g}_{w}' for j, g in grp for w in (3, 4)]
for nm, L in (('128', s128), ('16', s16)):
    for i in range(0, len(L), 48): open(f'p64/shards{nm}/s{i // 48:02d}.txt', 'w').write('\n'.join(L[i:i + 48]) + '\n')
    print(nm, len(L), 'cells', (len(L) + 47) // 48, 'shards')
