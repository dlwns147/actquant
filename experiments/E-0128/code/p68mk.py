"""E-0128 p68 (run inside the container, cwd = E-0128 assets, needs torch+numpy). usage: p68mk.py <taglist file> <urun dir>
Single-head / group plans on the UNQUANTIZED state: every head 32 bit (fp32 state), head (j,h) at w. Tags S_<j>_<h>_<w>, G_<j>_<g>_<w> (g = calib128 rank block of 8 heads).
Plan layout copied from p52 plan_U_st_0_0_3.pt (as p64mk.py). Writes <dir>/plan_<tag>.pt and merges <dir>/runs.json (KV plan file kv_K3.json only keeps Sched happy; harness runs with P68_NOKV=1)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, 'code'); import enc128 as E
D = 128; QPH = 8 * (D + D + 8)
hb = lambda b: 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
tags = [l.strip() for l in open(sys.argv[1]) if l.strip()]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
T = torch.load('p65/src/p52/urun/plan_U_st_0_0_3.pt', weights_only=False); names = list(T['plan'].keys()); assert len(names) == 24
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='E-0128 p68 (KV off via P68_NOKV)'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p65/src/p9/urun/runs.json')); base = dict(R9['U_base']); rp = f'{out}/runs.json'
runs = json.load(open(rp)) if os.path.exists(rp) else {}
E.set_ring('code/reservation.json'); rank = E.load_rank('calib128.npz')
for tag in tags:
    k, j, h, w = tag.split('_'); j = int(j); h = int(h) if k != 'T' else 0; w = int(w); b = np.full((24, 32), 32)
    if k == 'S': b[j, h] = w
    elif k == 'T': b[j, [int(x) for x in tag.split('_')[2].split('-')]] = w
    else: b[j, rank[j, h * 8:(h + 1) * 8]] = w
    plan = {nm: (torch.tensor(b[i].copy(), dtype=T['plan'][nm][0].dtype), T['plan'][nm][1]) for i, nm in enumerate(names)}
    torch.save({'class': 'GGA', 'bits': 4, 'group': T['group'], 'pivots': 0, 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/plan_{tag}.pt')
    sb = int(sum(hb(int(x)) for x in b.reshape(-1)) + 24 * 32 * QPH + 4 * 24)
    r = dict(base); r.update(kvplan='kv_K3.json', state='P68' + tag.replace('_', ''), s32=f'plan_{tag}.pt', state_bytes=sb, idx=tag, ledger_ok=True); runs[tag] = r
json.dump(runs, open(rp, 'w'), indent=1); print(len(tags), 'plans')
