"""p71 plan maker (container, cwd E-0128): tags S_<j>_<h>_<w> as p69mk; P_0_<name>: whole plan from p71/bits/<name>.npy (24x32 widths)."""
import json, os, sys
import numpy as np, torch
sys.path.insert(0, 'code'); 
tags = [l.strip() for l in open(sys.argv[1]) if l.strip()]; out = sys.argv[2]; os.makedirs(out, exist_ok=True)
T = torch.load('p52/urun/plan_U_st_0_0_3.pt', weights_only=False); names = list(T['plan'].keys()); assert len(names) == 24
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='p71 (KV off via P68_NOKV)'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p9/urun/runs.json')); base = dict(R9['U_base']); rp = f'{out}/runs.json'
runs = json.load(open(rp)) if os.path.exists(rp) else {}
for tag in tags:
    f = tag.split('_'); b = np.full((24, 32), 32)
    if f[0] == 'S': b[int(f[1]), int(f[2])] = int(f[3])
    else: b = np.load(f'p71/bits/{f[2]}.npy').reshape(24, 32)
    plan = {nm: (torch.tensor(b[i].copy(), dtype=T['plan'][nm][0].dtype), T['plan'][nm][1]) for i, nm in enumerate(names)}
    torch.save({'class': 'GGA', 'bits': 4, 'group': T['group'], 'pivots': 0, 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/plan_{tag}.pt')
    r = dict(base); r.update(kvplan='kv_K3.json', state='P68' + tag.replace('_', ''), s32=f'plan_{tag}.pt', state_bytes=0, idx=tag, ledger_ok=True); runs[tag] = r
json.dump(runs, open(rp, 'w'), indent=1); print(len(tags), 'plans')
