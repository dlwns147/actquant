"""E-0140: bits (768, npy) -> state plan files + urun dir for h140 (layout of p69mk / p72mk; GGA row weights from the same template).
usage (cwd = E-0128 assets, read only): mkplans140.py <urun dir> TAG=bits.npy ...   (F32 = fp32 state cell is always added)"""
import json, os, subprocess, sys
import numpy as np, torch
D = 128; QPH = 8 * (D + D + 8)
hb = lambda b: 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
T = torch.load('p52/urun/plan_U_st_0_0_3.pt', weights_only=False); names = sorted(T['plan'])
specs = []
for a in sys.argv[2:]:
    tag, f = a.split('='); b = np.load(f).reshape(24, 32).astype(int)
    plan = {nm: (torch.tensor(b[i], dtype=T['plan'][nm][0].dtype), T['plan'][nm][1]) for i, nm in enumerate(names)}
    torch.save({'class': 'GGA', 'bits': 4, 'group': T['group'], 'pivots': 0, 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/src_{tag}.pt')
    sb = int(sum(hb(int(x)) for x in b.reshape(-1)) + 24 * 32 * QPH + 4 * 24)
    specs.append(f'{tag}={out}/src_{tag}.pt={sb}')
subprocess.check_call([sys.executable, 'code72/p72mk.py', out, 'F32=x=0'] + specs)
