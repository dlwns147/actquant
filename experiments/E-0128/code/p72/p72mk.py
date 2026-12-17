"""p72 (container, cwd E-0128): build urun dir with accuracy-run state plans. usage: p72mk.py <outdir> TAG=planfile=state_bytes ... (TAG fp32 = fp32 state)"""
import json, os, shutil, sys
out = sys.argv[1]; os.makedirs(out, exist_ok=True)
json.dump(dict(W=[[[3, 3]] * 4] * 8, avg=3.0, note='p72 K3'), open(f'{out}/kv_K3.json', 'w'))
R9 = json.load(open('p9/urun/runs.json')); base = dict(R9['U_base']); runs = {}
for a in sys.argv[2:]:
    tag, pf, sb = a.split('=')
    r = dict(base)
    if tag == 'F32': r.update(kvplan='kv_K3.json', state='fp32', s32=None, state_bytes=0, idx=tag, ledger_ok=True)
    else:
        shutil.copy(pf, f'{out}/plan_{tag}.pt'); r.update(kvplan='kv_K3.json', state=tag, s32=f'plan_{tag}.pt', state_bytes=int(sb), idx=tag, ledger_ok=True)
    runs[tag] = r
json.dump(runs, open(f'{out}/runs.json', 'w'), indent=1); print(list(runs))
