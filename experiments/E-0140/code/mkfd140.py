"""E-0140: urun dir for finite-difference cells (cwd E-0128, read only). usage: mkfd140.py <urun> -> runs.json with F32 + FD<l>x<mult%> entries (all fp32 state)."""
import json, subprocess, sys
out = sys.argv[1]
subprocess.check_call([sys.executable, 'code72/p72mk.py', out, 'F32=x=0'])
r = json.load(open(f'{out}/runs.json'))
for l in range(24):
    for m in (100, -100, 50, -50): r[f'FD{l}x{m}'] = dict(r['F32'], idx=f'FD{l}x{m}')
json.dump(r, open(f'{out}/runs.json', 'w'))
