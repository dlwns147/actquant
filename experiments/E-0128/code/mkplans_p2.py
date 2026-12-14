"""E-0128 p2: fast128 plan JSONs ({id, W [8][4][2], state_bits [24][32]}) for the already measured E-0124 joint cells + K3-fp32 corners (container, torch).
usage: python3 code/mkplans_p2.py <E-0124 plans_j dir> <out dir>.  PK-* corners are NOT written (progressive 16/8/4/2 schedule = not a static map)."""
import json, sys, os, re, torch
src, out = sys.argv[1:3]; os.makedirs(out, exist_ok=True); n = 0
U = lambda b: [[[b, b] for _ in range(4)] for _ in range(8)]
for f in sorted(os.listdir(src)):
    m = re.match(r'kv_J(\d+)L(\d+)x(.*)\.json$', f)
    if not m: continue
    tag = f[3:-5]; cell = f'M{m.group(1)}_L{m.group(2)}K_lam{m.group(3)}'
    if not os.path.exists(f'{src}/plan_{f[3:-5]}.pt'): continue
    kv = json.load(open(f'{src}/{f}'))['W']; d = torch.load(f'{src}/plan_{tag}.pt', map_location='cpu', weights_only=False)['plan']
    bits = [[int(x) for x in d[k][0].tolist()] for k in sorted(d)]
    json.dump(dict(id=cell, W=kv, state_bits=bits), open(f'{out}/{cell}.json', 'w')); n += 1
for m in (96, 128, 160): json.dump(dict(id=f'K3-fp32_m{m}', W=U(3), state_bits=[[32] * 32] * 24), open(f'{out}/K3-fp32_m{m}.json', 'w')); n += 1
S = {'S20': 'plan_S20.pt'}
if os.path.exists('plan_S20.pt'):
    d = torch.load('plan_S20.pt', map_location='cpu', weights_only=False)['plan']
    json.dump(dict(id='K3-S20', W=U(3), state_bits=[[int(x) for x in d[k][0].tolist()] for k in sorted(d)]), open(f'{out}/K3-S20.json', 'w')); n += 1
print('wrote', n, 'plans to', out)
