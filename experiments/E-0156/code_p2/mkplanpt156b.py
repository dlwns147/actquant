"""E-0156 p2: 7 MB plan files (P52DB7 + 3 adaptations), same format: d['plan'][layer] = (bits[H], w[H,K])) for the three scored arms at the 5.79 point from plans/bits_*.npy.
w = the impact factors of plan_STEP4p32.pt (STEPQuant gamma 0.25 row impact, the published STEP weights) for all arms; E-0138 DB7 plan w differs from it by max |dw| 1.6e-3 (reported in p1.md).
usage: python mkplanpt156.py <plansdir> <plan_STEP4p32.pt> <outdir>"""
import sys, json, hashlib, numpy as np, torch
pd, stepf, out = sys.argv[1:4]
S = torch.load(stepf, map_location='cpu', weights_only=False); keys = sorted(S['plan'])
def by(b, D=128):
    hb = lambda x: 4 * D * D if x == 32 else 2 * D * D if x == 16 else x * D * D // 8 + 2 * D + (2 * D * D // 32 if x == 2 else 2 * D)
    return int(sum(hb(int(x)) for x in b) + 8 * (2 * D + 8) * len(b) + 96)
meta = {}
for name, f in (('P52DB7', 'bits_A.npy'), ('EQ8M4', 'bits_EQ8DP_menu4_7MB.npy'), ('ASTEP', 'bits_ADAPT_STEP_7MB.npy'), ('APACE', 'bits_ADAPT_PACE_7MB.npy')):
    b = np.load(f'{pd}/{f}'); off = 0; plan = {}
    for k in keys:
        H = S['plan'][k][0].shape[0]; plan[k] = (torch.from_numpy(b[off:off + H]).long(), S['plan'][k][1].clone()); off += H
    assert off == len(b) == 768
    torch.save({'class': 'GGA', 'bits': 4, 'group': 32, 'pivots': int((b == 16).sum()), 'candidates': [2, 3, 4, 6, 8, 16, 32], 'plan': plan}, f'{out}/plan_{name}7M.pt')
    meta[name] = dict(file=f'plan_{name}7M.pt', bytes=by(b), sha256=hashlib.sha256(open(f'{out}/plan_{name}7M.pt', 'rb').read()).hexdigest(), hist={int(w): int((b == w).sum()) for w in np.unique(b)})
json.dump(meta, open(f'{out}/planpt156_p2.json', 'w'), indent=1); print(json.dumps(meta, indent=1))
