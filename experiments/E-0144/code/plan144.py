"""E-0144: 7.00 MB head DP, menu {2,3,4,6,8}, = E-0128/code/mkp52.py's 'DB7' (same dp from mkjoint12, same units / budget loop). Plans: bits_<tag>.npy +
plan_<tag>.pt (as E-0128/code/conv_p12.py: impact factors w from calib118 for EVERY plan, so only the widths differ). Then the step-0 table.
usage: plan144.py <cal dir> <out dir>"""
import sys, os, json, glob
import numpy as np, torch
cal, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
D = 128
def hb(b): return 4 * D * D if b == 32 else 2 * D * D if b == 16 else b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
def dp(cost, units, budget):
    N, Cn = cost.shape; v = np.full(budget + 1, np.inf); v[0] = 0.; back = np.full((N, budget + 1), -1, dtype=np.int8)
    for i in range(N):
        nx = np.full_like(v, np.inf)
        for j in range(Cn):
            u = int(units[i, j])
            if not np.isfinite(cost[i, j]) or u > budget: continue
            t = v[:budget + 1 - u] + cost[i, j]; bt = t < nx[u:]; nx[u:][bt] = t[bt]; back[i, u:][bt] = j
        v = nx
    rem = int(np.argmin(v)); ch = np.empty(N, dtype=np.int64)
    for i in range(N - 1, -1, -1): j = back[i, rem]; ch[i] = j; rem -= int(units[i, j])
    return ch
MENU = [2, 3, 4, 6, 8]; REF = 6998368; ALPHA = 4.6e-4
C118 = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
DB7 = np.load('/SSD/actquant_rloop/E-0128/p52/conv/bits_DB7.npy')
res = {}; bits = {}
for f in sorted(glob.glob(cal + '/*_s[01].pt')):
    tag = os.path.basename(f)[:-3]
    if tag.startswith('smoke'): continue
    o = torch.load(f, map_location='cpu', weights_only=False)
    assert list(o['names']) == list(C118['names']) and o['widths'] == [2, 3, 4, 6, 8, 16, 32]
    c = o['cost'].double().numpy(); n = c.shape[0]; FIX = 2112 * n + 96
    cm = ALPHA * c[:, [o['widths'].index(w) for w in MENU]]; units = np.array([hb(w) // 128 for w in MENU])
    by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
    for dec in range(80):
        ch = dp(cm, np.tile(units, (n, 1)), (REF - FIX) // 128 - dec); b = np.array([MENU[x] for x in ch])
        if by(b) <= REF: break
    bits[tag] = b; np.save(f'{out}/bits_{tag}.npy', b)
    plan = {}; off = 0
    for nm, H in zip(C118['names'], C118['H']): plan[nm] = (torch.tensor(b[off:off + H]), C118['w'][nm]); off += H
    torch.save({'class': 'GGA', 'bits': 4, 'group': C118['group'], 'pivots': 0, 'candidates': [int(x) for x in C118['widths']], 'plan': plan}, f'{out}/plan_{tag}.pt')
    lay = np.repeat(np.arange(len(C118['H'])), C118['H'])
    band = lambda m: {w: int(((b == w) & m).sum()) for w in MENU}
    res[tag] = dict(bytes=by(b), hist_0_11=band(lay < 12), hist_12_23=band(lay >= 12), mean_bits_0_11=float(b[lay < 12].mean()), mean_bits_12_23=float(b[lay >= 12].mean()),
                    same_as_P52DB7=float((b == DB7).mean()))
lay = np.repeat(np.arange(24), 32)
def cmp(x, y):
    d = bits[x] != bits[y]
    return dict(diff_pct=float(100 * d.mean()), diff_0_11=int(d[lay < 12].sum()), diff_12_23=int(d[lay >= 12].sum()), up=int((bits[x] > bits[y]).sum()), down=int((bits[x] < bits[y]).sum()))
pairs = {}
for s in ('s0', 's1'):
    for arm in ('k3', 'pw'):
        if f'{arm}_{s}' in bits and f'clean_{s}' in bits: pairs[f'{arm}_{s} vs clean_{s}'] = cmp(f'{arm}_{s}', f'clean_{s}')
if 'pw_s0' in bits and 'k3_s0' in bits: pairs['k3_s0 vs pw_s0'] = cmp('k3_s0', 'pw_s0')
for arm in ('clean', 'k3', 'pw'):
    if f'{arm}_s0' in bits and f'{arm}_s1' in bits: pairs[f'{arm}_s0 vs {arm}_s1'] = cmp(f'{arm}_s0', f'{arm}_s1')
json.dump(dict(plans=res, pairs=pairs, per_layer_mean={t: [float(b[lay == l].mean()) for l in range(24)] for t, b in bits.items()}), open(out + '/step0.json', 'w'), indent=1)
print(json.dumps(dict(plans=res, pairs=pairs)))
