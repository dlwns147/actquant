"""E-0128 p46 step 2: additivity. observed = whole-plan JSD - U_base JSD (paired mean over the 4 traces); predicted = sum of unit costs (KV: p46 table; state: p44 table). cwd E-0128, container."""
import json, glob, numpy as np, torch, sys
sys.path.insert(0, 'p46/mk/code'); import enc128 as E
rank = E.load_rank('p46/mk/results/calib128.npz'); C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
SW = [32, 16, 8, 6, 4, 2]; K = np.load('p46/costs9_kv.npz'); kv = K['kv'][0]; Z = np.load('p44/costs_p44.npz'); st = Z['jsd_a']
R = json.load(open('p46/addr/runs.json')); base = json.load(open('p44/cells/PLAN_U_base_m1000_s128.json')); b0 = base.get('whole', base.get('last512'))
def bits_of(pt):
    P = torch.load(pt, weights_only=False)['plan']; return np.concatenate([P[n][0].numpy() for n in C['names']])
def clipped(a, axis):
    a = np.maximum(a, 0).copy(); return a
out = {}
for tag, r in R.items():
    W = json.load(open('p46/addr/' + r['kvplan']))['W']; wk = [W[l][0][k] for l in range(8) for k in (0, 1)]
    kvr = sum(kv[u, {4: 0, 3: 1, 2: 2}[w]] for u, w in enumerate(wk) if w in (4, 3, 2))
    kvc = sum(max(kv[u, {4: 0, 3: 1, 2: 2}[w]], 0) for u, w in enumerate(wk) if w in (4, 3, 2))
    if r['s32']:
        b = bits_of('p46/addr/' + r['s32']); gb = np.array([b[np.where(gid == g)[0][0]] for g in range(96)])
        sr = sum(st[g, SW.index(int(w))] for g, w in enumerate(gb) if w != 32); sc = sum(max(st[g, SW.index(int(w))], 0) for g, w in enumerate(gb) if w != 32)
    else: sr = sc = 0.
    d = json.load(open(f'p46/cells_whole/PLAN_{tag}_m1000_s128.json')); obs = d.get('whole', d.get('last512')) - b0
    out[tag] = dict(obs=obs, kv_raw=float(kvr), kv_clip=float(kvc), st_raw=float(sr), st_clip=float(sc), pred_raw=float(kvr + sr), pred_clip=float(kvc + sc), ratio_raw=float(obs / (kvr + sr)) if kvr + sr else None, ratio_clip=float(obs / (kvc + sc)) if kvc + sc else None)
    print(tag, {k: (round(v * 1e4, 3) if k not in ('ratio_raw', 'ratio_clip') and v is not None else v) for k, v in out[tag].items()}, 'base', b0)
json.dump(dict(base=b0, plans=out), open('p46/additivity.json', 'w'), indent=1)
