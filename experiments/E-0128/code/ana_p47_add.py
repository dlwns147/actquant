"""E-0128 p47 step 3 additivity (container, cwd E-0128): observed = whole-plan JSD - U_base JSD (same stride, paired over the 128 windows, mean per scored token) vs the sum of unit costs (KV: p47 table, state: p47 table).
stride 128: p47/cells_whole (+ p47/cells U_base); stride 1: p47/cells_whole_s1_h* halves merged (per-window values concatenated). Output p47/additivity.json + printed table (x1e-4)."""
import json, glob, numpy as np, torch, sys, os
sys.path.insert(0, 'p47/mk/code'); import enc128 as E
rank = E.load_rank('p47/mk/results/calib128.npz'); C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
SW = [32, 16, 8, 6, 4, 2]; Z = np.load('p47/costs9.npz'); kv = Z['kv'][0]; st = Z['st'][0]; R = json.load(open('p47/addr/runs.json'))
def bits_of(pt):
    P = torch.load(pt, weights_only=False)['plan']; return np.concatenate([P[n][0].numpy() for n in C['names']])
def load(dirs, tag, nh):
    if nh == 1: d = json.load(open(f'{dirs}/PLAN_{tag}_m1000_s128.json')); return np.array(d['per_item_whole'], float)
    v = np.full(128, np.nan)
    for h in range(nh):
        f = f'{dirs}_h{h}/PLAN_{tag}_m1000_s1.json'
        if not os.path.exists(f): return None
        v[h::nh] = json.load(open(f))['per_item_whole']
    return v
out = {}
for stride, (dirs, nh, bdir) in {'s128': ('p47/cells_whole', 1, None), 's1': ('p47/cells_whole_s1', 4, None)}.items():
    b = np.array(json.load(open('p47/cells/PLAN_U_base_m1000_s128.json'))['per_item_whole'], float) if stride == 's128' else load(dirs, 'U_base', nh)
    if b is None: continue
    for tag, r in R.items():
        w = load(dirs, tag, nh)
        if w is None: continue
        Wj = json.load(open('p47/addr/' + r['kvplan']))['W']; wk = [Wj[l][0][k] for l in range(8) for k in (0, 1)]
        kvr = sum(kv[u, {4: 0, 3: 1, 2: 2}[x]] for u, x in enumerate(wk)); kvc = sum(max(kv[u, {4: 0, 3: 1, 2: 2}[x]], 0) for u, x in enumerate(wk))
        bb = bits_of('p47/addr/' + r['s32']); gb = np.array([bb[np.where(gid == g)[0][0]] for g in range(96)])
        sr = sum(st[g, SW.index(int(x))] for g, x in enumerate(gb) if x != 32); sc = sum(max(st[g, SW.index(int(x))], 0) for g, x in enumerate(gb) if x != 32)
        d = w - b; obs = d.mean(); se = d.std(ddof=1) / len(d) ** .5
        out.setdefault(stride, {})[tag] = dict(obs=obs, se=se, kv_raw=float(kvr), kv_clip=float(kvc), st_raw=float(sr), st_clip=float(sc), pred_raw=float(kvr + sr), pred_clip=float(kvc + sc), ratio_raw=float(obs / (kvr + sr)), ratio_clip=float(obs / (kvc + sc)), base=float(b.mean()), n=int(len(d)))
    print(stride, 'U_base', round(float(b.mean()) * 1e4, 3), '(x1e-4)')
    for tag, o in out.get(stride, {}).items(): print(f"  {tag:10s} obs {o['obs']*1e4:8.3f} ± {o['se']*1e4:.3f} | KV clip {o['kv_clip']*1e4:7.3f} state clip {o['st_clip']*1e4:7.3f} | pred raw {o['pred_raw']*1e4:8.3f} clip {o['pred_clip']*1e4:8.3f} | ratio raw {o['ratio_raw']:.3f} clip {o['ratio_clip']:.3f}")
json.dump(out, open('p47/additivity.json', 'w'), indent=1)
