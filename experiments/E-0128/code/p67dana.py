"""E-0128 p67 DIRECT-divergence analysis (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, numpy only).
usage: python3 code/p67dana.py smoke [dir] | python3 code/p67dana.py [out.json]
Direct cost of a cell = mean over windows of JSD(B2 output, cell output) (teacher file = B2's own top-128+tail dump, same forward setup), SE over windows. No difference of two JSDs.
Arms: L8k (p67/dcells_L8k_b0, 32 windows x 6656 scored; segments whole/last2048/first512), L2k (p67/dcells_L2k, 128 windows x 512 scored, p64 set).
Reports per arm/segment/width/group (all96, top64, rand32): median D, median SE, median z, frac D > 2 SE; g(8) >= g(3); Spearman vs difference-gain (same arm), vs p66 regression effect, vs p65 group cost."""
import json, os, sys, numpy as np
def rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x): m = x == v; r[m] = r[m].mean()
    return r
sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
SEG = dict(whole=slice(0, 6656), last2048=slice(6656 - 2048, 6656), first512=slice(0, 512))
if len(sys.argv) > 1 and sys.argv[1] == 'smoke':
    d = sys.argv[2] if len(sys.argv) > 2 else 'p67/dcells_smoke'
    for t in ('B2', 'H_0_0_3', 'H_0_0_8'):
        z = np.load(f'{d}/PLAN_{t}_m1000_s128.npz')['jsd']
        for sg, s in SEG.items():
            x = z[:, s].mean(1); print(f'{t:9s} {sg:9s} direct JSD {x.mean():.4e}  SE {x.std(ddof=1) / np.sqrt(len(x)):.2e}  z {x.mean() / (x.std(ddof=1) / np.sqrt(len(x)) + 1e-30):.1f}  n {len(x)}')
    sys.exit()
OUT = sys.argv[1] if len(sys.argv) > 1 else 'p67/dana.json'
H = json.load(open('p67/heads.json')); TOP, RND = H['top64'], H['rand32']; HS = TOP + RND; W = (3, 8); iw = {3: 0, 8: 3}
tag = lambda h, w: f'H_{h // 32}_{h % 32}_{w}'
def direct(d, seg):   # {(h,w): (D, SE)} and floor
    f = f'{d}/PLAN_B2_m1000_s128'
    out = {}
    for h in HS:
        for w in W:
            p = f'{d}/PLAN_{tag(h, w)}_m1000_s128'
            if seg is None:
                if not os.path.exists(p + '.json'): continue
                x = np.array(json.load(open(p + '.json'))['per_item_whole'])
            else:
                if not os.path.exists(p + '.npz'): continue
                x = np.load(p + '.npz')['jsd'][:, SEG[seg]].mean(1)
            out[(h, w)] = (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))))
    fl = None
    if seg is None and os.path.exists(f + '.json'): fl = float(np.mean(json.load(open(f + '.json'))['per_item_whole']))
    if seg is not None and os.path.exists(f + '.npz'): fl = float(np.load(f + '.npz')['jsd'][:, SEG[seg]].mean())
    return out, fl
def diffgain(arm, seg):   # existing difference gains for the same arm
    if arm == 'L2k':
        Z = np.load('p64/gains128.npz'); return {(h, w): float(Z['gain'][h, iw[w]]) for h in HS for w in W}
    d = 'p67/cells_s128_b0'
    if not os.path.exists(f'{d}/PLAN_B2_m1000_s128.npz'): return {}
    b = np.load(f'{d}/PLAN_B2_m1000_s128.npz')['jsd'][:, SEG[seg]].mean(1); g = {}
    for h in HS:
        for w in W:
            p = f'{d}/PLAN_{tag(h, w)}_m1000_s128.npz'
            if os.path.exists(p): g[(h, w)] = float((b - np.load(p)['jsd'][:, SEG[seg]].mean(1)).mean())
    return g
P66 = np.load('p66/gains66.npz') if os.path.exists('p66/gains66.npz') else None
P65 = (lambda z: z['mean'] if 'mean' in z.files else np.stack([z[k] for k in ('c2', 'c3', 'c4', 'c6', 'c8')], 1))(np.load('p66/costs_p65.npz')) if os.path.exists('p66/costs_p65.npz') else None
gid = None
try:
    sys.path.insert(0, 'code'); import enc128 as E
    E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz'); gid = np.zeros(768, int)
    for j in range(24):
        for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
except Exception as e: print('p65 group map unavailable', e)
R = {}
for arm, d, segs in (('L8k', 'p67/dcells_L8k_b0', list(SEG)), ('L2k', 'p67/dcells_L2k', [None])):
    for seg in segs:
        D, fl = direct(d, seg); nm = f'{arm}_{seg or "whole"}'
        if not D: continue
        r = dict(b2_self_floor=fl, n_cells=len(D)); dg = diffgain(arm, seg or 'whole') if (arm == 'L2k' or seg) else {}
        for gname, hl in (('all96', HS), ('top64', TOP), ('rand32', RND)):
            for w in W:
                ks = [(h, w) for h in hl if (h, w) in D]
                if not ks: continue
                v = np.array([D[k][0] for k in ks]); s = np.array([D[k][1] for k in ks])
                r[f'{gname}_w{w}'] = dict(n=len(ks), median_D=float(np.median(v)), median_se=float(np.median(s)), median_z=float(np.median(v / s)), frac_above_2se=float(np.mean(v > 2 * s)))
        hh = [h for h in HS if (h, 3) in D and (h, 8) in D]
        if hh: r['frac_g8_ge_g3'] = float(np.mean([D[(h, 8)][0] >= D[(h, 3)][0] for h in hh]))
        for w in W:
            ks = [h for h in HS if (h, w) in D]
            if len(ks) < 9: continue
            v = [D[(h, w)][0] for h in ks]
            kk = [h for h in ks if (h, w) in dg]
            if len(kk) > 8: r[f'spearman_diffgain_w{w}'] = sp([D[(h, w)][0] for h in kk], [dg[(h, w)] for h in kk])
            if P66 is not None: r[f'spearman_p66_w{w}'] = sp(v, [float(P66['gain'][h, iw[w]]) for h in ks])
            if P65 is not None and gid is not None:
                gs = sorted(set(int(gid[h]) for h in ks)); gv = [np.mean([D[(h, w)][0] for h in ks if gid[h] == g]) for g in gs]
                if len(gs) > 8: r[f'spearman_p65_groupmean_w{w}'] = sp(gv, [float(P65[g, 0] - P65[g, {3: 1, 8: 4}[w]]) for g in gs])
        R[nm] = r
if 'L8k_whole' in R and 'L2k_whole' in R:
    R['L8k_vs_L2k_spearman'] = {}
    D8, _ = direct('p67/dcells_L8k_b0', 'first512'); D2, _ = direct('p67/dcells_L2k', None)
    for w in W:
        ks = [h for h in HS if (h, w) in D8 and (h, w) in D2]
        if len(ks) > 8: R['L8k_vs_L2k_spearman'][f'first512_vs_L2k_w{w}'] = sp([D8[(h, w)][0] for h in ks], [D2[(h, w)][0] for h in ks])
json.dump(R, open(OUT, 'w'), indent=1)
for k, v in R.items(): print(k, json.dumps(v)[:900])
