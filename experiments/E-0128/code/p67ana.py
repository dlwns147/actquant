"""E-0128 p67 analysis (gs15 aqrl_main, cwd /SSD/actquant_rloop/E-0128, numpy only). usage: python3 code/p67ana.py [cells_root=p67] [out.json]
Heads = p67/heads.json (top64 by max(|z3|,|z8|) in p64 = selected on L2k, so biased up there; rand32 unbiased), widths 3, 8. gain = mean_win(JSD(B2) - JSD(cell)), paired SE over windows.
Arms (per-token jsd from cells_s<S>_b<h>/*.npz, 6656 scored gen tokens per window after a 1536 prompt):
  L2k   = p64 numbers (p64/cells128 per_item_whole: 128 windows, 512 scored tokens each) for the same heads
  s128 windows b0 (32 windows) and b0..b3 (128 windows), stride 128; s32 windows b0 (stride 32). Segments: whole (6656), last2048, first512 (history <= 512 gen tokens, same scored count/length as L2k).
Reports per (arm, segment, width, group): median gain, median SE, median z, frac |gain| < 2 SE, frac gain < 0; gain(8) >= gain(3) fraction; Spearman across arms; vs p66 regression effects (p66/gains66.npz)."""
import json, os, sys, numpy as np
root = sys.argv[1] if len(sys.argv) > 1 else 'p67'; OUT = sys.argv[2] if len(sys.argv) > 2 else f'{root}/ana.json'
def rk(x):
    x = np.asarray(x, float); o = np.argsort(x, kind='stable'); r = np.empty(len(x)); r[o] = np.arange(len(x))
    for v in np.unique(x): m = x == v; r[m] = r[m].mean()
    return r
sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])
H = json.load(open(f'{root}/heads.json')); TOP, RND = H['top64'], H['rand32']; HS = TOP + RND; W = (3, 8)
SEG = dict(whole=slice(0, 6656), last2048=slice(6656 - 2048, 6656), first512=slice(0, 512))
def per_win(d, S, tag, seg):   # per-window mean jsd of one cell -> (n,)
    z = np.load(f'{d}/PLAN_{tag}_m1000_s{S}.npz')['jsd']; return z[:, SEG[seg]].mean(1)
def arm(S, subs, seg):
    G = {}; SE = {}; n = None
    dirs = [f'{root}/cells_s{S}_b{b}' for b in subs]
    if not all(os.path.exists(f'{d}/PLAN_B2_m1000_s{S}.npz') for d in dirs): return None
    base = np.concatenate([per_win(d, S, 'B2', seg) for d in dirs]); n = len(base)
    for h in HS:
        for w in W:
            t = f'H_{h // 32}_{h % 32}_{w}'
            if not all(os.path.exists(f'{d}/PLAN_{t}_m1000_s{S}.npz') for d in dirs): continue
            x = base - np.concatenate([per_win(d, S, t, seg) for d in dirs]); G[(h, w)] = x.mean(); SE[(h, w)] = x.std(ddof=1) / np.sqrt(n)
    return dict(G=G, SE=SE, n=n, base=float(base.mean()))
arms = {}
Z = np.load('p64/gains128.npz'); iw = {3: 0, 8: 3}   # L2k reference = p64 stride 128
arms['L2k_s128_n128_scored512'] = dict(G={(h, w): float(Z['gain'][h, iw[w]]) for h in HS for w in W}, SE={(h, w): float(Z['se'][h, iw[w]]) for h in HS for w in W}, n=128, base=None)
for seg in SEG:
    for nm, S, subs in (('s128_n32', 128, [0]), ('s128_n128', 128, [0, 1, 2, 3]), ('s32_n32', 32, [0])):
        a = arm(S, subs, seg)
        if a: arms[f'L8k_{nm}_{seg}'] = a
R = dict(arms={}, spearman={}, p66={})
def summ(a, hl, w):
    ks = [(h, w) for h in hl if (h, w) in a['G']]
    if not ks: return None
    g = np.array([a['G'][k] for k in ks]); s = np.array([a['SE'][k] for k in ks])
    return dict(n=len(ks), median_gain=float(np.median(g)), median_se=float(np.median(s)), median_z=float(np.median(g / s)), frac_lt_2se=float(np.mean(np.abs(g) < 2 * s)), frac_gain_gt_2se=float(np.mean(g > 2 * s)), frac_neg=float(np.mean(g < 0)))
for nm, a in arms.items():
    R['arms'][nm] = dict(n_windows=a['n'], base_jsd=a['base'])
    for gname, hl in (('all96', HS), ('top64', TOP), ('rand32', RND)):
        for w in W:
            R['arms'][nm][f'{gname}_w{w}'] = summ(a, hl, w)
    hh = [h for h in HS if (h, 3) in a['G'] and (h, 8) in a['G']]
    if hh: R['arms'][nm]['frac_g8_ge_g3'] = float(np.mean([a['G'][(h, 8)] >= a['G'][(h, 3)] for h in hh])); R['arms'][nm]['frac_g8_ge_g3_rand32'] = float(np.mean([a['G'][(h, 8)] >= a['G'][(h, 3)] for h in RND if (h, 8) in a['G'] and (h, 3) in a['G']]))
names = list(arms)
for i, x in enumerate(names):
    for y in names[i + 1:]:
        for w in W:
            for gname, hl in (('all96', HS), ('rand32', RND)):
                ks = [h for h in hl if (h, w) in arms[x]['G'] and (h, w) in arms[y]['G']]
                if len(ks) > 8: R['spearman'][f'{x}|{y}|w{w}|{gname}'] = sp([arms[x]['G'][(h, w)] for h in ks], [arms[y]['G'][(h, w)] for h in ks])
if os.path.exists('p66/gains66.npz'):
    P = np.load('p66/gains66.npz'); ip = {3: 0, 8: 3}
    for nm, a in arms.items():
        for w in W:
            for gname, hl in (('all96', HS), ('rand32', RND)):
                ks = [h for h in hl if (h, w) in a['G']]
                if len(ks) > 8: R['p66'][f'{nm}|w{w}|{gname}'] = sp([a['G'][(h, w)] for h in ks], [float(P['gain'][h, ip[w]]) for h in ks])
json.dump(R, open(OUT, 'w'), indent=1)
for nm, v in R['arms'].items():
    for k in ('all96_w3', 'all96_w8', 'rand32_w3', 'rand32_w8'):
        s = v.get(k)
        if s: print(f'{nm:34s} {k:10s} n={s["n"]:3d} med_gain={s["median_gain"]:+.2e} med_SE={s["median_se"]:.2e} med_z={s["median_z"]:+.2f} <2SE={s["frac_lt_2se"]:.2f} >2SE={s["frac_gain_gt_2se"]:.2f}')
print('done', OUT)
