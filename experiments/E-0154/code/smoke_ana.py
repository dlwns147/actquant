"""E-0154 smoke analysis: same-plan control spread of C_w, plan differences, tail shares. usage: python smoke_ana.py <outdir> <outfile.json>"""
import json, glob, os, sys, numpy as np
D = sys.argv[1]; res = {}
EQ8 = {'P50D7': 2.0089, 'P50DG7': 3.4886, 'G7k3': 12.6250}      # Eq. 8 2K (E-0153 p1_scores.json)
perts = sorted({int(os.path.basename(f).split('_pert')[1][:-5]) for f in glob.glob(f'{D}/*_pert*.json')})
plans = sorted({os.path.basename(f).split('_pert')[0] for f in glob.glob(f'{D}/*_pert*.json')} - {'ref'})
tab = {}
for pl in plans:
    for p in perts:
        f = f'{D}/{pl}_pert{p}.npz'
        if not os.path.exists(f): continue
        z = np.load(f); j = json.load(open(f'{D}/{pl}_pert{p}.json'))
        cw = z['cw'].sum(0); cu = z['cu'].sum(0); cf = z['cf'].sum(0)           # per-token sums over layers
        tab[(pl, p)] = dict(cw=float(cw.mean()), cu=float(cu.mean()), cf=float(cf.mean()), top1pct_share=float(np.sort(cw)[::-1][:164].sum() / cw.sum()),
                            nonfinite=j['nonfinite'], sec=j['sec'], tok_s=j['tokens_per_s'], peak=j['peak_gib'], layer_cw=z['cw'].mean(1).tolist(),
                            block128=z['cw'].sum(0).reshape(-1, 128).mean(1).tolist())
res['table'] = {f'{k[0]}|{k[1]}': v for k, v in tab.items()}
sp = {}
for pl in plans:
    v = [tab[(pl, p)]['cw'] for p in perts if (pl, p) in tab]; u = [tab[(pl, p)]['cu'] for p in perts if (pl, p) in tab]
    sp[pl] = dict(cw=v, cu=u, cw_mean=float(np.mean(v)), cw_sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, cw_range=[min(v), max(v)], cu_cv=float(np.std(u, ddof=1) / np.mean(u)) if len(u) > 1 else None)
res['same_plan'] = sp
pairs = [('P50D7', 'P50DG7'), ('P50D7', 'G7k3'), ('P50DG7', 'G7k3')]; dd = {}
for A, B in pairs:
    if A in plans and B in plans:
        v = [tab[(A, p)]['cw'] - tab[(B, p)]['cw'] for p in perts if (A, p) in tab and (B, p) in tab]
        dd[f'{A}-{B}'] = dict(values=v, mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)) if len(v) > 1 else None, eq8_2k_gap=EQ8[A] - EQ8[B], same_sign=bool(all(x < 0 for x in v) or all(x > 0 for x in v)))
res['pair_diff'] = dd
json.dump(res, open(sys.argv[2], 'w'), indent=1)
for k, v in tab.items(): print(k, {a: round(b, 4) if isinstance(b, float) else b for a, b in v.items() if a not in ('layer_cw', 'block128')})
for k, v in sp.items(): print('same-plan', k, v)
for k, v in dd.items(): print('diff', k, v)
