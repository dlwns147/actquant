"""E-0187 per-head descriptive stats (ideas i1 decision instrumentation; no verdict). From out/hx_*.jsonl.heads.npz: per arm, per (layer, head)
mean read error ||(S_arm - S_EX)^T q||^2 per window step and mean commit-residual energy per commit, pooled over histories (sum / count).
Reports: share of heads whose read error is lower than R0's (D4, Q9, Q1), median ratio arm / R0, and the ratio by HX width.
usage: heads187.py OUTDIR out.json"""
import sys, glob, json, numpy as np, torch
D, OUT = sys.argv[1], sys.argv[2]
W = np.load('/login2-data/leesangjun/SJ/actquant/rloop/experiments/E-0187/results/bytes187_bits.npz')['HX'].reshape(24, 32)
acc = {}
for f in sorted(glob.glob(f'{D}/hx_[0-9][0-9].jsonl.heads.npz')):
    z = np.load(f)
    for k in z.files:
        rid, key = k.split('|'); arm = rid.split('_')[-1]; win = rid.split('_')[0][-1]
        a = acc.setdefault((win, arm), {}); a[key] = a.get(key, 0) + z[k]
res = {}
for win in ('T', 'S'):
    if (win, 'R0') not in acc: continue
    r0 = acc[(win, 'R0')]; re0 = r0['rerr'] / np.maximum(r0['nst'], 1)
    for arm in ('Z1', 'D4', 'Q9', 'Q1'):
        if (win, arm) not in acc: continue
        a = acc[(win, arm)]; re = a['rerr'] / np.maximum(a['nst'], 1); ratio = re / np.maximum(re0, 1e-30)
        e2c = a['e2c'] / np.maximum(a['nc'], 1); e20 = r0['e2c'] / np.maximum(r0['nc'], 1)
        res[f'{win}_{arm}'] = dict(share_heads_lower=float((ratio < 1).mean()), median_ratio=float(np.median(ratio)),
                                   median_ratio_by_width={int(w): float(np.median(ratio[W == w])) for w in np.unique(W)},
                                   commits_per_write=float(a['nc'].sum() / max(r0['nc'].sum(), 1)), median_commit_e2_ratio=float(np.median(e2c / np.maximum(e20, 1e-30))),
                                   init_e2_over_commit_e2=float(np.median(a['e2init'] / np.maximum(a['nc'] / max(a['nc'].max(), 1), 1e-9) / np.maximum(e2c, 1e-30))) if 'e2init' in a and a['e2init'].any() else None)
json.dump(res, open(OUT, 'w'), indent=1); print(json.dumps(res, indent=1))
