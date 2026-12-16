"""E-0128 p32 step 1 analysis (login, numpy). Whole-plan JSD vs bf16 teacher on the 32 paired cost traces (sub32), strides 128 and 1, W16 and W4 students; paired SE over traces;
plus: model-vs-measurement: predicted plan cost (FULL / DIAG / DG state + KV Eq.8/T) vs measured JSD, rank correlation and through-origin LS R^2 over the plans (the signed temporal cross term = measured - DIAG prediction, scaled by the fitted DIAG slope).
usage: python3 code/ana_p32_s1.py <dir with jsd_w16, jsd_w4> <out.md>"""
import json, sys, glob, numpy as np, os
from scipy.stats import spearmanr
d, outf = sys.argv[1:3]; out = []; o = lambda s='': (print(s), out.append(s))
BITS = {'FULL82': 'results/p32/plans/bits_FULL82.npy', 'DIAG82': 'results/p32/plans/bits_DIAG82.npy', 'FLOOR82': 'results/p32/plans/bits_FLOOR82.npy', 'DG82': 'results/p27plans/bits_DG82.npy', 'JW82': 'results/p24/plans_costs24w16/bits_JOINT82.npy', 'GJ82': 'results/p28plans/bits_GJ82.npy', 'P82_K3u0': 'results/p26plans/bits_P82_K3u0.npy'}
KVJ = {'FULL82': 'results/p32/plans/kv_FULL82.json', 'DIAG82': 'results/p32/plans/kv_DIAG82.json', 'FLOOR82': 'results/p32/plans/kv_FLOOR82.json', 'DG82': 'results/p27plans/kv_DG82.json', 'JW82': 'results/p24/plans_costs24w16/kv_JOINT82.json', 'GJ82': 'results/p28plans/kv_GJ82.json', 'P82_K3u0': 'results/p26plans/kv_P82_K3u0.json'}
C = np.load('results/p32/costs_step0.npz'); kc = np.load('results/p28/kv28_s0.npz')['cost'] / 2048.; SW = [2, 4, 6, 8, 16, 32]
def pred(t):
    b = np.load(BITS[t]); W = json.load(open(KVJ[t]))['W']; kv = sum(kc[l, k, [4, 3, 2].index(int(W[l][0][k]))] for l in range(8) for k in (0, 1))
    f = lambda X: float(sum(X[h, SW.index(int(b[h]))] for h in range(len(b))))
    return dict(KV=float(kv), FULL=f(C['FULL']), DIAG=f(C['DIAG']), DG=f(C['DG']))
P = {t: pred(t) for t in BITS}
for st in ('w16', 'w4'):
    R = {}
    for f in glob.glob(f'{d}/jsd_{st}/PLAN_*_s*.json'):
        j = json.load(open(f)); R[(j['tag'], j['stride'])] = j
    tags = sorted({k[0] for k in R}); strides = sorted({k[1] for k in R}, reverse=True)
    o(f'\n## {st.upper()} student: whole-trace mean JSD (x1e-4) vs bf16 teacher, 32 cost traces, mean ± SE')
    o('| plan | ' + ' | '.join(f'stride {s}' for s in strides) + ' |'); o('|---|' + '---|' * len(strides))
    for t in tags:
        row = []
        for s in strides:
            j = R.get((t, s))
            if j is None: row.append('-'); continue
            x = np.array(j['per_item_whole']); row.append(f'{x.mean()*1e4:.3f}±{x.std(ddof=1)/np.sqrt(len(x))*1e4:.3f}')
        o(f'| {t} | ' + ' | '.join(row) + ' |')
    o(f'\nPaired differences A - B (x1e-6), mean ± paired SE over traces; z = mean/SE (negative = A better)')
    o('| A - B | ' + ' | '.join(f'stride {s}' for s in strides) + ' |'); o('|---|' + '---|' * len(strides))
    for a, b in (('FULL82', 'DIAG82'), ('FULL82', 'DG82'), ('DIAG82', 'DG82'), ('FULL82', 'FLOOR82'), ('FULL82', 'P82_K3u0'), ('FULL82', 'JW82'), ('FULL82', 'GJ82'), ('FULL82', 'G82'), ('FLOOR82', 'DG82'), ('FLOOR82', 'JW82'), ('DG82', 'G82'), ('DG82', 'P82_K3u0')):
        row = []
        for s in strides:
            if (a, s) in R and (b, s) in R:
                x = np.array(R[(a, s)]['per_item_whole']) - np.array(R[(b, s)]['per_item_whole']); se = x.std(ddof=1) / np.sqrt(len(x)); row.append(f'{x.mean()*1e6:+.1f}±{se*1e6:.1f} (z {x.mean()/se:+.1f})')
            else: row.append('-')
        o(f'| {a} - {b} | ' + ' | '.join(row) + ' |')
    for s in strides:
        ts = [t for t in BITS if (t, s) in R]
        if len(ts) < 4: continue
        y = np.array([np.mean(R[(t, s)]['per_item_whole']) for t in ts])
        o(f'\n### model vs measurement, {st} stride {s}, {len(ts)} plans: prediction = KV Eq.8/T + state cost (units nats/token)')
        o('| prediction | Spearman | through-origin LS slope | R^2 (origin) |'); o('|---|---|---|---|')
        for nm in ('FULL', 'DIAG', 'DG'):
            x = np.array([P[t]['KV'] + P[t][nm] for t in ts]); sl = (x @ y) / (x @ x); r2 = 1 - ((y - sl * x) ** 2).sum() / (y ** 2).sum()
            o(f'| {nm} | {spearmanr(x, y)[0]:+.2f} | {sl:.3g} | {r2:.2f} |')
        x = np.array([P[t]['DIAG'] + P[t]['KV'] for t in ts]); sl = (x @ y) / (x @ x)
        o('signed residual measured - DIAG-slope x DIAG-pred (x1e-4): ' + ', '.join(f'{t} {(yy - sl*xx)*1e4:+.2f}' for t, yy, xx in zip(ts, y, x)))
open(outf, 'w').write('\n'.join(out))
