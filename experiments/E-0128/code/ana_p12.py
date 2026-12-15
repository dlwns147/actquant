"""E-0128 p12: accuracy vs mean peak memory (actual generations) for joint static plans vs fixed splits. usage (cwd E-0128): python3 code/ana_p12.py <acc12 dir> <out.md>
Arms (results/p12/accjobs.txt): J = joint K/V-per-layer + per-head DP state; D = uniform K + our DP state; G = K3 + GGA+PW rule state; F3 = KIVI K3 + fp32 state.
mean peak per row = state fixed + QRING + KV(n_in + n_gen) from sched121 (static plans); accuracy = item mean over 2 seeds (n = 120); paired SE over items."""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
d = sys.argv[1]; jobs = {l.split('|')[0]: l.strip().split('|') for l in open('results/p12/accjobs.txt')}
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split()
    if mode == 'F': s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=S.FIXED['PK']); fx = S.FIXED['PK']
    elif mode == 'M': fx = int(a[3]) + EX; s = S.Sched(MODEL, 'static', 'X', 1e9, W=json.load(open('results/p12plans_all/' + os.path.basename(a[0])))['W'], fixed=fx)
    else: fx = int(a[3]) + EX; s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
R = {}
for tag in jobs:
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f): continue
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l); by.setdefault(r['id'], []).append((r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], r['hit_cap']))
    if len(by) == 120 and all(len(v) == 2 for v in by.values()): R[tag] = by
    else: print('incomplete', tag, len(by))
se = lambda x: x.std(ddof=1) / len(x) ** .5
item = lambda t, i, k=0: np.mean([x[k] for x in R[t][i]])
acc = lambda t: np.array([item(t, i) for i in sorted(R[t])]) * 100
pk_ = lambda t: np.mean([x[1] for i in R[t] for x in R[t][i]])
out = ['| arm | plan (KV; state) | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) |', '|---|---|---|---|---|---|']
desc = {'J72': 'joint (K/V per layer; DP state)', 'D72': 'K2 + DP state', 'J82': 'joint', 'D82': 'K3 + DP state', 'G82': 'K3 + GGA+PW rule state (G9)', 'J93': 'joint', 'D93': 'K3 + DP state', 'G93': 'K3 + GGA+PW rule (G20)',
        'F3': 'KIVI g128 K3 + fp32 state', 'JLO82': 'joint, state cost x1/3', 'JHI82': 'joint, state cost x3'}
for t in desc:
    if t not in R: out.append(f'| {t} | {desc[t]} | (missing) | | | |'); continue
    v = acc(t); out.append(f"| {t} | {desc[t]} | {pk_(t):.1f} | {v.mean():.1f} ± {se(v):.1f} | {np.mean([x[2] for i in R[t] for x in R[t][i]]):.0f} | {sum(x[3] for i in R[t] for x in R[t][i])} |")
out += ['', '| budget | joint | best fixed arm (by acc) | joint - best fixed (pt ± paired SE) | joint - D | joint - G |', '|---|---|---|---|---|---|']
def diff(a, b):
    dd = acc(a) - acc(b); return f'{dd.mean():+.1f} ± {se(dd):.1f}'
for B, fx in (('72', ['D72']), ('82', ['D82', 'G82']), ('93', ['D93', 'G93'])):
    j = 'J' + B
    if j not in R: continue
    c = [x for x in fx if x in R]
    if not c: continue
    best = max(c, key=lambda x: acc(x).mean())
    out.append(f"| {B} | {j} ({pk_(j):.1f}) | {best} ({pk_(best):.1f}) | {diff(j, best)} | {diff(j, 'D' + B) if 'D' + B in R else ''} | {diff(j, 'G' + B) if 'G' + B in R else ''} |")
out += ['', '| pair (A - B) | peak A / B (MB) | diff pt ± paired SE |', '|---|---|---|']
for a, b in (('D82', 'G82'), ('D93', 'G93'), ('J93', 'F3'), ('J82', 'JLO82'), ('J82', 'JHI82'), ('J93', 'J82'), ('J82', 'J72')):
    if a in R and b in R: out.append(f'| {a} - {b} | {pk_(a):.1f} / {pk_(b):.1f} | {diff(a, b)} |')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for nm, ts, c in (('joint', ['J72', 'J82', 'J93'], 'C0'), ('K + DP state', ['D72', 'D82', 'D93'], 'C1'), ('K3 + G rule', ['G82', 'G93'], 'C2'), ('KIVI K3 + fp32', ['F3'], 'C3')):
        ts = [t for t in ts if t in R]
        if ts: ax.errorbar([pk_(t) for t in ts], [acc(t).mean() for t in ts], yerr=[se(acc(t)) for t in ts], marker='o', color=c, label=nm, capsize=2)
    ax.set_xlabel('mean peak memory over actual generations (MB)'); ax.set_ylabel('accuracy % (fresh120_p12 x 2 seeds)'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sys.argv[2].replace('.md', '.png'), dpi=130)
except Exception as ex: print('plot', ex)
