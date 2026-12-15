"""E-0128 p11 step 2: accuracy vs mean peak memory (actual generations), paired SE vs J at the same budget. usage: python3 code/ana_p11b.py <acc11 dir> <out.md>
peak per row = max over positions of (arm KV schedule at that length + state fixed + QRING) from sched121 on the row's n_in + n_gen; accuracy = item mean of 2 seeds (n=120)."""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
d = sys.argv[1]
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('results/p11accjobs.txt')}
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split()
    if mode == 'F': s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=S.FIXED['PK']); fx = S.FIXED['PK']
    else:
        fx = int(a[3]) + EX; s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
        if a[4] != '-': s.T = [int(x) for x in a[4].split(',')]
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
R = {}
for tag in jobs:
    f = f'{d}/pu_{tag}.jsonl'
    if tag.startswith('SM') or not os.path.exists(f): continue
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l); by.setdefault(r['id'], []).append((r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], r['hit_cap']))
    if len(by) == 120: R[tag] = by
lab = {'J': 'J (PK432 4->3->2 + DP state)', 'P': 'PM-KVQ (PK) + GGA+PW-rule state', 'K3G': 'GGA+PW K3 + state', 'KF': 'KIVI g128 + fp32 state'}
se = lambda x: x.std(ddof=1) / len(x) ** .5
def item(t, i, k): return np.mean([x[k] for x in R[t][i]])
out = ['| arm | target MB | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) | diff vs J at same target ± paired SE |', '|---|---|---|---|---|---|---|']
tg = {'J66': 66, 'P66': 66, 'J80': 80, 'P80': 80, 'J96': 96, 'P96': 96}
order = ['J66', 'P66', 'J80', 'P80', 'J96', 'P96', 'K3G9', 'K3G20', 'KF2', 'KF3', 'KF4']
for t in order:
    if t not in R: out.append(f'| {t} | | (missing) | | | | |'); continue
    ids = sorted(R[t]); v = np.array([item(t, i, 0) for i in ids]) * 100
    ref = 'J' + t[1:] if t[0] == 'P' else None; df = ''
    if ref in R:
        w = np.array([item(ref, i, 0) for i in ids]) * 100; dd = v - w; df = f'{dd.mean():+.1f} ± {se(dd):.1f}'
    # also paired vs the nearest-memory J for the fixed-memory competitors
    out.append(f"| {t} | {tg.get(t, '')} | {np.mean([x[1] for i in ids for x in R[t][i]]):.1f} | {v.mean():.1f} ± {se(v):.1f} | {np.mean([x[2] for i in ids for x in R[t][i]]):.0f} | {sum(x[3] for i in ids for x in R[t][i])} | {df} |")
out += ['', '| pair (A - B) | mean peak A / B (MB) | diff pt ± paired SE |', '|---|---|---|']
for a, b in (('K3G9', 'J80'), ('K3G20', 'J96'), ('K3G20', 'P96'), ('KF2', 'J96'), ('KF3', 'J96'), ('KF4', 'J96'), ('KF3', 'K3G20')):
    if a in R and b in R:
        ids = sorted(set(R[a]) & set(R[b])); dd = np.array([item(a, i, 0) - item(b, i, 0) for i in ids]) * 100
        out.append(f"| {a} - {b} | {np.mean([x[1] for i in ids for x in R[a][i]]):.1f} / {np.mean([x[1] for i in ids for x in R[b][i]]):.1f} | {dd.mean():+.1f} ± {se(dd):.1f} |")
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
# trend plot
try:
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 4))
    for pre, c, nm in (('J', 'C0', 'J'), ('P', 'C1', 'PM-KVQ+G'), ('K3G', 'C2', 'GGA+PW K3'), ('KF', 'C3', 'KIVI+fp32')):
        ts = [t for t in order if t in R and t.startswith(pre) and not (pre == 'K' )]
        if pre == 'J': ts = [t for t in order if t in R and t[0] == 'J']
        if pre == 'P': ts = [t for t in order if t in R and t[0] == 'P']
        if pre == 'K3G': ts = [t for t in order if t in R and t.startswith('K3G')]
        if pre == 'KF': ts = [t for t in order if t in R and t.startswith('KF')]
        x = [np.mean([y[1] for i in R[t] for y in R[t][i]]) for t in ts]; v = [np.mean([item(t, i, 0) for i in R[t]]) * 100 for t in ts]
        e = [se(np.array([item(t, i, 0) for i in sorted(R[t])]) * 100) for t in ts]
        ax.errorbar(x, v, yerr=e, marker='o', color=c, label=nm, capsize=2)
    ax.set_xlabel('mean peak memory over actual generations (MB)'); ax.set_ylabel('accuracy % (fresh120 x 2 seeds)'); ax.legend(); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(sys.argv[2].replace('.md', '.png'), dpi=130)
except Exception as ex: print('plot', ex)
