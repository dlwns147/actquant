"""E-0128 p18: second task (ZebraLogic) + PM-KVQ at matched memory. usage (cwd E-0128): python3 code/ana_p18.py <dir with pu_*.jsonl> <out.md>
Rows: pu_<TAG>.jsonl for MATH (value) and ZebraLogic (cell_acc primary, exact secondary); jobs spec = results/p12/accjobs.txt + results/p18/accjobs.txt.
Mean peak per row = state fixed + QRING + KV(n_in+n_gen) on the sched121 ledger (running max). Paired diffs over items (120), 2 seeds averaged per item."""
import json, sys, os, glob
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
jobs = {}
for f in ('results/p12/accjobs.txt', 'results/p18/accjobs.txt'):
    for l in open(f):
        p = l.strip().split('|')
        if len(p) >= 4: jobs[p[0]] = p
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split()
    if mode == 'F': s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=S.FIXED['PK']); fx = S.FIXED['PK']
    elif mode == 'P': s = S.Sched(MODEL, 'PK', 'X', 1e9, fixed=S.FIXED['PK']); s.T = [int(x) for x in a[0].split(',')]; fx = S.FIXED['PK']
    else:
        fx = int(a[3]) + EX; s = S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
        if a[0] == 'PK': s.T = [int(x) for x in a[4].split(',')]
    kv = np.array([s.kvL(128 * k) for k in range(1, 200)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
def load(tag, d, key):
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f): return None
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l); by.setdefault(r['id'], []).append((r[key], pk(r['n_in'] + r['n_gen']), r['n_gen'], r['hit_cap']))
    if len(by) == 120 and all(len(v) == 2 for v in by.values()): return by
    print('incomplete', tag, len(by)); return None
se = lambda x: x.std(ddof=1) / len(x) ** .5
class T:
    def __init__(s, by): s.by = by; s.ids = sorted(by)
    def acc(s): return np.array([np.mean([x[0] for x in s.by[i]]) for i in s.ids]) * 100
    def pk(s): return np.mean([x[1] for i in s.by for x in s.by[i]])
    def ng(s): return np.mean([x[2] for i in s.by for x in s.by[i]])
    def cap(s): return sum(x[3] for i in s.by for x in s.by[i])
def diff(a, b): d = a.acc() - b.acc(); return f'{d.mean():+.1f} ± {se(d):.1f}'
out = []
math_desc = [('D82', 'ours: K3 + DP state'), ('G82', 'K3 + GGA+PW rule state (KIVI K3 KV)'), ('PKG82', 'PM-KVQ + GGA+PW rule state (G9)'),
             ('D93', 'ours: K3 + DP state'), ('G93', 'K3 + GGA+PW rule state (G20)'), ('PKG93', 'PM-KVQ + G20 rule state'), ('PKG93b', 'PM-KVQ + G9 rule state, later thresholds'),
             ('F3', 'KIVI g128 K3 + fp32 state'), ('PKF', 'PM-KVQ + fp32 state (all-2-bit floor; 82/93 MB infeasible)')]
zeb_desc = [('ZD82', 'ours: K3 + DP state'), ('ZG82', 'K3 + GGA+PW rule state'), ('ZD93', 'ours: K3 + DP state'), ('ZG93', 'K3 + GGA+PW rule state'), ('ZF3', 'KIVI g128 K3 + fp32 state')]
for name, desc, d, key, exact in (('MATH (fresh120_p12, 2 seeds, accuracy %)', math_desc, sys.argv[1], 'value', None), ('ZebraLogic (zebra120, 2 seeds, cell accuracy %)', zeb_desc, sys.argv[1], 'cell_acc', None), ('ZebraLogic exact-match %', zeb_desc, sys.argv[1], 'exact', None)):
    R = {}
    for t, _ in desc:
        dd = 'results/p12/acc12' if (t in ('D82', 'G82', 'D93', 'G93', 'F3') and key == 'value') else d
        by = load(t, dd, key)
        if by: R[t] = T(by)
    out += [f'### {name}', '', '| arm | plan | mean peak MB (actual) | acc % ± SE | mean n_gen | cap hits (240) |', '|---|---|---|---|---|---|']
    for t, ds in desc:
        if t in R: v = R[t].acc(); out.append(f'| {t} | {ds} | {R[t].pk():.1f} | {v.mean():.1f} ± {se(v):.1f} | {R[t].ng():.0f} | {R[t].cap()} |')
        else: out.append(f'| {t} | {ds} | (missing) | | | |')
    out += ['', '| pair (A − B) | peak A / B (MB) | diff pt ± paired SE |', '|---|---|---|']
    if key == 'value': pairs = [('D82', 'PKG82'), ('D93', 'PKG93'), ('D93', 'PKG93b'), ('D82', 'PKF'), ('D93', 'PKF'), ('D82', 'G82'), ('D93', 'G93'), ('D93', 'F3')]
    else: pairs = [('ZD82', 'ZG82'), ('ZD93', 'ZG93'), ('ZD93', 'ZF3'), ('ZD82', 'ZF3')]
    for a, b in pairs:
        if a in R and b in R: out.append(f'| {a} − {b} | {R[a].pk():.1f} / {R[b].pk():.1f} | {diff(R[a], R[b])} |')
    out.append('')
open(sys.argv[2], 'w').write('\n'.join(out) + '\n'); print('\n'.join(out))
