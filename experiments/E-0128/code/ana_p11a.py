"""E-0128 p11 step 1 (CPU): peak runtime memory per item = state fixed bytes + KV bytes of the arm's schedule at n_in + n_gen; accuracy by n_gen bin and repetition (a 64-token span repeated >= 3 times), J vs competitor.
usage: python3 code/ana_p11a.py <out.md>   (run from experiments/E-0128)"""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']
EXTRA = S.S118.SCR + S.S118.CONV
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('results/p10/accjobs.txt')}
def rep(ids, span=64, n=3):
    c = {}
    for i in range(0, max(0, len(ids) - span + 1)):
        k = tuple(ids[i:i + span]); c[k] = c.get(k, 0) + 1
        if c[k] >= n: return True
    return False
def sched_for(tag, T):
    t, mode, args, _ = jobs[tag]
    if mode == 'J':
        tmb, st, s32, sb = args.split(); fixed = int(sb) + EXTRA
        s = S.Sched(MODEL, 'PK', 'X', float(tmb) * 1e6, fixed=fixed); s.T = list(T); return s, (lambda L: s.kvL(L) + fixed + S.QRING)
    if mode == 'P8':
        r = json.load(open('results/p8/run/runs.json'))[args]; fixed = r['state_bytes'] + EXTRA
        s = S.Sched(MODEL, 'K4', 'X', 1e9, fixed=fixed); assert 'K4' in args; return s, (lambda L: s.kvL(L) + fixed + S.QRING)
    if mode == 'P9S':
        nm = args.split('/')[-1]; sc = json.load(open(f'results/p9/schA/{nm}.json')); W = sc['Wp'][0]
        s = S.Sched(MODEL, 'static', 'X', 1e9, W=W, fixed=0)
        m2 = json.load(open('results/p9/schA/index.json'))[nm]['mem_MB']['2048'] * 1e6
        fixed = m2 - s.kvL(2048) - S.QRING; s.fixed = fixed
        return s, (lambda L: s.kvL(L) + fixed + S.QRING)
rows = {}
for tag in ('A_J', 'A_C', 'B_J', 'B_C', 'C_J', 'C_C', 'D_J', 'D_C'):
    by = {}
    for l in open(f'results/p10/acc10/{tag}_pm.jsonl'):
        r = json.loads(l); by.setdefault(r['id'], []).append(r)
    s, f = sched_for(tag, next(iter(by.values()))[0]['T'] if jobs[tag][1] == 'J' else None)
    sc = {l.split()[0] if False else json.loads(l)['id'] + '#' + str(json.loads(l)['k']): json.loads(l)['value'] for l in open(f'results/p10/acc10/pu_{tag}.jsonl')}
    out = {}
    for i, rs in by.items():
        v = []; 
        for r in rs:
            L = r['n_in'] + r['n_gen']; v.append(dict(val=sc[i + '#' + str(r['k'])], n=r['n_gen'], mem=f(L) / 1e6, rep=rep(r['gen_ids']), cap=r['hit_cap']))
        out[i] = v
    rows[tag] = out
O = ['| point | arm | acc % | mean n_gen | mean peak MB | peak MB @ <4K / 4-8K / 8-16K | rep rate % | acc % rep / non-rep | cap hits |', '|---|---|---|---|---|---|---|---|---|']
D = ['', '| point | bin (by J-arm n_gen, per item mean) | n items | J acc | comp acc | diff ± SE |', '|---|---|---|---|---|---|']
bins = [(0, 4096), (4096, 8192), (8192, 99999)]
se = lambda x: x.std(ddof=1) / len(x) ** .5 if len(x) > 1 else float('nan')
for P in 'ABCD':
    for t in (P + '_J', P + '_C'):
        a = [x for v in rows[t].values() for x in v]
        pk = [np.mean([x['mem'] for x in a if lo <= x['n'] < hi] or [np.nan]) for lo, hi in bins]
        ar = [x for x in a if x['rep']]; nr = [x for x in a if not x['rep']]
        O.append(f"| {P} | {t} | {100*np.mean([x['val'] for x in a]):.1f} | {np.mean([x['n'] for x in a]):.0f} | {np.mean([x['mem'] for x in a]):.1f} | {' / '.join('%.1f' % p for p in pk)} | {100*len(ar)/len(a):.1f} | {100*np.mean([x['val'] for x in ar] or [np.nan]):.1f} / {100*np.mean([x['val'] for x in nr] or [np.nan]):.1f} | {sum(x['cap'] for x in a)} |")
    ids = sorted(set(rows[P + '_J']) & set(rows[P + '_C']))
    nj = {i: np.mean([x['n'] for x in rows[P + '_J'][i]]) for i in ids}
    for lo, hi in bins:
        sel = [i for i in ids if lo <= nj[i] < hi]
        if len(sel) < 2: continue
        dj = np.array([np.mean([x['val'] for x in rows[P + '_J'][i]]) for i in sel]) * 100; dc = np.array([np.mean([x['val'] for x in rows[P + '_C'][i]]) for i in sel]) * 100
        D.append(f'| {P} | {lo}-{hi if hi<99999 else "16K"} | {len(sel)} | {dj.mean():.1f} | {dc.mean():.1f} | {(dj-dc).mean():+.1f} ± {se(dj-dc):.1f} |')
    # repetition: J rep but not comp, etc.
    rj = np.array([np.mean([x['rep'] for x in rows[P + '_J'][i]]) for i in ids]); rc = np.array([np.mean([x['rep'] for x in rows[P + '_C'][i]]) for i in ids])
    dj = np.array([np.mean([x['val'] for x in rows[P + '_J'][i]]) for i in ids]) * 100; dc = np.array([np.mean([x['val'] for x in rows[P + '_C'][i]]) for i in ids]) * 100
    D.append(f'| {P} | items with J repeating more than comp (rj-rc > 0) | {int((rj>rc).sum())} | {dj[rj>rc].mean() if (rj>rc).any() else float("nan"):.1f} | {dc[rj>rc].mean() if (rj>rc).any() else float("nan"):.1f} | {((dj-dc)[rj>rc]).mean() if (rj>rc).any() else float("nan"):+.1f}; rest {((dj-dc)[~(rj>rc)]).mean():+.1f} |')
open(sys.argv[1], 'w').write('\n'.join(O + D) + '\n'); print('\n'.join(O + D))
