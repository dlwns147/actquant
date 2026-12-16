"""E-0128 p47 step 4 analysis (container, cwd E-0128): paired AQJ - baseline per budget on seeds 6-9 (480 rows), cap-hit, measured mean peak per arm (sched121 ledger on actual n_in + n_gen).
usage: python3 code/ana_p47.py /SSD/actquant_rloop/E-0132/acc12 > p47/acc.md"""
import json, sys, os
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
d = sys.argv[1]; jobs = {l.split('|')[0]: l.strip().split('|') for l in open('p12/accjobs.txt') if l.strip()}
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split()
    fx = int(a[3]) + EX
    s = S.Sched(MODEL, 'static', 'X', 1e9, W=json.load(open(a[0]))['W'], fixed=fx) if mode == 'M' else S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
ARMS = dict(AQ82s='P47AQ82s', AQJ72s='P47AQJ72s', AQJ82s='P47AQJ82s', AQJ93s='P47AQJ93s', DG82='P39DG6', JW82='P41JW6', DW82='P39DW6', D93='P46D93', JG72='P46JG72', G82='P46G82', oldAQ82='P44AQ6', oldAQJ72='P46AQJ72', oldAQJ82='P46AQJ82', oldAQJ93='P46AQJ93')
R = {}
for nm, tag in ARMS.items():
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f): print('missing', nm); continue
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l)
        if r['k'] in (6, 7, 8, 9): by[(r['id'], r['k'])] = (r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], bool(r['hit_cap']))
    R[nm] = by
print('| arm | tag | rows | acc % | cap-hit % | mean peak MB (actual) | mean n_gen |\n|---|---|---|---|---|---|---|')
for nm, by in R.items():
    v = np.array(list(by.values()), float); print(f'| {nm} | {ARMS[nm]} | {len(v)} | {v[:, 0].mean() * 100:.2f} | {v[:, 3].mean() * 100:.1f} | {v[:, 1].mean():.2f} | {v[:, 2].mean():.0f} |')
def pair(a, b):
    if a not in R or b not in R: return None
    items = sorted({i for i, k in R[a]}); x = []
    for i in items:
        ka = [R[a][(i, k)][0] for k in (6, 7, 8, 9) if (i, k) in R[a] and (i, k) in R[b]]; kb = [R[b][(i, k)][0] for k in (6, 7, 8, 9) if (i, k) in R[a] and (i, k) in R[b]]
        if ka: x.append(np.mean(ka) - np.mean(kb))
    x = np.array(x) * 100; return x.mean(), x.std(ddof=1) / len(x) ** .5, len(x)
print('\n| pair (AQJ - baseline) | budget | diff pt | SE (item-clustered) | n items | peak AQJ / base MB |\n|---|---|---|---|---|---|')
for a, bs in (('AQ82s', ['DG82', 'JW82', 'DW82', 'G82', 'oldAQ82']), ('AQJ72s', ['JG72', 'oldAQJ72']), ('AQJ82s', ['DG82', 'JW82', 'DW82', 'G82', 'AQ82s', 'oldAQJ82']), ('AQJ93s', ['D93', 'oldAQJ93'])):
    for b in bs:
        p = pair(a, b)
        if p:
            pa = np.mean([v[1] for v in R[a].values()]); pb = np.mean([v[1] for v in R[b].values()])
            print(f'| {a} - {b} | {a[3:]} | {p[0]:+.2f} | {p[1]:.2f} | {p[2]} | {pa:.2f} / {pb:.2f} |')
