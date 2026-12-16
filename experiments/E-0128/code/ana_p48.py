"""E-0128 p48 analysis (container, cwd E-0128, env128g): (1) whole-plan JSD at stride 128 / 1 for 13 plans (p47 + p48 cells, paired vs the p47 U_base cells), Spearman / Kendall vs MATH accuracy (9 arms), discordant pairs;
(2) swap plans / floor-3 plans: JSD, accuracy (seeds 6-9, item-clustered paired SE), measured mean peak (sched121 ledger on actual n_in + n_gen), 2x2 at 72 MB.
usage: python3 code/ana_p48.py /SSD/actquant_rloop/E-0132/acc12 > p48/ana.md"""
import json, sys, os, itertools
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, sched121 as S
d = sys.argv[1]; MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('p12/accjobs.txt') if l.strip()}
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split(); fx = int(a[3]) + EX
    s = S.Sched(MODEL, 'static', 'X', 1e9, W=json.load(open(a[0]))['W'], fixed=fx) if mode == 'M' else S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
# ---------------- whole-plan JSD
def whole(dirs, tag, stride):
    if stride == 128:
        f = f'{dirs}/PLAN_{tag}_m1000_s128.json'; return np.array(json.load(open(f))['per_item_whole'], float) if os.path.exists(f) else None
    v = np.full(128, np.nan)
    for h in range(4):
        f = f'{dirs}_h{h}/PLAN_{tag}_m1000_s1.json'
        if not os.path.exists(f): return None
        v[h::4] = json.load(open(f))['per_item_whole']
    return v
JS = {}   # plan -> {stride: per-window vector}
SRC = {'AQ82s': 'p47', 'AQJ72s': 'p47', 'AQJ82s': 'p47', 'AQJ93s': 'p47', 'DG82': 'p47', 'JG72': 'p48', 'D93': 'p48', 'G82': 'p48', 'DW82': 'p48', 'X72kv': 'p48', 'X72st': 'p48', 'A72f3': 'p48', 'A93f3': 'p48'}
for p, src in SRC.items():
    for st in (128, 1):
        v = whole(f'{src}/cells_whole' + ('' if st == 128 else '_s1'), 'W_' + p, st)
        if v is not None: JS.setdefault(p, {})[st] = v
BASE = {128: np.array(json.load(open('p47/cells/PLAN_U_base_m1000_s128.json'))['per_item_whole'], float), 1: whole('p47/cells_whole_s1', 'U_base', 1)}
se = lambda x: x.std(ddof=1) / len(x) ** .5
print('## 1. whole-plan JSD (x1e-4, 128 windows, 65,536 scored positions at stride 128), paired SE over windows\n')
print(f"U_base: stride 128 {BASE[128].mean() * 1e4:.3f}, stride 1 {BASE[1].mean() * 1e4:.3f}\n")
print('| plan | whole s128 | s128 - U_base ± SE | whole s1 | s1 - U_base ± SE |\n|---|---|---|---|---|')
for p, D in JS.items():
    row = [p]
    for st in (128, 1):
        if st in D: x = D[st] - BASE[st]; row += [f'{D[st].mean() * 1e4:.2f}', f'{x.mean() * 1e4:.2f} ± {se(x) * 1e4:.2f}']
        else: row += ['-', '-']
    print('| ' + ' | '.join(row) + ' |')
print('\nPaired whole-JSD differences (x1e-4, over 128 windows; differs / same stated):\n\n| a - b | s128 | s1 | differs | same |\n|---|---|---|---|---|')
for a, b, df, sm in [('X72kv', 'JG72', 'KV plan JG72 -> AQJ72s (state JG72 kept)', 'state plan, 72 MB'), ('X72st', 'JG72', 'state plan JG72 -> AQJ72s (KV JG72 kept)', 'KV plan'), ('AQJ72s', 'X72kv', 'state plan JG72 -> AQJ72s (KV AQJ72s kept)', 'KV plan'), ('AQJ72s', 'X72st', 'KV plan JG72 -> AQJ72s (state AQJ72s kept)', 'state plan'),
                     ('AQJ72s', 'JG72', 'both', '72 MB'), ('A72f3', 'JG72', 'KV floor 3, ledger 80 vs 72', 'protocol'), ('A93f3', 'D93', 'joint DP floor 3 (state 12.3 vs 20.0 MB)', 'measured peak ~91.2'), ('A93f3', 'AQJ93s', 'budget 93.33 vs 93.10 ledger', 'DP, floor non-binding')]:
    c = []
    for st in (128, 1):
        if a in JS and b in JS and st in JS[a] and st in JS[b]: x = JS[a][st] - JS[b][st]; c.append(f'{x.mean() * 1e4:+.2f} ± {se(x) * 1e4:.2f}')
        else: c.append('-')
    print(f'| {a} - {b} | {c[0]} | {c[1]} | {df} | {sm} |')
# ---------------- accuracy
ARMS = dict(AQ82s='P47AQ82s', AQJ72s='P47AQJ72s', AQJ82s='P47AQJ82s', AQJ93s='P47AQJ93s', DG82='P39DG6', DW82='P39DW6', D93='P46D93', JG72='P46JG72', G82='P46G82', X72kv='P48X72kv', X72st='P48X72st', A72f3='P48A72f3', A93f3='P48A93f3')
R = {}
for nm, tag in ARMS.items():
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f): continue
    pk = peakfn(tag); by = {}
    for l in open(f):
        r = json.loads(l)
        if r['k'] in (6, 7, 8, 9): by[(r['id'], r['k'])] = (r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], bool(r['hit_cap']))
    if len(by) == 480: R[nm] = by
    else: print(f'<!-- {nm}: {len(by)} rows, skipped -->')
ACC = {n: np.mean([v[0] for v in by.values()]) * 100 for n, by in R.items()}
def pair(a, b):
    items = sorted({i for i, k in R[a]}); x = np.array([np.mean([R[a][(i, k)][0] for k in (6, 7, 8, 9)]) - np.mean([R[b][(i, k)][0] for k in (6, 7, 8, 9)]) for i in items]) * 100
    return x.mean(), se(x), x
def rank(x):
    o = np.argsort(x); r = np.empty(len(x)); i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and x[o[j + 1]] == x[o[i]]: j += 1
        r[o[i:j + 1]] = (i + j) / 2 + 1; i = j + 1
    return r
def spear(a, b): return float(np.corrcoef(rank(np.array(a)), rank(np.array(b)))[0, 1])
def kend(a, b):
    c = dsc = 0
    for i, j in itertools.combinations(range(len(a)), 2):
        s = np.sign(a[i] - a[j]) * np.sign(b[i] - b[j]); c += s > 0; dsc += s < 0
    return (c - dsc) / (len(a) * (len(a) - 1) / 2)
NINE = ['AQ82s', 'AQJ72s', 'AQJ82s', 'AQJ93s', 'DG82', 'DW82', 'D93', 'JG72', 'G82']
print('\n## 2. rank agreement, whole JSD vs MATH accuracy (9 arms; lower JSD should mean higher accuracy; coefficients below are of (-JSD) vs accuracy)\n')
print('| arm | acc % | whole s128 | whole s1 | rank acc | rank -JSD s128 | rank -JSD s1 |\n|---|---|---|---|---|---|---|')
arms9 = [a for a in NINE if a in ACC and a in JS and 128 in JS[a] and 1 in JS[a]]
if len(arms9) == len(NINE):
    ac = np.array([ACC[a] for a in arms9]); j128 = np.array([JS[a][128].mean() for a in arms9]); j1 = np.array([JS[a][1].mean() for a in arms9])
    ra, r128, r1 = rank(-ac), rank(j128), rank(j1)
    for i, a in enumerate(arms9): print(f'| {a} | {ac[i]:.2f} | {j128[i] * 1e4:.2f} | {j1[i] * 1e4:.2f} | {ra[i]:.1f} | {r128[i]:.1f} | {r1[i]:.1f} |')
    for nm, j in (('stride 128', j128), ('stride 1', j1)): print(f'\n- {nm}: Spearman {spear(-j, ac):+.3f}, Kendall tau {kend(-j, ac):+.3f}')
    for nm, J in (('stride 128', 128), ('stride 1', 1)):
        print(f'\nDiscordant pairs, {nm} (acc says A > B by Δacc ± SE, whole JSD says B better by ΔJSD ± SE):')
        for a, b in itertools.permutations(arms9, 2):
            if ACC[a] > ACC[b] and JS[a][J].mean() > JS[b][J].mean():
                m, s_, _ = pair(a, b); x = JS[a][J] - JS[b][J]
                print(f'- {a} > {b}: Δacc {m:+.2f} ± {s_:.2f} pt ({abs(m / s_):.1f} SE); JSD {a} - {b} = {x.mean() * 1e4:+.2f} ± {se(x) * 1e4:.2f} e-4 ({abs(x.mean() / se(x)):.1f} SE)')
else: print(f'(not all 9 arms ready: have {arms9})')
print('\n## 3. accuracy seeds 6-9 (480 rows), cap-hit, measured mean peak\n')
print('| arm | tag | acc % | cap-hit % | mean peak MB | n_gen |\n|---|---|---|---|---|---|')
for nm in R:
    v = np.array(list(R[nm].values()), float); print(f'| {nm} | {ARMS[nm]} | {v[:, 0].mean() * 100:.2f} | {v[:, 3].mean() * 100:.1f} | {v[:, 1].mean():.2f} | {v[:, 2].mean():.0f} |')
print('\nPaired (item-clustered SE, 120 items):\n\n| a - b | diff pt ± SE | differs | same |\n|---|---|---|---|')
PR = [('X72kv', 'JG72', 'KV plan JG->AQJ72s; state JG72 kept', 'state plan, 72 MB budget'), ('X72kv', 'AQJ72s', 'state plan AQJ72s->JG72; KV AQJ72s kept', 'KV plan'), ('X72st', 'JG72', 'state plan JG72->AQJ72s; KV JG72 kept', 'KV plan'), ('X72st', 'AQJ72s', 'KV plan AQJ72s->JG72; state AQJ72s kept', 'state plan'),
      ('AQJ72s', 'JG72', 'both', '72 MB ledger'), ('A72f3', 'JG72', 'KV floor 3, ledger 80 (infeasible at 72), state/KV DP', 'protocol'), ('A72f3', 'AQJ72s', 'KV floor 3 + 8 MB more', 'DP, score'), ('A72f3', 'DG82', 'DP joint vs state-only at K3, ledger 80 vs 82', 'KV K3'),
      ('A93f3', 'D93', 'joint DP floor 3, state 12.3 vs 20.0 MB', 'measured peak 91.2'), ('A93f3', 'AQJ93s', 'budget 93.33 vs 93.10 ledger (floor never binds at 93.1)', 'DP, score')]
for a, b, df, sm in PR:
    if a in R and b in R: m, s_, _ = pair(a, b); print(f'| {a} - {b} | {m:+.2f} ± {s_:.2f} | {df} | {sm} |')
if all(k in R for k in ('JG72', 'AQJ72s', 'X72kv', 'X72st')):
    print('\n2x2 at 72 MB (state plan x KV plan), accuracy %:\n\n| | state JG72 | state AQJ72s |\n|---|---|---|')
    print(f"| KV JG72 | {ACC['JG72']:.2f} (JG72) | {ACC['X72st']:.2f} (X72st) |\n| KV AQJ72s | {ACC['X72kv']:.2f} (X72kv) | {ACC['AQJ72s']:.2f} (AQJ72s) |")
    ki = lambda s: pair('X72kv', 'JG72')[2]; kv_main = (pair('X72kv', 'JG72')[2] + pair('AQJ72s', 'X72st')[2]) / 2; st_main = (pair('X72st', 'JG72')[2] + pair('AQJ72s', 'X72kv')[2]) / 2
    inter = (pair('AQJ72s', 'X72kv')[2] - pair('X72st', 'JG72')[2])
    for nm, x in (('KV effect (AQJ72s KV - JG72 KV), avg over state', kv_main), ('state effect (AQJ72s state - JG72 state), avg over KV', st_main), ('interaction (state effect at AQ KV - at JG KV)', inter)): print(f'- {nm}: {x.mean():+.2f} ± {se(x):.2f} pt')
