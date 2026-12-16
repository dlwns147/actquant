"""E-0128 p49 analysis (container, cwd E-0128, after source code/env128g.sh): (1) additivity at stride 1 and 128 for the S plans AND the p47 plans (observed whole-plan JSD - U_base vs sum of unit costs from the p49 stride-1 tables / the p47 stride-128 tables, x1e-4);
(2) accuracy seeds 6-9 (and 10-13 for S82 if run): acc, cap-hit, measured mean peak MB, item-clustered paired SE vs the baselines of the prompt.
usage: python3 code/ana_p49.py /SSD/actquant_rloop/E-0132/acc12 > p49/ana.md"""
import json, sys, os, glob
sys.path.insert(0, 'code'); os.environ['E111_LSTAR'] = '0'
import numpy as np, torch, sched121 as S, enc128 as E
d = sys.argv[1]; MODEL = json.load(open('code/reservation.json'))['model']; EX = S.S118.SCR + S.S118.CONV
jobs = {l.split('|')[0]: l.strip().split('|') for l in open('p12/accjobs.txt') if l.strip()}
# ---------------- (1) additivity
rank = E.load_rank('results/calib128.npz'); C = torch.load('/SSD/actquant_rloop/E-0118/calib118.pt', map_location='cpu', weights_only=False)
gid = np.zeros(768, int)
for j in range(24):
    for g in range(4): gid[j * 32 + rank[j, g * 8:(g + 1) * 8]] = 4 * j + g
SW = [32, 16, 8, 6, 4, 2]; Z49 = np.load('p49/costs_p49.npz'); K49 = np.load('p49/costs9_p49.npz')['kv'][0]; Z47 = np.load('p47/costs_p47.npz'); K47 = np.load('p47/costs9.npz')['kv'][0]
def bits_of(pt):
    P = torch.load(pt, weights_only=False)['plan']; return np.concatenate([P[n][0].numpy() for n in C['names']])
def v1(dirfmt, tag, nq=4):
    v = np.full(128, np.nan)
    for q in range(nq):
        f = dirfmt.format(q) + f'/PLAN_{tag}_m1000_s1.json'
        if not os.path.exists(f): return None
        v[q::nq] = json.load(open(f))['per_item_whole']
    return v
def v128(dr, tag):
    f = f'{dr}/PLAN_{tag}_m1000_s128.json'; return np.array(json.load(open(f))['per_item_whole'], float) if os.path.exists(f) else None
def usum(kvt, stt, kvw, bits):
    kvc = sum(max(kvt[u, {4: 0, 3: 1, 2: 2}[x]], 0) for u, x in enumerate(kvw)); gb = np.array([bits[np.where(gid == g)[0][0]] for g in range(96)])
    sc = sum(max(stt[g, SW.index(int(x))], 0) for g, x in enumerate(gb) if x != 32); return kvc, sc
PL = {}   # name -> (addr dir, run key, runs.json)
for nm in ('S72', 'S82', 'S93'): PL[nm] = ('p49/addr', 'W_' + nm)
for nm in ('DG82', 'AQ82s', 'AQJ72s', 'AQJ82s', 'AQJ93s'): PL[nm] = ('p47/addr', 'W_' + nm)
b1 = v1('p49/cells_q{}', 'U_base'); b128 = v128('p47/cells', 'U_base'); out = {}
print('## 1. 합산성 (whole plan - U_base, x1e-4, 128창 짝 SE)\n\n| plan | s1 관측 | s1 단위합(p49 s1 표) | s1 비율 | s1 비율(p47 s128 표) | s128 관측 | s128 단위합(p47 표) | s128 비율 |\n|---|---|---|---|---|---|---|---|')
for nm, (ad, key) in PL.items():
    R = json.load(open(f'{ad}/runs.json'))[key]; Wj = json.load(open(f'{ad}/' + R['kvplan']))['W']; kvw = [Wj[l][0][k] for l in range(8) for k in (0, 1)]; bits = bits_of(f'{ad}/' + R['s32'])
    k1, s1_ = usum(K49, Z49['jsd_a'], kvw, bits); k0, s0 = usum(K47, Z47['jsd_a'], kvw, bits)
    o1 = None; o128 = None
    if nm.startswith('S'):
        w = v1('p49/cells_whole_q{}', key); w2 = v128('p49/cells_whole', key)
    else:
        w = v1('p47/cells_whole_s1_h{}', key); w2 = v128('p47/cells_whole', key)
    row = [nm]
    for obs, b, ps in ((w, b1, [(k1 + s1_), (k0 + s0)]), (w2, b128, [(k0 + s0)])):
        if obs is None: row += ['-'] * (4 if len(ps) == 2 else 3); continue
        x = obs - b; m = x.mean(); se = x.std(ddof=1) / len(x) ** .5
        if len(ps) == 2: row += [f'{m * 1e4:.2f} ± {se * 1e4:.2f}', f'{ps[0] * 1e4:.2f}', f'{m / ps[0]:.2f}', f'{m / ps[1]:.2f}']
        else: row += [f'{m * 1e4:.2f} ± {se * 1e4:.2f}', f'{ps[0] * 1e4:.2f}', f'{m / ps[0]:.2f}']
        out[(nm, len(ps))] = m
    print('| ' + ' | '.join(row) + ' |')
# ---------------- (2) accuracy
def peakfn(tag):
    t, mode, a, _ = jobs[tag]; a = a.split(); fx = int(a[3]) + EX
    s = S.Sched(MODEL, 'static', 'X', 1e9, W=json.load(open(a[0]))['W'], fixed=fx) if mode == 'M' else S.Sched(MODEL, a[0], 'X', 1e9, fixed=fx)
    kv = np.array([s.kvL(128 * k) for k in range(1, 140)], float) + fx + S.QRING; cm = np.maximum.accumulate(kv)
    return lambda L: cm[-(-L // 128) - 1] / 1e6
ARMS = dict(S72='P49S72', S82='P49S82', S93='P49S93', S82s10='P49S82s10', JG72='P46JG72', AQJ72s='P47AQJ72s', DG82='P39DG6', AQJ82s='P47AQJ82s', D93='P46D93', AQJ93s='P47AQJ93s', DG82_10='P41DG10', AQJ82s10='P47AQJ82s10')
SEEDS = dict(S82s10=(10, 11, 12, 13), DG82_10=(10, 11, 12, 13), AQJ82s10=(10, 11, 12, 13)); R = {}
for nm, tag in ARMS.items():
    f = f'{d}/pu_{tag}.jsonl'
    if not os.path.exists(f) or tag not in jobs: print('\n(missing', nm, ')'); continue
    pk = peakfn(tag); by = {}; ks = SEEDS.get(nm, (6, 7, 8, 9))
    for l in open(f):
        r = json.loads(l)
        if r['k'] in ks: by[(r['id'], r['k'])] = (r['value'], pk(r['n_in'] + r['n_gen']), r['n_gen'], bool(r['hit_cap']))
    R[nm] = by
print('\n## 2. 정확도\n\n| arm | tag | rows | acc % | cap-hit % | 측정 mean peak MB | mean n_gen |\n|---|---|---|---|---|---|---|')
for nm, by in R.items():
    v = np.array(list(by.values()), float); print(f'| {nm} | {ARMS[nm]} | {len(v)} | {v[:, 0].mean() * 100:.2f} | {v[:, 3].mean() * 100:.1f} | {v[:, 1].mean():.2f} | {v[:, 2].mean():.0f} |')
def pair(a, b):
    items = sorted({i for i, k in R[a]}); x = []
    for i in items:
        ks = [k for k in (6, 7, 8, 9, 10, 11, 12, 13) if (i, k) in R[a] and (i, k) in R[b]]
        if ks: x.append(np.mean([R[a][(i, k)][0] for k in ks]) - np.mean([R[b][(i, k)][0] for k in ks]))
    x = np.array(x) * 100; return x.mean(), x.std(ddof=1) / len(x) ** .5, len(x)
print('\n| 비교 (differs: 선택 방식·단위 비용 stride; same: 표본·단위·DP 코드·seed·480행 job) | diff pt | SE | n items | peak A / B MB |\n|---|---|---|---|---|')
for a, bs in (('S72', ['JG72', 'AQJ72s']), ('S82', ['DG82', 'AQJ82s']), ('S93', ['D93', 'AQJ93s']), ('S82s10', ['DG82_10', 'AQJ82s10'])):
    for b in bs:
        if a in R and b in R:
            p = pair(a, b); print(f'| {a} - {b} | {p[0]:+.2f} | {p[1]:.2f} | {p[2]} | {np.mean([v[1] for v in R[a].values()]):.2f} / {np.mean([v[1] for v in R[b].values()]):.2f} |')
