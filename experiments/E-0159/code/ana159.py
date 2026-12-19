"""E-0159 p1 step 5 (login node, numpy): resolution and cost of the accuracy contest from stored per-unit rows. Method of E-0157 res157.py (one-way random effects on items:
d[item, seed] = x_A - x_B, same item, same seed position; var_within = MSW, var_between = max(0, (MSB - MSW)/s); SE^2 = var_b/n + var_w/(n s)).
usage (from experiments/E-0159): python3 code/ana159.py results/data/step5.json"""
import json, sys, glob, numpy as np
from math import erf, sqrt
Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
def zinv(p):
    lo, hi = -10., 10.
    for _ in range(100):
        m = (lo + hi) / 2
        if Phi(m) < p: lo = m
        else: hi = m
    return (lo + hi) / 2
E157 = '../E-0157/results/data/acc'; E138 = '../E-0138/results/acc'; E156 = 'results/data/e0156'
def rows(fs, key):
    fs = fs if isinstance(fs, list) else [fs]; out = {}
    for f in fs:
        for l in open(f):
            r = json.loads(l); out[(r['id'], r['k'])] = float(r[key])
    return out
def mat(r):
    ids = sorted({i for i, _ in r}); ks = sorted({k for _, k in r}); return ids, ks, np.array([[r[(i, k)] for k in ks] for i in ids])
def comp(X, Y):
    s = min(X.shape[1], Y.shape[1]); d = (X[:, :s] - Y[:, :s]).astype(float); n = d.shape[0]; mi = d.mean(1)
    msb = s * mi.var(ddof=1); msw = ((d - mi[:, None]) ** 2).sum() / (n * (s - 1)); vb = max(0.0, (msb - msw) / s)
    return dict(n_items=n, seeds=s, mean_diff_pts=100 * float(d.mean()), var_between=vb, var_within=float(msw), disagree_rate=float((d != 0).mean()))
def M(fs, key): return mat(rows(fs, key))
# ---------------- stored sets
MATH = {  # K3, fresh120_p12 (E-0157 / E-0138 / E-0136 sets; the same 120 items)
 'DB7': [f'{E157}/pu_P52DB7.jsonl'], 'DB7s10': [f'{E157}/pu_P52DB7s10.jsonl'], 'HG7': [f'{E157}/pu_P69HG7.jsonl'], 'HG7s10': [f'{E157}/pu_P69HG7s10.jsonl'], 'H7': [f'{E157}/pu_P69H7.jsonl'], 'HX1017': [f'{E157}/pu_P73HX1017.jsonl'],
 'P138A': [f'{E138}/pu_P138A.jsonl'], 'P138B': [f'{E138}/pu_P138B.jsonl'], 'E136A7': [f'../E-0136/results/acc3/pu_math_A7_unc_k{k}.jsonl' for k in (0, 1)], 'E136G7': [f'../E-0136/results/acc3/pu_math_G7_unc_k{k}.jsonl' for k in (0, 1)]}
def Z(arm, task, d): return [f'{E156}/{d}/pu_{task}_{arm}_k01.jsonl', f'{E156}/{d}/pu_{task}_{arm}_k23.jsonl']
def cat(fs, key):
    ids, ks, A = M(fs, key); return ids, A
res = dict(pairs={})
def addpair(task, name, x, y, key, note=''):
    (i1, A), (i2, B) = cat(x, key), cat(y, key); assert i1 == i2, name
    c = comp(A, B); c['note'] = note; res['pairs'][f'{task}: {name}'] = c
# MATH (E-0157 combos)
def mm(*names): return [f for n in names for f in MATH[n]]
addpair('MATH', 'noise only: DB7 seeds 6-9 vs 10-13 (same plan)', MATH['DB7'], MATH['DB7s10'], 'value', 'same plan, different seeds')
addpair('MATH', 'noise only: HG7 6-9 vs 10-13 (same plan)', MATH['HG7'], MATH['HG7s10'], 'value', 'same plan, different seeds')
addpair('MATH', 'DB7 vs HX1017 (4 seeds)', MATH['DB7'], MATH['HX1017'], 'value', 'two 7 MB plans, 9 points apart')
addpair('MATH', 'DB7 vs HG7 (4 seeds)', MATH['DB7'], MATH['HG7'], 'value')
addpair('MATH', 'HX1017 vs HG7 (4 seeds)', MATH['HX1017'], MATH['HG7'], 'value')
addpair('MATH', 'H7 vs HG7 (4 seeds)', MATH['H7'], MATH['HG7'], 'value')
addpair('MATH', 'P138A vs P138B (4 seeds)', MATH['P138A'], MATH['P138B'], 'value', 'E-0138 clean 2K Eq. 8 allocation vs horizon variant')
addpair('MATH', 'E-0136 A7 (Eq. 8 DP) vs G7 (GGA+PW), K off, 2 seeds', MATH['E136A7'], MATH['E136G7'], 'value', 'the only stored GGA+PW at 7 MB (no KV quantisation)')
# ZebraLogic (E-0156 zebra120, key exact; p1 5.79 bits, p2 7 MB, p3 6.44 bits)
addpair('Zebra', 'noise only: DP579 seeds 0-1 vs 2-3 (same plan)', Z('DP579', 'zebra', 'acc156')[:1], Z('DP579', 'zebra', 'acc156')[1:], 'exact', 'same plan, different seeds')
addpair('Zebra', 'noise only: P52DB77 seeds 0-1 vs 2-3 (same plan)', Z('P52DB77', 'zebra', 'acc156p2')[:1], Z('P52DB77', 'zebra', 'acc156p2')[1:], 'exact', 'same plan, different seeds')
addpair('Zebra', 'DP579 vs GGA579 (5.79 bits, 4 seeds)', Z('DP579', 'zebra', 'acc156'), Z('GGA579', 'zebra', 'acc156'), 'exact', 'Eq. 8 DP vs GGA+PW rule')
addpair('Zebra', 'DP644 vs GGA644 (6.44 bits, 4 seeds)', Z('DP644', 'zebra', 'acc156p3'), Z('GGA644', 'zebra', 'acc156p3'), 'exact')
addpair('Zebra', 'P52DB77 vs EQ8M47 (7 MB, menu without 3 bit, 4 seeds)', Z('P52DB77', 'zebra', 'acc156p2'), Z('EQ8M47', 'zebra', 'acc156p2'), 'exact', 'P52DB7 vs its menu-4 DP')
addpair('MATH', 'DP579 vs GGA579 (5.79 bits, 4 seeds, E-0156 items)', Z('DP579', 'math', 'acc156'), Z('GGA579', 'math', 'acc156'), 'value', 'E-0156 math120')
addpair('MATH', 'P52DB77 vs EQ8M47 (7 MB, E-0156 items, 4 seeds)', Z('P52DB77', 'math', 'acc156p2'), Z('EQ8M47', 'math', 'acc156p2'), 'value')
addpair('MATH', 'noise only: DP579 seeds 0-1 vs 2-3 (E-0156 items)', Z('DP579', 'math', 'acc156')[:1], Z('DP579', 'math', 'acc156')[1:], 'value', 'same plan, different seeds')
# ---------------- proxies for the five comparisons
P = res['pairs']
def pick(task, names): return [P[f'{task}: {n}'] for n in names]
SC = {  # comparison -> (MATH proxy pairs [low, high], Zebra proxy pairs [low, high]); low = same-plan noise only, high = the stored pair with the largest SE among the listed
 'a-DB7 (36 heads differ)': ('close', 'MATH', 'Zebra'), 'a-b (99)': ('far', 'MATH', 'Zebra'), 'c-HX1017 (75)': ('close', 'MATH', 'Zebra'), 'c-d (82)': ('far', 'MATH', 'Zebra'), 'a or c vs GGA+PW': ('gga', 'MATH', 'Zebra')}
LOWM = ['noise only: DB7 seeds 6-9 vs 10-13 (same plan)', 'noise only: HG7 6-9 vs 10-13 (same plan)'] if False else ['noise only: DB7 seeds 6-9 vs 10-13 (same plan)', 'noise only: HG7 6-9 vs 10-13 (same plan)']
HIGHM = ['DB7 vs HX1017 (4 seeds)', 'DB7 vs HG7 (4 seeds)', 'HX1017 vs HG7 (4 seeds)', 'H7 vs HG7 (4 seeds)', 'P138A vs P138B (4 seeds)']
GGAM = ['E-0136 A7 (Eq. 8 DP) vs G7 (GGA+PW), K off, 2 seeds', 'DP579 vs GGA579 (5.79 bits, 4 seeds, E-0156 items)']
LOWZ = ['noise only: DP579 seeds 0-1 vs 2-3 (same plan)', 'noise only: P52DB77 seeds 0-1 vs 2-3 (same plan)']
HIGHZ = ['P52DB77 vs EQ8M47 (7 MB, menu without 3 bit, 4 seeds)', 'DP579 vs GGA579 (5.79 bits, 4 seeds)', 'DP644 vs GGA644 (6.44 bits, 4 seeds)']
def vc(task, names):
    """max over the named stored pairs of each component, and of SE at 240 x 8"""
    c = pick(task, names); return dict(var_between=max(x['var_between'] for x in c), var_within=max(x['var_within'] for x in c), pairs=names)
PROX = {'MATH': {'low': vc('MATH', LOWM), 'high': vc('MATH', HIGHM), 'gga': vc('MATH', GGAM)}, 'Zebra': {'low': vc('Zebra', LOWZ), 'high': vc('Zebra', HIGHZ), 'gga': vc('Zebra', ['DP579 vs GGA579 (5.79 bits, 4 seeds)', 'DP644 vs GGA644 (6.44 bits, 4 seeds)'])}}
res['proxy'] = PROX
ZS = zinv(1 - 0.05 / (2 * 5)); Z1 = 1.959964
res['z_simultaneous_bonferroni_5'] = ZS
def se(v, n, s): return sqrt(v['var_between'] / n + v['var_within'] / (n * s))
CMP = {'a-DB7': 'low', 'a-b': 'high', 'c-HX1017': 'low', 'c-d': 'high', 'a|c vs GGA+PW': 'gga'}
tab = {}
for task in ('MATH', 'Zebra'):
    for n in (120, 240, 480):
        for s in (4, 8):
            row = {}
            for c, kind in CMP.items():
                v = PROX[task][kind]; e = se(v, n, s); row[c] = dict(proxy=kind, SE_pts=round(100 * e, 2), simultaneous_halfwidth_pts=round(100 * ZS * e, 2), single_halfwidth_pts=round(100 * Z1 * e, 2))
            tab[f'{task} n={n} s={s}'] = row
res['table'] = tab
# power at true +4 (a-b, 'high' proxy) and +3 (c-HX1017, 'low' proxy as the pair is closer; also 'high' as a bound), MATH
pw = {}
for n in (120, 240, 480):
    for s in (4, 8, 14, 22, 33):
        for nm, E, kind in (('a-b +4', .04, 'high'), ('c-HX1017 +3', .03, 'low'), ('c-HX1017 +3 (high-variance proxy)', .03, 'high')):
            e = se(PROX['MATH'][kind], n, s); pw[f'n={n} s={s} {nm}'] = dict(SE_pts=round(100 * e, 2), E_over_SE=round(E / e, 2), power_simultaneous=round(Phi(E / e - ZS), 3), power_single=round(Phi(E / e - Z1), 3), ci_excludes0_sim=bool(E / e >= ZS))
res['power_math'] = pw
# ---------------- cost per unit (measured): E-0157 P52DB7 MATH vLLM fq path; E-0156 timing files (240 units per file, one GPU each)
def sec_per_unit(files):
    t = n = 0
    for f in files:
        d = json.loads(open(f).readline()); t += d['sec']; n += d['n']
    return t / n
cm_e157 = 2306 / 480
cm = {a: sec_per_unit(glob.glob(f'{E156}/acc156*/timing_math_{a}_k*.jsonl')) for a in ('DP579', 'GGA579', 'P52DB77', 'EQ8M47', 'DP644', 'GGA644')}
cz = {a: sec_per_unit(glob.glob(f'{E156}/acc156*/timing_zebra_{a}_k*.jsonl')) for a in ('DP579', 'GGA579', 'P52DB77', 'EQ8M47', 'DP644', 'GGA644')}
res['sec_per_unit'] = dict(math_E0157_P52DB7=cm_e157, math_E0156=cm, zebra_E0156=cz)
cmu = cm_e157 / 3600; czu = cz['P52DB77'] / 3600; cr = 0.137    # GPU-h per plan-unit; RULER-hard 8/16/32K x 4 tasks x 50 items per plan (E-0108 prod: 0.135-0.139 GPU-h per arm, 600 rows)
res['gpuh_per_unit'] = dict(math=cmu, zebra=czu, ruler_hard_per_plan=cr, ruler_source='E-0108 jobs.jsonl E-0108-prod-K/K2/S5/K3S5/K2S5: 0.135, 0.137, 0.139, 0.138, 0.139 h (600 rows each, vLLM fq runner); not measured on packed engine')
NP = 7
des = {}
for n in (120, 240, 480):
    for s in (4, 8, 14, 22, 33):
        m = NP * n * s * cmu; z = NP * n * s * czu; r = NP * cr
        des[f'n={n} s={s}'] = dict(math_gpuh=round(m, 2), zebra_gpuh=round(z, 2), ruler_gpuh=round(r, 2), total_gpuh=round(m + z + r, 2), math_only_gpuh=round(m, 2))
res['design_cost_7plans'] = des
# cheapest design resolving both MATH targets: 80 % power at simultaneous z, items n (any), seeds s integer
best = []
for n in range(120, 1105, 60):
    for s in range(2, 60):
        ok = all(Phi(E / se(PROX['MATH'][k], n, s) - ZS) >= 0.8 for E, k in ((.04, 'high'), (.03, 'low')))
        okh = all(Phi(E / se(PROX['MATH'][k], n, s) - ZS) >= 0.8 for E, k in ((.04, 'high'), (.03, 'high')))
        if ok or okh:
            m = NP * n * s * cmu; tot = m + NP * n * s * czu + NP * cr
            best.append(dict(n=n, s=s, math_gpuh=round(m, 1), total_with_zebra_ruler=round(tot, 1), both_low_for_c=ok, both_high=okh))
res['math_designs_80pct_power_sim'] = sorted(best, key=lambda x: x['math_gpuh'])[:12]
res['math_designs_80pct_power_sim_high_only'] = sorted([b for b in best if b['both_high']], key=lambda x: x['math_gpuh'])[:8]
json.dump(res, open(sys.argv[1], 'w'), indent=1)
print('z_sim', round(ZS, 3)); print('GPU-h per unit math %.5f zebra %.5f' % (cmu, czu), 'sec/unit', {k: round(v, 2) for k, v in cm.items()}, {k: round(v, 2) for k, v in cz.items()})
for k, v in P.items(): print(f"{k:75s} n{v['n_items']} s{v['seeds']} diff {v['mean_diff_pts']:+6.2f} vb {v['var_between']:.4f} vw {v['var_within']:.4f}")
for k, v in PROX.items(): print(k, {a: (round(b['var_between'], 4), round(b['var_within'], 4)) for a, b in v.items()})
for k, v in tab.items(): print(k, {c: (x['SE_pts'], x['simultaneous_halfwidth_pts']) for c, x in v.items()})
for k, v in pw.items(): print(k, v)
for k, v in des.items(): print(k, v)
print(res['math_designs_80pct_power_sim']); print(res['math_designs_80pct_power_sim_high_only'])
