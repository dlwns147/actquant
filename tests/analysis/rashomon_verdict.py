# 11-23 REGISTERED (PROJECT.md 'RASHOMON SELECTION'): the standard comparison on the 16K 8-family verdict for every arm -
# per-budget macro and the paired verdict vs the knapsack-FP16 (h12_judge.verdict), the 2-D hypervolume of each arm's
# (memory, macro) points w.r.t. a fixed reference point (the largest budget's memory, the lowest macro of any arm) and its ratio to
# the union front, and a Wilcoxon signed-rank test over budgets of (arm - knapsack-FP16). Arms whose row equals S0 reuse S0's rows.
# Usage: M=<model> python3 tests/analysis/rashomon_verdict.py
import os, sys, json, csv, glob, numpy as np
from scipy.stats import wilcoxon
exec(open('tests/analysis/h12_judge.py').read().split('for m,res in HP.items()')[0])
m = os.environ.get('M', 'Qwen3-8B'); Q = m.startswith('Qwen')
S0P = f'save/awq_table/2611030000_{m}_{TAG}_p2sel_moo4_keep'
KN = f'save/awq_table/2611101700_{m}_{TAG}_finals' if Q else f'save/awq_table/2610150100_{m}_{TAG}_mckpfp16keep'; kf = (lambda i: 2 * i + 1) if Q else (lambda i: i)
ARMS = {'S0': S0P, 'grid': f'save/awq_table/2611230600_{m}_{TAG}_grid', 'knapJ': f'save/awq_table/2611230400_{m}_{TAG}_knapJ',
        'rashR1': f'save/awq_table/2611230600_{m}_{TAG}_rashR1', 'rashR2': f'save/awq_table/2611230600_{m}_{TAG}_rashR2', 's0le': f'save/awq_table/2611231600_{m}_{TAG}_s0le', 'jrsel': f'save/awq_table/2611231945_{m}_{TAG}_jrsel',
        'nv8sel': f'save/awq_table/2611241010_{m}_{TAG}_nv8250sel', 'jctlsel': f'save/awq_table/2611241010_{m}_{TAG}_jctl250sel',
        'selm_prbf': f'save/awq_table/2611250200_{m}_{TAG}_selm_prbf', 'rjsd': f'save/awq_table/2611261930_{m}_{TAG}_rjsdpick', 'sgap': f'save/awq_table/2611270330_{m}_{TAG}_sgappick', 'genome': f'save/awq_table/2611271930_{m}_{TAG}_genomepick'}   # 11-25 registered selection model (prbf) picks   # 11-24 PRIOR-GUIDED SEARCH finals
S0 = list(csv.DictReader(open(S0P + '/archs.csv')))[:10]; B = [r['budget'] for r in S0]
def rows(arm, i):
    if arm == 'S0': return load(S0P, H, L, i)
    D = ARMS[arm]
    if not os.path.exists(D + '/archs.csv'): return None
    R = list(csv.DictReader(open(D + '/archs.csv')))
    r = [x for x in R if int(x['idx']) == i]
    if not r: return None
    if r[0].get('same_as_s0') == 'True': return load(S0P, H, L, i)
    if r[0].get('same_as_s0le') == 'True': return rows('s0le', i)   # 11-23 jrsel rows equal to s0le reuse its benchmarks
    x = load(D, H, L, i)
    if arm in ('nv8sel', 'jctlsel', 'selm_prbf') and not x:   # 11-24: finals identical to an already-benchmarked arm's pick at this idx reuse it
        k_ = json.dumps(json.loads(r[0]['arch_json']), sort_keys=True)
        for o_ in ('s0le', 'jrsel', 'nv8sel', 'jctlsel', 'selm_prbf'):
            if o_ == arm or not os.path.exists(ARMS[o_] + '/archs.csv'): continue
            q_ = [y for y in csv.DictReader(open(ARMS[o_] + '/archs.csv')) if int(y['idx']) == i]
            if q_ and json.dumps(json.loads(q_[0]['arch_json']), sort_keys=True) == k_:
                z_ = load(ARMS[o_], H, L, i) if o_ in ('nv8sel', 'jctlsel') else rows(o_, i)
                if z_: return z_
    if arm == 'rashR2' and (x is None or not x):   # 11-23: R2 rows identical to R1 were not re-run (duplicate benchmark tasks cancelled)
        R1 = [y for y in csv.DictReader(open(ARMS['rashR1'] + '/archs.csv')) if int(y['idx']) == i]
        if R1 and json.loads(R1[0]['arch_json']) == json.loads(r[0]['arch_json']): return rows('rashR1', i)
    return x
def macro(x):
    if x is None or any(t not in x for ts in FAM.values() for t in ts): return None
    return np.mean([np.mean([np.mean(list(x[t].values())) for t in ts]) for ts in FAM.values()])
pts = {}; diffs = {}
print(f'== {m} (16K, 8 families; verdict vs knapsack-FP16)')
for i, b in enumerate(B):
    kn = load(KN, H, L, kf(i)); km = macro(kn); line = f'  {b}: knapsack {km:.2f}' if km is not None else f'  {b}: knapsack n/a'
    pts.setdefault('knapsack', []).append((float(b), km))
    for arm in ARMS:
        x = rows(arm, i); mx = macro(x); pts.setdefault(arm, []).append((float(b), mx))
        if mx is None or km is None: line += f' | {arm} n/a'; continue
        v = verdict(x, kn); diffs.setdefault(arm, []).append(mx - km); line += f' | {arm} {mx:.2f} {v[0]}'
    print(line)
allv = [s for P in pts.values() for _, s in P if s is not None]
if allv:
    ref = (max(float(b) for b in B), min(allv))
    def hv(P):
        P = sorted([(m_, s) for m_, s in P if s is not None]); area, best = 0.0, ref[1]
        for k, (m_, s) in enumerate(P):            # staircase: score achievable at memory <= m_ is the running max
            best = max(best, s); nxt = P[k + 1][0] if k + 1 < len(P) else ref[0]; area += (nxt - m_) * (best - ref[1])
        return area
    U = [(mm, max(s for P in pts.values() for m2, s in P if m2 == mm and s is not None)) for mm in sorted({mm for P in pts.values() for mm, s in P if s is not None})]
    hu = hv(U)
    for arm, P in pts.items():
        n = sum(s is not None for _, s in P)
        print(f'  {arm:9s}: budgets {n}/10, hypervolume ratio to the union front {hv(P) / hu:.3f}' + (f', Wilcoxon vs knapsack p {wilcoxon(diffs[arm]).pvalue:.3f} (median diff {np.median(diffs[arm]):+.2f})' if arm in diffs and len(diffs[arm]) >= 6 and any(diffs[arm]) else ''))
