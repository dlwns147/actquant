# 12-02 R6 judge for the crossed-context metric M (registered rule = the C2 panel rule; verdict data only judge).
# Reports: eligible panel pairs (|d macro| > 0.5) vs s0le at b 0/3/4/6 for M, Dmean, own-span lp (control) and J; per-family sign
# agreement; all within-budget panel pair concordance with the macro (Codex's yardstick).
import os, sys, json, glob, types, itertools, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json'))
X = {}
for f in glob.glob('save/xctx/Qwen3-8B_M_p*.jsonl'):
    for x in map(json.loads, open(f)):
        t = x['tag']
        if t == 'fp16': X['fp16'] = x; continue
        d, i = t[5:].rsplit('#', 1); X[(d, int(i))] = x
J = {(x['dir'], int(x['idx'])): x['J'] for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
if 'fp16' in X: print(f"FP16 design check: M {X['fp16']['M']:.3f} Dmean {X['fp16']['Dmean']:+.3f} own {X['fp16']['own']:.2f}  ({'ok' if X['fp16']['M'] >= 0.6 else 'DESIGN FAILURE < 0.6'})")
MET = {'M': lambda x: x['M'], 'Dmean': lambda x: x['Dmean'], 'own': lambda x: x['own']}
def fam_d(I0, I):
    return {f: np.mean([np.mean([I[t][k][0] for k in set(I[t]) & set(I0[t])]) - np.mean([I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts]) for f, ts in FAM.items()}
ag = {m: [] for m in list(MET) + ['J']}; agm = {m: [] for m in ag}; tgt = {m: {} for m in ag}; famag = {m: {f: [] for f in FAM} for m in ag}; conc = {m: [] for m in ag}
for b in (0, 3, 4, 6):
    I0 = items(S0[0], b); x0 = X.get((S0[0], b)); j0 = J.get((S0[0], b))
    arms = [(S0[0], b, 's0le')] + [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    V = {}
    for d, i, nm in arms:
        if (d, i) not in X or x0 is None: print(f'  b{b} {nm}: probe missing'); continue
        fd = fam_d(I0, items(d, i)) if nm != 's0le' else {f: 0.0 for f in FAM}; V[(d, i, nm)] = (np.mean(list(fd.values())), fd)
        if nm == 's0le': continue
        dv = V[(d, i, nm)][0]; x = X[(d, i)]; jj = J.get((d, i))
        dm = {m: MET[m](x) - MET[m](x0) for m in MET}; dj = np.log(jj) - np.log(j0) if jj and j0 else np.nan
        good = {**{m: (0.5 if dm[m] == 0 else float((dm[m] > 0) == (dv > 0))) for m in MET}, 'J': float((dj < 0) == (dv > 0))}
        if nm == 'knapsack': tgt_ = {m: ((dm[m] > 0) if m in MET else (dj < 0)) for m in ag}; [tgt[m].__setitem__(b, tgt_[m]) for m in ag]
        tag = ''
        if abs(dv) > 0.5:
            for m in ag:
                ag[m].append(good[m])
                if nm not in ('knapsack', 'knapJ', 'grid'): agm[m].append(good[m])
            tag = 'ELIGIBLE ' + ' '.join(f'{m} {"ok" if good[m] == 1 else "x"}' for m in ag)
        for f, v in fd.items():
            if abs(v) > 0.5:
                for m in ag:
                    s_ = (dm[m] > 0) if m in MET else (dj < 0); famag[m][f].append(float(s_ == (v > 0)))
        print(f'  b{b} {nm:10s} macro {dv:+.2f} | dM {dm["M"]:+.3f} dDmean {dm["Dmean"]:+.3f} down {dm["own"]:+.3f} | dlnJ {dj:+.3f} {tag}')
    for (a1, b1) in itertools.combinations(V, 2):
        dv = V[a1][0] - V[b1][0]
        if abs(dv) <= 0.5 or (a1[0], a1[1]) not in X or (b1[0], b1[1]) not in X: continue
        for m in MET: conc[m].append(float((MET[m](X[(a1[0], a1[1])]) - MET[m](X[(b1[0], b1[1])]) > 0) == (dv > 0)))
        ja, jb = J.get((a1[0], a1[1])), J.get((b1[0], b1[1]))
        if ja and jb: conc['J'].append(float((ja < jb) == (dv > 0)))
n = len(ag['J'])
for m in ag: print(f'{m:6s} eligible {sum(ag[m]):.1f} / {n}; metric-pick arms {sum(agm[m]):.1f} / {len(agm[m])}; targets 5.155 {tgt[m].get(3)} 5.762 {tgt[m].get(6)}; all-pair concordance {np.mean(conc[m]) if conc[m] else float("nan"):.3f} (n {len(conc[m])})')
print('per-family sign agreement (pairs vs s0le with |family d| > 0.5):')
for f in FAM: print(f'  {f:10s} ' + ' '.join(f'{m} {np.mean(famag[m][f]) if famag[m][f] else float("nan"):.2f}' for m in ag) + f' (n {len(famag["J"][f])})')
ok = sum(ag['M']) >= 17 and tgt['M'].get(3) and tgt['M'].get(6) and sum(agm['M']) >= sum(agm['J'])
print('M ->', 'PASSES the registered screen' if ok else 'misses the registered screen')
