# 12-01 ORACLE-PROBE PANEL JUDGE (amended rule, PROJECT.md; Codex R4_reg): C2 = symbolic S on majority-opposing queries (16K, seeds 1002 / 1003,
# common mask) vs J on the eligible arm-vs-s0le pairs (|d verdict| > 0.5, 8-family macro, HELMET-50 + LongBench 16K, paired hashes).
import os, sys, json, glob, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json'))
P = {}
for f in glob.glob('save/rule/Qwen3-8B_panel*.jsonl') + ['save/rule/Qwen3-8B_fresh.jsonl', 'save/rule/Qwen3-8B_fresh6.jsonl']:
    for x in map(json.loads, open(f)):
        if x['gen'] != 'symbolic' or x['L'] != 16384: continue
        t = x['tag']
        if t.startswith('path='): d, i = t[5:].rsplit('#', 1)
        else: w, i = t.split(':'); d = {'s0le': S0[0], 'finals': A['knapsack'][0]}[w]
        P[(d, int(i), x['seed'])] = x
J = {(x['dir'], int(x['idx'])): x['J'] for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
def c2(d, i):
    xs = [P.get((d, i, s)) for s in (1002, 1003)]
    if None in xs: return None, None
    return np.mean([r['S'] for x in xs for r in x['recs'] if r['maj_acc'] == 0]), [r['maj_acc'] == 0 for x in xs for r in x['recs']]
vm = lambda I0, I: np.mean([np.mean([np.mean([I[t][k][0] for k in set(I[t]) & set(I0[t])]) - np.mean([I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts]) for ts in FAM.values()])
ag = {'C2': [], 'J': []}; agm = {'C2': [], 'J': []}; tgt = {}
for b in (0, 3, 4, 6):
    I0 = items(S0[0], b); s0, m0 = c2(S0[0], b); j0 = J.get((S0[0], b))
    for d, i, nm in [r for r in rows if r[2] != 's0le' and ((r[0] == A['knapsack'][0] and r[1] == 2 * b + 1) or (r[0] != A['knapsack'][0] and r[1] == b))]:
        I = items(d, i); dv = vm(I0, I); v, m_ = c2(d, i); jj = J.get((d, i))
        if v is None or s0 is None: print(f'  b{b} {nm}: probe missing'); continue
        assert m_ == m0, 'mask differs'
        dc, dj = v - s0, (np.log(jj) - np.log(j0)) if jj and j0 else np.nan
        tag = ''
        if abs(dv) > 0.5:
            a1 = 0.5 if dc == 0 else float((dc < 0) == (dv > 0)); a2 = float((dj < 0) == (dv > 0)); ag['C2'].append(a1); ag['J'].append(a2)
            if nm not in ('knapsack', 'knapJ', 'grid'): agm['C2'].append(a1); agm['J'].append(a2)
            tag = f'ELIGIBLE C2 {"ok" if a1 == 1 else ("tie" if a1 == .5 else "x")} J {"ok" if a2 else "x"}'
        if nm == 'knapsack': tgt[b] = (dc < 0)
        print(f'  b{b} {nm:10s} verdict {dv:+.2f} | dC2 {dc:+.4f} | dlnJ {dj:+.3f} {tag}')
n = len(ag['C2']); print(f'eligible pairs {n}: C2 {sum(ag["C2"]):.1f} / {n}, J {sum(ag["J"]):.0f} / {n}; metric-pick arms C2 {sum(agm["C2"]):.1f} vs J {sum(agm["J"]):.0f} (n {len(agm["C2"])}); targets 5.155 {tgt.get(3)} 5.762 {tgt.get(6)}')
ok = sum(ag['C2']) >= 17 and tgt.get(3) and tgt.get(6) and sum(agm['C2']) >= sum(agm['J'])
print('C2 ->', 'EARNS COST REDESIGN (screen passed)' if ok else 'misses the screen')
