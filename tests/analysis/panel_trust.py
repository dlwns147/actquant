# 12-02 R7: how much does the J-pick lose to the best of the 40-config panel, per budget x family, and how wide is the verdict
# spread among configs J cannot separate (|ln J - min ln J| <= 0.03, the ln J noise)? Verdict data used only for evaluation.
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json'))
J = {(x['dir'], int(x['idx'])): x['J'] for x in map(json.loads, open('save/tail/Qwen3-8B_verdict.jsonl'))}
for b in (0, 3, 4, 6):
    I0 = items(S0[0], b)
    arms = [(S0[0], b, 's0le')] + [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    R = []
    for d, i, nm in arms:
        I = items(d, i)
        fd = {f: np.mean([np.mean([I[t][k][0] for k in set(I[t]) & set(I0[t])]) - np.mean([I0[t][k][0] for k in set(I[t]) & set(I0[t])]) for t in ts]) for f, ts in FAM.items()}
        R.append((nm, np.log(J[(d, i)]) if (d, i) in J else np.nan, np.mean(list(fd.values())), fd))
    lj = np.array([r[1] for r in R]); mn = np.nanmin(lj)
    print(f'budget {BUD[b] if "BUD" in dir() else b}: n {len(R)}')
    for nm, l, m, fd in sorted(R, key=lambda r: -r[2]):
        print(f'   {nm:10s} lnJ-min {l - mn:+.3f} macro(vs s0le) {m:+.2f} | ' + ' '.join(f'{f[:5]} {v:+.1f}' for f, v in fd.items()))
    ind = [r for r in R if r[1] - mn <= 0.03]
    print(f'   J-indistinguishable set (<= 0.03): {[r[0] for r in ind]}; macro spread {min(r[2] for r in ind):+.2f}..{max(r[2] for r in ind):+.2f}; best-of-panel {max(r[2] for r in R):+.2f}; s0le rank {1 + sorted([-r[2] for r in R]).index(-[r for r in R if r[0] == "s0le"][0][2])}/{len(R)}')
