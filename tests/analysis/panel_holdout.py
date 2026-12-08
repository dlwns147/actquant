# 12-02 R9 deciding test (Claude vs Codex disagreement): held-out best-of-panel gain over s0le. Items split by the low bit of input_sha256
# (same split for every config); pick the best config by macro on half A, score its gain over s0le on half B, swap, average. Verdict data,
# evaluation only. Compared with the 0.51-point 80 %-power threshold (Codex R9).
import os, sys, json, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; vl = open('tests/analysis/verdict_len.py').read(); exec(vl[vl.index('import os'):vl.index('P = []')])
rows = json.load(open('save/rule/panel_rows.json'))
def macro(I, I0, half):
    return np.mean([np.mean([np.mean([I[t][k][0] - I0[t][k][0] for k in set(I[t]) & set(I0[t]) if (int(k[-1], 16) & 1) == half]) for t in ts]) for ts in FAM.values()])
for b in (0, 3, 4, 6):
    I0 = items(S0[0], b)
    arms = [(d, i, nm) for d, i, nm in rows if nm != 's0le' and ((d == A['knapsack'][0] and i == 2 * b + 1) or (d != A['knapsack'][0] and i == b))]
    It = {nm: items(d, i) for d, i, nm in arms}
    full = {nm: (macro(I, I0, 0) + macro(I, I0, 1)) / 2 for nm, I in It.items()}
    out = []
    for h in (0, 1):
        sel = {nm: macro(I, I0, h) for nm, I in It.items()}; best = max(sel, key=sel.get)
        g = max(sel[best], 0.0) if False else sel[best]
        held = macro(It[best], I0, 1 - h) if sel[best] > 0 else 0.0   # if no arm beats s0le on the selection half, keep s0le (gain 0)
        out.append((best if sel[best] > 0 else 's0le', sel[best], held))
    print(f'b{b}: hindsight best {max(full, key=full.get)} {max(max(full.values()), 0):+.2f}; split picks {[o[0] for o in out]}, selection-half gains {[round(o[1], 2) for o in out]}, HELD-OUT gain {np.mean([o[2] for o in out]):+.2f}  (threshold 0.51)')
