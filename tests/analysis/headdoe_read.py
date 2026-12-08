# 11-30 READ OF THE HEAD-GRANULAR K FEASIBILITY DOE (registered PROJECT.md 11-30). Uses mad_read.py's items / fams (8 calibration families,
# RULER 16K + LongBench-E). Per budget: identity vs base item-for-item (must be identical), each variant minus base (macro + item bootstrap
# CI), range of the random variants vs 2 x the bootstrap half-width, plus per-family differences and RULER answer margins / lengths.
import os, sys, json, csv, types, numpy as np
sys.modules.setdefault('torch', types.ModuleType('torch')); sys.path.insert(0, '.')
os.environ['M'] = 'Qwen3-8B'; mr = open('tests/analysis/mad_read.py').read(); exec(mr[mr.index("m = os.environ"):mr.index("X = {}")])
D = f'save/awq_table/2611301000_{m}_{T}_headdoe'; rng = np.random.default_rng(0)
A = list(csv.DictReader(open(D + '/archs.csv')))
for bud in sorted({r['budget'] for r in A}):
    rs = [r for r in A if r['budget'] == bud]; base = next(r for r in rs if r['variant'] == 'base'); Ib = items(int(base['idx']))
    if Ib is None: print(f'== {bud}: base not measured'); continue
    print(f'== budget {bud}')
    out = []
    for r in rs:
        if r['variant'] == 'base': continue
        I = items(int(r['idx']))
        if I is None: print(f'  {r["variant"]:8s}: not measured'); continue
        (Rh, Lh), (Rl, Ll) = I, Ib
        cR = {t: set(Rh[t]) & set(Rl[t]) for t in Rh}; cL = {t: set(Lh[t]) & set(Ll[t]) for t in Lh}
        Rh2, Rl2 = ({t: {k: v[t][k] for k in cR[t]} for t in v} for v in (Rh, Rl)); Lh2, Ll2 = ({t: {k: v[t][k] for k in cL[t]} for t in v} for v in (Lh, Ll))
        same = all(Rh2[t][k][0] == Rl2[t][k][0] for t in Rh2 for k in Rh2[t]) and all(Lh2[t][k][0] == Ll2[t][k][0] for t in Lh2 for k in Lh2[t])
        fd = fams(Rh2, Lh2) - fams(Rl2, Ll2); B = []
        for _ in range(1000):
            q = {t: rng.integers(0, len(Rh2[t]), len(Rh2[t])) for t in Rh2}; q.update({t: rng.integers(0, len(Lh2[t]), len(Lh2[t])) for t in Lh2}); B.append((fams(Rh2, Lh2, q) - fams(Rl2, Ll2, q)).mean())
        lo, hi = np.percentile(B, [2.5, 97.5]); mg = lambda R_: np.nanmean([x[2] for t in R_ for x in R_[t].values()])
        print(f'  {r["variant"]:8s}: macro {fd.mean():+.2f} [{lo:+.2f}, {hi:+.2f}]{" *" if lo > 0 or hi < 0 else "  "} identical items {same} | ' + ' '.join(f'{n} {x:+.1f}' for n, x in zip(FN, fd)) + f' | RULER margin {mg(Rh2) - mg(Rl2):+.3f}')
        if r['variant'].startswith('rand'): out.append((fd.mean(), (hi - lo) / 2))
    if out:
        v = np.array(out); print(f'  random variants: range {v[:, 0].max() - v[:, 0].min():.2f} vs 2 x half-width {2 * v[:, 1].mean():.2f} -> {"HEADROOM" if v[:, 0].max() - v[:, 0].min() > 2 * v[:, 1].mean() else "no headroom"} (by range)')
