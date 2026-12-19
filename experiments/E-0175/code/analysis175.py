"""E-0175 analysis (written in p1 before any verdict row; sha256 in LOCK175.json).  Arms: nearest, quad (E-0173 rows, read only by this analysis), weyl (arXiv 2609.39185 as published), sr (plain stochastic rounding) at HX1017.
Paired by item, item-clustered over both engine seeds, B = 4,000, seed 175, 95 % percentile.  Tasks MATH 930, ZebraLogic 546 (no RULER, user G-99).
Contrasts: weyl-quad, weyl-nearest, sr-quad, sr-nearest, weyl-sr.  Capped share (a generation at the 16,384 cap is wrong) per contrast.
Flags (mechanical, MATH): X_beats_quad = (X - quad) 95 % lower bound > 0 ; X_at_least_quad = lower bound > -2.5 pp ; X_below_quad = upper bound < 0 ; same against nearest.  Zebra contrasts reported, not gated.
usage: analysis175.py rows.jsonl out.json      selftest: analysis175.py --selftest"""
import sys, json
import numpy as np
ARMS = ['nearest', 'quad', 'weyl', 'sr']; CON = [('weyl', 'quad'), ('weyl', 'nearest'), ('sr', 'quad'), ('sr', 'nearest'), ('weyl', 'sr')]; NB = 4000; MARGIN = 2.5
def load(rows, task):
    d = {}
    for r in rows:
        if r['task'] == task: d.setdefault(r['plan'], {}).setdefault(r['item'], []).append((r['correct'], r.get('capped', 0)))
    miss = [a for a in ARMS if a not in d]
    if miss: raise SystemExit(f'{task}: arms without rows: {miss}')
    items = sorted(set.intersection(*[set(d[p]) for p in ARMS]))
    M = np.array([[np.mean([c for c, _ in d[p][i]]) for i in items] for p in ARMS]); C = np.array([[np.mean([k for _, k in d[p][i]]) for i in items] for p in ARMS])
    return items, M, C, {p: sorted({len(d[p][i]) for i in items}) for p in ARMS}
def block(M, C, rng):
    n = M.shape[1]; idx = rng.integers(0, n, (NB, n)); Bm = np.stack([M[:, i].mean(1) for i in idx]); Bc = np.stack([C[:, i].mean(1) for i in idx]); mean = M.mean(1); cm = C.mean(1); res = {}
    for a, b in CON:
        ia, ib = ARMS.index(a), ARMS.index(b); bd = 100 * (Bm[:, ia] - Bm[:, ib]); d = 100 * float(mean[ia] - mean[ib]); bc = 100 * (Bc[:, ia] - Bc[:, ib]); cd = 100 * float(cm[ia] - cm[ib])
        res[f'{a}-{b}'] = dict(diff_pp=d, se_pp=float(bd.std(ddof=1)), ci95=[float(np.percentile(bd, 2.5)), float(np.percentile(bd, 97.5))], capped_diff_pp=cd, capped_ci95=[float(np.percentile(bc, 2.5)), float(np.percentile(bc, 97.5))])
    return dict(n_items=n, acc={p: 100 * float(mean[i]) for i, p in enumerate(ARMS)}, capped_share={p: 100 * float(cm[i]) for i, p in enumerate(ARMS)}, contrasts=res)
def analyse(rows, seed=175):
    rng = np.random.default_rng(seed); out = {}
    for task in ('math', 'zebra'):
        items, M, C, ns = load(rows, task); out[task] = block(M, C, rng); out[task]['seeds_per_item'] = ns
    out['decision'] = decide(out); return out
def decide(o):
    f = {}
    for x in ('weyl', 'sr'):
        for ref in ('quad', 'nearest'):
            c = o['math']['contrasts'][f'{x}-{ref}']; lo, hi = c['ci95']
            f[f'math_{x}_vs_{ref}'] = dict(diff_pp=c['diff_pp'], ci95=c['ci95'], beats=bool(lo > 0), at_least=bool(lo > -MARGIN), below=bool(hi < 0))
            z = o['zebra']['contrasts'][f'{x}-{ref}']; f[f'zebra_{x}_vs_{ref}'] = dict(diff_pp=z['diff_pp'], ci95=z['ci95'])
    return f
def selftest():
    rng = np.random.default_rng(0)
    rows = [dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(p == 'weyl' or i % 2 == 0), capped=0) for t in ('math', 'zebra') for p in ARMS for i in range(40) for s in (1, 2)]
    r = analyse(rows); c = r['math']['contrasts']['weyl-quad']; print('known answer weyl-quad: diff', c['diff_pp'], '(expected 50.0)'); assert abs(c['diff_pp'] - 50.0) < 1e-9
    assert abs(r['math']['contrasts']['sr-nearest']['diff_pp']) < 1e-9
    rows = []
    for t in ('math', 'zebra'):
        for i in range(600):
            z = rng.normal(0, .15)
            for p, m in zip(ARMS, (.50, .50, .44, .50)):
                for s in (1, 2): rows.append(dict(task=t, plan=p, item=f'{t}{i}', seed=s, correct=int(rng.random() < min(max(m + z, 0), 1)), capped=0))
    r = analyse(rows); c = r['math']['contrasts']['weyl-quad']; print('true -6 weyl-quad:', round(c['diff_pp'], 2), [round(x, 2) for x in c['ci95']], r['decision']['math_weyl_vs_quad']); assert r['decision']['math_weyl_vs_quad']['below']
    print('SELFTEST OK')
if __name__ == '__main__':
    if sys.argv[1] == '--selftest': selftest(); sys.exit(0)
    rows = [json.loads(l) for l in open(sys.argv[1])]
    json.dump(analyse(rows), open(sys.argv[2], 'w'), indent=1)
