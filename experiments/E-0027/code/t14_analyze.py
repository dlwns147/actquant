"""E-0027 analysis for t14_redund rows. Modes:  --selftest | --gate DIR | --analyze DIR --rung A|B --out DIR
Rows files: DIR/rows/{fp16,W_lean_A,KVq_lean_A,W_lean_B,KVq_lean_B}.jsonl (one row per arm, cond, item)."""
import argparse, json, os, sys
import numpy as np
CONDS = ['S_early', 'S_late', 'R']
def load(p):
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []
def table(rows, key='exact'):
    t = {}
    for r in rows:
        if r['cond'] in CONDS: t.setdefault(r['item_id'], {})[r['cond']] = r[key]
    return {i: v for i, v in t.items() if len(v) == 3}
def contrast(E, K, nboot=10000, seed=0):
    """E, K: (n,3) arrays [S_early,S_late,R] for W_lean and KVq_lean, same items. Paired joint bootstrap over items."""
    d = K - E; s_i = d[:, :2].mean(1); r_i = d[:, 2]; n = len(d)
    rng = np.random.default_rng(seed); ix = rng.integers(0, n, (nboot, n))
    S = s_i[ix].mean(1); R = r_i[ix].mean(1); I = R - S
    q = lambda x, p: np.percentile(x, p)
    S_ci = (q(S, 1.25), q(S, 98.75)); R_ci = (q(R, 1.25), q(R, 98.75)); I_ci = (q(I, 2.5), q(I, 97.5))
    rev = float((S_ci[0] > 0 and R_ci[1] < 0) or (S_ci[1] < 0 and R_ci[0] > 0))
    lo, hi = I_ci
    return dict(S=float(s_i.mean()), R=float(r_i.mean()), RmS=float(r_i.mean() - s_i.mean()), S_ci975=S_ci, R_ci975=R_ci, RmS_ci95=I_ci,
                reversal_resolved=rev, interaction_dist_lo=float(0 if lo <= 0 <= hi else min(abs(lo), abs(hi))), interaction_abs_hi=float(max(abs(lo), abs(hi))),
                sd_RmS_item=float((r_i - s_i).std(ddof=1)), halfwidth95=float((hi - lo) / 2))
def selftest():
    rng = np.random.default_rng(1); n = 400; z = np.zeros(n); z[rng.permutation(n)[:200]] = 1; E = np.tile(z[:, None], (1, 3))
    # planted: S gap -0.075 (30 of 200 ones dropped in both single conds), R gap +0.075 (30 of 200 zeros raised) => R-S = +0.15, sign reversal
    K = E.copy(); ones = np.flatnonzero(z == 1); zeros = np.flatnonzero(z == 0)
    K[rng.permutation(ones)[:30], :2] = 0; K[rng.permutation(zeros)[:30], 2] = 1
    c1 = contrast(E, K); assert c1['reversal_resolved'] == 1 and c1['interaction_dist_lo'] > 0.05, c1
    # planted 0: independent noise flips in every condition at 4%, per-item SD of R-S about 0.2; no R-specific effect
    K0 = E.copy()
    for k in range(3): fl = rng.random(n) < 0.04; K0[fl, k] = 1 - K0[fl, k]
    c0 = contrast(E, K0); assert c0['interaction_abs_hi'] < 0.05 and c0['sd_RmS_item'] < 0.4 and c0['reversal_resolved'] == 0, c0
    print('selftest ok', dict(planted_RmS=round(c1['RmS'], 3), dist_lo=round(c1['interaction_dist_lo'], 3), null_abs_hi=round(c0['interaction_abs_hi'], 3), null_sd=round(c0['sd_RmS_item'], 3)))
def gate(D):
    fp = load(f'{D}/rows/fp16.jsonl'); first30 = {r['item_id'] for r in fp if r['cond'] == 'S_early'}; ids = sorted(first30, key=lambda x: [int(v) for v in x.split('-')])
    out = {}
    ordered = [(s, j) for j in range(100) for s in range(4)][:30]; ids30 = [f'{s}-{j}' for s, j in ordered]
    out['G0'] = {c: sum(r['exact'] for r in fp if r['cond'] == c and r['item_id'] in ids30) for c in CONDS}; out['G0_pass'] = all(v >= 27 for v in out['G0'].values())
    for rg in 'AB':
        m = {}
        for arm in ('W_lean', 'KVq_lean'):
            t = table(load(f'{D}/rows/{arm}_{rg}.jsonl')); t = {i: v for i, v in t.items() if i in ids30}
            m[arm] = float(np.mean([(v['S_early'] + v['S_late']) / 2 for v in t.values()])) if t else None; m[arm + '_n'] = len(t)
        out[rg] = m; out[rg + '_pass'] = all(m[a] is not None and m[a + '_n'] == 30 and 0.15 <= m[a] <= 0.85 for a in ('W_lean', 'KVq_lean'))
    out['rung'] = 'A' if out['A_pass'] else 'B' if out['B_pass'] else None
    print(json.dumps(out, indent=1)); return out
def analyze(D, rung, O):
    os.makedirs(O, exist_ok=True)
    T = {a: table(load(f'{D}/rows/{a}.jsonl')) for a in ('fp16', f'W_lean_{rung}', f'KVq_lean_{rung}')}
    ids = sorted(set.intersection(*[set(t) for t in T.values()]), key=lambda x: [int(v) for v in x.split('-')]); n = len(ids)
    A = {a: np.array([[T[a][i][c] for c in CONDS] for i in ids], float) for a in T}
    c = contrast(A[f'W_lean_{rung}'], A[f'KVq_lean_{rung}'])
    mets = {'fp16': {}, 'W_lean': {}, 'KVq_lean': {}}
    names = {'fp16': 'fp16', f'W_lean_{rung}': 'W_lean', f'KVq_lean_{rung}': 'KVq_lean'}
    pu = []
    for a, g in names.items():
        for k, cn in enumerate(CONDS): mets[g][f'exact_{cn}'] = {g: None}
    metrics = {f'exact_{cn}': {names[a]: [float(A[a][:, k].mean())] for a in names} for k, cn in enumerate(CONDS)}
    metrics.update({m: {'contrast': [c[m]]} for m in ('reversal_resolved', 'interaction_dist_lo', 'interaction_abs_hi')})
    for a, g in names.items():
        for k, cn in enumerate(CONDS):
            for i, v in zip(ids, A[a][:, k]): pu.append(dict(metric=f'exact_{cn}', group=g, unit=i, value=float(v)))
    for i, s_, r_ in zip(ids, ((A[f'KVq_lean_{rung}'] - A[f'W_lean_{rung}'])[:, :2].mean(1)), (A[f'KVq_lean_{rung}'] - A[f'W_lean_{rung}'])[:, 2]):
        pu += [dict(metric='gap_S', group='contrast', unit=i, value=float(s_)), dict(metric='gap_R', group='contrast', unit=i, value=float(r_))]
    json.dump(metrics, open(f'{O}/metrics.json', 'w'), indent=1)
    with open(f'{O}/per_unit.jsonl', 'w') as f:
        for r in pu: f.write(json.dumps(r) + '\n')
    # diagnostics: C-0101 (two-copy vs better single), C-0100 (damage ratio), failure classes, sanity (a),(e)
    diag = dict(n_items=n, rung=rung, contrast=c, fp16_sanity_a_min_exact=float(A['fp16'].mean(0).min()))
    rows = {a: load(f'{D}/rows/{a}.jsonl') for a in T}
    lp = {a: {(r['item_id'], r['cond']): r['gold_lp_span'] for r in rows[a]} for a in T}
    fr = {(r['item_id']): r['gold_lp_span'] for r in rows['fp16'] if r['cond'] == 'R'}; rep = [(r['item_id'], r['gold_lp_span']) for r in rows['fp16'] if r['cond'] == 'R_rep']
    diag['sanity_e_max_abs_diff'] = max([abs(v - fr[i]) for i, v in rep], default=None)
    rng = np.random.default_rng(1); ix = rng.integers(0, n, (10000, n))
    for a, g in names.items():
        if g == 'fp16': continue
        dmg = {cn: np.array([lp['fp16'][(i, cn)] - lp[a][(i, cn)] for i in ids]) for cn in CONDS}
        ratio = dmg['R'] / np.maximum(1e-9, (dmg['S_early'] + dmg['S_late']) / 2)
        rr = [dmg['R'][b].mean() / (dmg['S_early'][b].mean() / 2 + dmg['S_late'][b].mean() / 2) for b in ix[:2000]]
        two = A[a][:, 2]; best = np.maximum(A[a][:, 0], A[a][:, 1]); bs = A[a][:, :2].max(0)
        d101 = [two[b].mean() - A[a][b, :2].mean(0).max() for b in ix]
        diag[g] = dict(mean_damage={k: float(v.mean()) for k, v in dmg.items()}, damage_ratio=float(dmg['R'].mean() / ((dmg['S_early'].mean() + dmg['S_late'].mean()) / 2)), damage_ratio_ci95=[float(np.percentile(rr, 2.5)), float(np.percentile(rr, 97.5))],
                       R_minus_best_single=float(two.mean() - A[a][:, :2].mean(0).max()), R_minus_best_single_ci95=[float(np.percentile(d101, 2.5)), float(np.percentile(d101, 97.5))])
        fc = {}
        for cn in CONDS:
            rr_ = [r for r in rows[a] if r['cond'] == cn and r['item_id'] in set(ids)]
            fc[cn] = dict(correct=sum(r['exact'] for r in rr_), prefix_then_wrong=sum(1 for r in rr_ if not r['exact'] and r['prefix_correct_chars'] > 0), wrong_from_start=sum(1 for r in rr_ if not r['exact'] and r['prefix_correct_chars'] == 0))
        diag[g]['failure_classes'] = fc
    json.dump(diag, open(f'{O}/analysis.json', 'w'), indent=1); print(json.dumps(diag['contrast'], indent=1))
if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--selftest', action='store_true'); ap.add_argument('--gate'); ap.add_argument('--analyze'); ap.add_argument('--rung'); ap.add_argument('--out')
    a = ap.parse_args()
    if a.selftest: selftest()
    if a.gate: gate(a.gate)
    if a.analyze: analyze(a.analyze, a.rung, a.out)
