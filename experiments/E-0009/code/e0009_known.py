"""E-0009 known-answer checks for the corrected analysis (audit round 0), on the SEALED design matrices (manifest unchanged).
Checks (no responses, no GPU):
  0. design: candidate cutoffs have below/at/above support in both splits (only c = 3 qualifies); eligible modules equal the
     sealed list; no aliased c = 3 (or raw-width) columns among eligible modules.
  1. predictor: the largest shortfall is not a sum (a configuration with two crossings predicts the same as one crossing).
  2. LOO: the vectorised criterion equals explicit per-fold fits (training-fold centering + constrained coefficient).
  3. noiseless single knee (cutoff 3): exact module + cutoff recovered; full bootstrap decision reported.
  4. noiseless two-module MAX knee on a pair whose discovery crossing pattern is unique among all single modules and pairs
     (pattern coincidences on 16 rows are counted and reported): both modules recovered; held-out hinge MSE 0; a SUM-of-shortfalls model with separate
     coefficients fitted on the same discovery data has positive held-out MSE (the case distinguishes max from sum).
  5. noiseless raw-linear and mean-only controls: no threshold win. A win means beating BOTH controls: both point gains > 0,
     or both simultaneous lower bounds > 0 (the per-budget decision). The point gain over raw widths alone is also reported.
    python3 -u tests/rloop/e0009_known.py --manifest M --out known_answer.json"""
import argparse, hashlib, itertools, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0009_lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--out', required=True); ap.add_argument('--B', type=int, default=500); a = ap.parse_args()
MAN = json.load(open(a.manifest)); MSHA = hashlib.sha256(open(a.manifest, 'rb').read()).hexdigest()
NE = 32; out = dict(manifest_sha=MSHA, cuts=L.CUTS, budgets={}); ok = True
rep = lambda y: np.repeat(np.asarray(y, float)[:, None], NE, 1)        # noiseless: every episode has the same damage

# 1. predictor unit test
W = np.array([[2, 2, 4], [2, 4, 4], [4, 4, 4], [3, 2, 3]])
x = L.max_shortfall(W, [0, 1], [3, 3]); unit = dict(widths=W.tolist(), max_shortfall=x.tolist(), sum_shortfall=(L.hinge(W[:, 0], 3) + L.hinge(W[:, 1], 3)).tolist())
unit['pass'] = bool(x.tolist() == [1, 1, 0, 1]); ok &= unit['pass']; out['predictor_unit'] = unit; print('[known] predictor', unit, flush=True)

for bk in MAN['budgets']:
    cf = [c for c in MAN['configs'] if c['budget'] == bk]
    Wd = np.array([c['widths'] for c in cf if c['split'] == 'disc']); Wh = np.array([c['widths'] for c in cf if c['split'] == 'hold'])
    sealed = MAN['budgets'][bk]['eligible_modules']; C = L.candidates(Wd, Wh, cuts=[2, 3, 4]); el = L.eligible(Wd, Wh)
    R = dict(n_candidates_by_cut={c: sum(1 for _, cc in C if cc == c) for c in (2, 3, 4)}, eligible_equal_sealed=bool(el.tolist() == sorted(sealed)),
             aliased_c3=len(L.alias_pairs_fast(Wd, el, [3])) + len(L.alias_pairs_fast(Wh, el, [3])),
             aliased_c3_raw=len(L.alias_pairs_fast(Wd, el, [3, 4])) + len(L.alias_pairs_fast(Wh, el, [3, 4])))
    R['design_pass'] = bool(R['eligible_equal_sealed'] and R['n_candidates_by_cut'][2] == 0 and R['n_candidates_by_cut'][4] == 0 and R['aliased_c3_raw'] == 0)
    cands = L.candidates(Wd, Wh); r = np.random.default_rng(77)
    # 2. LOO fast vs explicit
    diffs = []
    for t in range(300):
        k = int(r.integers(1, 4)); sel = [cands[i] for i in r.choice(len(cands), k, replace=False)]
        xx = L.max_shortfall(Wd, [j for j, _ in sel], [c for _, c in sel]); yy = r.normal(size=16) * 5 + 3 * xx * r.choice([-1, 1])
        diffs.append(abs(L.loo_fast(xx[None], yy)[0] - L.loo_explicit(xx, yy)) / max(1.0, L.loo_explicit(xx, yy)))
    R['loo_fast_vs_explicit_max_rel_diff'] = float(max(diffs)); R['loo_pass'] = bool(max(diffs) < 1e-9)
    res = []
    # 3. single knee
    for t in range(3):
        j = int(r.choice(el)); y = 5.0 * L.hinge(Wd[:, j], 3); yh = 5.0 * L.hinge(Wh[:, j], 3)
        m = L.discover(Wd, y, cands); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); d = L.decision(Wh, rep(yh), m, B=a.B, seed=t)
        res.append(dict(kind='knee', planted=[[j, 3]], found=list(zip(m['modules'], m['cutoffs'])), coef=m['coef'], loo_sse=m['loo_sse'],
                        recovered=(m['modules'] == [j] and m['cutoffs'] == [3]), **d))
    # 4. two-module max knee: pick a pair with both-crossed, single-crossed rows in both splits, OR column not equal to any single eligible column
    I = lambda Wm, j: (Wm[:, j] == 2)
    # identifiability on 16 discovery rows: the OR pattern of a pair can coincide with a single module or another pair
    pat = lambda v: tuple(v.astype(int))
    cnt = {}
    for j in el: cnt[pat(I(Wd, j))] = cnt.get(pat(I(Wd, j)), 0) + 1
    allpairs = list(itertools.combinations(el.tolist(), 2))
    for j1, j2 in allpairs: q = pat(I(Wd, j1) | I(Wd, j2)); cnt[q] = cnt.get(q, 0) + 1
    unique = [(j1, j2) for j1, j2 in allpairs if cnt[pat(I(Wd, j1) | I(Wd, j2))] == 1]
    pairs = [(j1, j2) for j1, j2 in unique
             if all((I(Wm, j1) & I(Wm, j2)).any() and (I(Wm, j1) & ~I(Wm, j2)).any() and (~I(Wm, j1) & I(Wm, j2)).any() for Wm in (Wd, Wh))]
    R['pair_identifiability'] = dict(n_pairs=len(allpairs), n_pairs_with_unique_disc_pattern=len(unique),
                                     frac_unique=len(unique) / len(allpairs), n_unique_with_single_and_double_crossings_both_splits=len(pairs))
    j1, j2 = pairs[int(r.integers(len(pairs)))]
    y = 5.0 * L.max_shortfall(Wd, [j1, j2], [3, 3]); yh = 5.0 * L.max_shortfall(Wh, [j1, j2], [3, 3])
    m = L.discover(Wd, y, cands); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); d = L.decision(Wh, rep(yh), m, B=a.B, seed=11)
    Xs = np.stack([L.hinge(Wd[:, j1], 3), L.hinge(Wd[:, j2], 3)], 1); bs = np.linalg.lstsq(Xs - Xs.mean(0), y - y.mean(), rcond=None)[0]
    Xh = np.stack([L.hinge(Wh[:, j1], 3), L.hinge(Wh[:, j2], 3)], 1); ps = (Xh - Xh.mean(0)) @ bs
    mse_sum = float(np.mean((yh - yh.mean() - ps) ** 2))
    res.append(dict(kind='max_knee_2', planted=[[j1, 3], [j2, 3]], found=list(zip(m['modules'], m['cutoffs'])), coef=m['coef'], loo_sse=m['loo_sse'],
                    recovered=(sorted(m['modules']) == sorted([j1, j2]) and m['cutoffs'] == [3, 3]),
                    both_crossed_rows_disc=int((I(Wd, j1) & I(Wd, j2)).sum()), both_crossed_rows_hold=int((I(Wh, j1) & I(Wh, j2)).sum()),
                    heldout_mse_max_model=d['mse']['hinge'], sum_model_coefs=bs.tolist(), heldout_mse_sum_model=mse_sum, distinguishes_max_from_sum=bool(mse_sum > 1e-6 and d['mse']['hinge'] < 1e-9), **d))
    # 5. controls
    j = int(r.choice(el)); y = -2.0 * Wd[:, j]; yh = -2.0 * Wh[:, j]
    m = L.discover(Wd, y, cands); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); d = L.decision(Wh, rep(yh), m, B=a.B, seed=21)
    res.append(dict(kind='raw_linear', planted=[j], found=list(zip(m['modules'], m['cutoffs'])), coef=m['coef'], threshold_win=bool((d['gain_mean'] > 1e-9 and d['gain_raw'] > 1e-9) or d['both_lb_pos']), **d))
    y = np.zeros(16); m = L.discover(Wd, y, cands); m['raw_coef'] = L.fit_raw(Wd, y, m['modules']); d = L.decision(Wh, rep(np.zeros(16)), m, B=a.B, seed=31)
    res.append(dict(kind='mean_only', found=list(zip(m['modules'], m['cutoffs'])), threshold_win=bool((d['gain_mean'] > 1e-9 and d['gain_raw'] > 1e-9) or d['both_lb_pos']), **d))
    R['cases'] = res
    R['pass'] = bool(R['design_pass'] and R['loo_pass'] and all(x['recovered'] for x in res if 'recovered' in x)
                     and all(x['distinguishes_max_from_sum'] for x in res if x['kind'] == 'max_knee_2') and not any(x.get('threshold_win') for x in res))
    ok &= R['pass']; out['budgets'][bk] = R
    print(f'[known] {bk}: design {R["design_pass"]} {R["n_candidates_by_cut"]} aliased {R["aliased_c3_raw"]}; loo diff {R["loo_fast_vs_explicit_max_rel_diff"]:.1e}', flush=True)
    for x in res: print(f'[known] {bk}: ' + json.dumps({k: v for k, v in x.items() if k != 'mse'}, default=float), flush=True)
out['pass'] = bool(ok)
json.dump(out, open(a.out, 'w'), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
print(f'[known] pass {ok}', flush=True)
