"""E-0190 stage 5 CPU gate (plan.md "Stage 5 amendment"): byte DP on the two costs, cross-fitted held-out equal-byte exchange test, plans. Reads replay190w.py run files.
COSTS per (head, width): R = accumulated squared read error, O = squared delivered-output change, summed over histories; then alloc187.iso (clip >= 0, non-increasing in width), as the incumbent.
CROSS-FIT, both directions F = A, B: costs from the histories of fold F replayed with basis F; exchanges judged on the OTHER fold's histories replayed with basis F (out of sample for them).
EXCHANGES: from the base plan DB7 (benchmark-free), inside one layer: head a one menu step or more UP, head b DOWN by exactly the same bytes. ALL such pairs are enumerated.
  Predicted change under cost c: c[a, new] - c[a, old] + c[b, new] - c[b, old]. Measured change: |combined layer output change|^2 = v^T G v after minus before, summed over judge histories
  (cross-head cancellation included). DISAGREE = the two predicted changes have opposite signs (exact zeros excluded).
SCORE: share of disagreeing exchanges whose measured sign O's prediction gets right (R's share is 1 minus it); 95 % interval: bootstrap over judge histories (2,000, rng 0).
READING (amendment (3); the two thresholds are this file's choice): disagreeing share < 5 % of exchanges -> AGREE, keep R; else interval of O's share above 0.5 -> O; below 0.5 -> R;
  else NEITHER -> check cancellation before any generation. Same plan from R and O -> R. Reported beside it, not in the rule: the |measured|-weighted share, both directions apart, the measured
  output change of the whole plans on the judge histories, the share of exchanges whose cross-head term flips the sign.
FINAL PLANS: the DP on each cost summed over all 24 histories, each replayed with the other fold's basis; bits_W5R.npy, bits_W5O.npy, and bits_STAGE5.npy = the chosen one (not written if NEITHER).
DIFFS against DB7 and HX1017 are written after the plans and verdict, as a report only; neither choice nor weight nor rule reads HX1017.
usage: gate190w.py --runs out/w --db7 DB7.npy --outdir results/gate190w [--hx bits_HX1017.npy] [--long out/wl] [--boot 2000]"""
import os, sys, json, glob, argparse
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, '..', '..', 'E-0187', 'code'))
import alloc187 as AL                                                         # byte ledger hb / by / BUDGET and the exact DP
MENU = AL.MENU; NW = len(MENU); FOLDS = 'AB'; MIN_DIS = 0.05


def load(d):
    fs = sorted(x for x in glob.glob(d + '/*.npz') if '.tmp' not in x); assert fs, f'no run files in {d}'; o = [dict(np.load(f)) for f in fs]
    for x in o:
        assert list(x['widths']) == MENU and 'Oc' in x and float(x['lam']) == 32.0; assert np.array_equal(x['heads'], o[0]['heads']); x['own'] = str(x['own']); x['rid'] = str(x['rid'])
    assert len({x['rid'] for x in o}) == len(o)
    return o


def cost(D, hist, fold_of, key, bins=slice(None)):
    """[heads, widths] summed over the chosen histories; fold_of(d) = basis fold index used for history d"""
    return sum(d[key][:, fold_of(d), :, bins].reshape(d[key].shape[0], NW, -1).sum(-1) for d in D if hist(d))


def nonmono(c): return int((np.diff(c, axis=1) > 0).any(1).sum())


def plan(c, cap=None):
    """width per head: exact-byte DP on iso(c); cap in 256-B units (default: the incumbent budget)"""
    assert np.isfinite(c).all(); idx = AL.dp(AL.iso(c), AL.CAP if cap is None else cap); return np.array([MENU[i] for i in idx])


def idx_of(b): return np.array([MENU.index(int(x)) for x in b])


def exchanges(base_i):
    """all equal-byte (a up, b down) pairs of one layer from width indices base_i [H] -> int array [n, 4] = (a, new a, b, new b)"""
    u = AL.UNITS; H = len(base_i); up, dn = {}, {}
    for h in range(H):
        for t in range(NW):
            d = int(u[t] - u[base_i[h]])
            if d > 0: up.setdefault(d, []).append((h, t))
            elif d < 0: dn.setdefault(-d, []).append((h, t))
    o = [(a, ta, b, tb) for d in sorted(up) for a, ta in up[d] for b, tb in dn.get(d, []) if a != b]
    return np.array(o, dtype=int).reshape(-1, 4)


def pred_change(c, base_i, E):
    a, ta, b, tb = E.T; return c[a, ta] - c[a, base_i[a]] + c[b, tb] - c[b, base_i[b]]


def measured_change(G, base_i, E):
    """G [H*5, H*5] -> (total change of v^T G v per exchange, its diagonal-only part)"""
    a, ta, b, tb = E.T; v = np.zeros(len(G)); v[np.arange(len(base_i)) * NW + base_i] = 1.0; g = G @ v
    ids = np.stack([a * NW + ta, a * NW + base_i[a], b * NW + tb, b * NW + base_i[b]], 1); s = np.array([1.0, -1.0, 1.0, -1.0])
    quad = (G[ids[:, :, None], ids[:, None, :]] * (s[:, None] * s)).sum((1, 2))
    return 2 * (g[ids] * s).sum(1) + quad, (np.diag(G)[ids] * s).sum(1)


def plan_output(judge, f, b, H=32):
    """measured combined output change of a whole plan: sum over histories and layers of v^T G v"""
    ix = idx_of(b); tot = 0.0
    for d in judge:
        G = d['G'][:, f].sum(-1)
        for x, j in enumerate(d['layers']):
            v = np.arange(H) * NW + ix[x * H:(x + 1) * H]; tot += float(G[x][np.ix_(v, v)].astype(float).sum())
    return tot


def direction(D, base, F, judge, bins=slice(None), H=32):
    """one cross-fit direction: costs from fold F (basis F) of D, exchanges judged on `judge` histories with basis F -> dict of per-exchange arrays and per-history measured changes"""
    f = FOLDS.index(F); fit = lambda d: d['own'] == F; fof = lambda d: f
    assert all(d['own'] != F for d in judge) and judge, 'judge histories must be outside the fitting fold'
    heads = D[0]['heads']; assert len(base) == len(heads)
    cR, cO = AL.iso(cost(D, fit, fof, 'Rc')), AL.iso(cost(D, fit, fof, 'Oc')); bi = idx_of(base); nl = len(D[0]['layers'])
    dR, dO, M, Md = [], [], [], []
    for x in range(nl):
        s = slice(x * H, (x + 1) * H); E = exchanges(bi[s]); dR.append(pred_change(cR[s], bi[s], E)); dO.append(pred_change(cO[s], bi[s], E)); m, md = [], []
        for d in judge:
            G = d['G'][x, f].astype(float); G = G[..., bins].sum(-1) if G.ndim == 3 else G; t, td = measured_change(G, bi[s], E); m.append(t); md.append(td)
        M.append(np.stack(m)); Md.append(np.stack(md))
    return dict(dR=np.concatenate(dR), dO=np.concatenate(dO), M=np.concatenate(M, 1), Md=np.concatenate(Md, 1), cR=cR, cO=cO)


def shares(dirs, weights):
    """pooled over directions for given judge-history weights (list of [n_hist]) -> (share of disagreeing exchanges O gets right, |measured|-weighted share, number counted)"""
    num = den = wn = wd = 0.0
    for x, w in zip(dirs, weights):
        m = w @ x['M'][:, x['dis']]; ok = m != 0; right = np.sign(x['dO'][x['dis']]) == np.sign(m)
        num += (right & ok).sum(); den += ok.sum(); wn += np.abs(m)[right & ok].sum(); wd += np.abs(m)[ok].sum()
    return (num / den if den else float('nan')), (wn / wd if wd else float('nan')), int(den)


def exchange_test(dirs, boot=2000, seed=0):
    for x in dirs: x['dis'] = (np.sign(x['dR']) * np.sign(x['dO'])) < 0
    n = sum(len(x['dR']) for x in dirs); nd = sum(int(x['dis'].sum()) for x in dirs); ones = [np.ones(len(x['M'])) for x in dirs]
    o = dict(exchanges=n, disagree=nd, disagree_share=nd / max(n, 1))
    if nd:
        s, sw, c = shares(dirs, ones); rng = np.random.default_rng(seed)
        bs = np.array([shares(dirs, [np.bincount(rng.integers(0, len(x['M']), len(x['M'])), minlength=len(x['M'])).astype(float) for x in dirs])[:2] for _ in range(boot)])
        o.update(O_right=s, O_right_ci=np.nanpercentile(bs[:, 0], (2.5, 97.5)).tolist(), O_right_weighted=sw, O_right_weighted_ci=np.nanpercentile(bs[:, 1], (2.5, 97.5)).tolist(), counted=c,
                 per_direction=[dict(zip(('O_right', 'O_right_weighted', 'counted'), shares([x], [w]))) for x, w in zip(dirs, ones)])
    m = [w @ x['M'] for x, w in zip(dirs, ones)]; md = [w @ x['Md'] for x, w in zip(dirs, ones)]
    o['cross_term_flips_sign'] = float(sum((np.sign(a) != np.sign(b)).sum() for a, b in zip(m, md)) / max(n, 1))
    for k, key in (('R', 'dR'), ('O', 'dO')):
        o[f'{k}_sign_right_all_exchanges'] = float(sum((np.sign(x[key]) == np.sign(a)).sum() for x, a in zip(dirs, m)) / max(n, 1))
    return o


def reading(t, same_plan):
    if same_plan: return 'R', 'R and O give the same plan: R kept'
    if t['disagree_share'] < MIN_DIS: return 'R', f'AGREE (disagreeing share {t["disagree_share"]:.3f} < {MIN_DIS}): R'
    lo, hi = t['O_right_ci']
    if lo > 0.5: return 'O', 'O better on the disagreeing exchanges'
    if hi < 0.5: return 'R', 'R better on the disagreeing exchanges'
    return 'NEITHER', 'neither: check cancellation before any generation'


def diffs(b, ref, H=32):
    lm = lambda x: x.reshape(-1, H).sum(1)
    d = (lm(b) - lm(ref)).astype(int)
    return dict(heads_differ=int((b != ref).sum()), up=int((b > ref).sum()), down=int((b < ref).sum()), bits_by_layer=d.tolist(), net_bits_layers_12_14=int(d[12:15].sum()) if len(d) > 14 else None)


def analyse(D, base, boot=2000, long=None, H=32):
    """D: short run files; base: DB7 widths; long: optional long run files. -> (result dict, {'W5R': bits, 'W5O': bits}). HX1017 is not an argument."""
    dirs, per_dir = [], []
    for F in FOLDS:
        judge = [d for d in D if d['own'] != F]; x = direction(D, base, F, judge, H=H); bR, bO = plan(x['cR'], cap_of(base)), plan(x['cO'], cap_of(base)); f = FOLDS.index(F); dirs.append(x)
        per_dir.append(dict(fit_fold=F, judge=[d['rid'] for d in judge], heads_R_vs_O=int((bR != bO).sum()), judged_output={n: plan_output(judge, f, b, H) for n, b in (('R', bR), ('O', bO), ('DB7', base))}))
    other = lambda d: 1 - FOLDS.index(d['own']); cR, cO = (cost(D, lambda d: True, other, k) for k in ('Rc', 'Oc')); plans = dict(W5R=plan(cR, cap_of(base)), W5O=plan(cO, cap_of(base)))
    t = exchange_test(dirs, boot); choice, why = reading(t, bool(np.array_equal(plans['W5R'], plans['W5O'])))
    res = dict(histories=len(D), test=t, directions=per_dir, choice=choice, reading=why, heads_non_monotone=dict(R=nonmono(cR), O=nonmono(cO)), heads_R_vs_O_final=int((plans['W5R'] != plans['W5O']).sum()),
               bytes={k: int(AL.by(b)) for k, b in plans.items()}, histogram={k: {w: int((b == w).sum()) for w in MENU} for k, b in plans.items()})
    if long:
        ld = []
        for F in FOLDS:
            judge = [d for d in long if d['own'] != F]
            if judge and judge[0]['G'].shape[-1] == 2: ld.append(direction(D, base, F, judge, bins=[1], H=H))       # costs: short records; judged: reads >= 1024
        if ld:
            res['long_late_reads'] = exchange_test(ld, boot)
            cl = {k: cost(long, lambda d: True, other, k, [1]) for k in ('Rc', 'Oc')}
            res['long_late_reads']['heads_differ_long_cost_plan_vs_final'] = dict(R=int((plan(cl['Rc'], cap_of(base)) != plans['W5R']).sum()), O=int((plan(cl['Oc'], cap_of(base)) != plans['W5O']).sum()))
    return res, plans


def cap_of(base):
    """the DP capacity: the incumbent budget for 768 heads; for a subset (smoke, tests) the bytes of the base plan"""
    return AL.CAP if len(base) == AL.n else int(sum(AL.hb(int(x)) for x in base) // AL.UNIT)


def main():
    p = argparse.ArgumentParser(); p.add_argument('--runs', required=True); p.add_argument('--db7', required=True); p.add_argument('--outdir', required=True); p.add_argument('--hx', default=''); p.add_argument('--long', default=''); p.add_argument('--boot', type=int, default=2000)
    a = p.parse_args(); D = load(a.runs); ix = D[0]['heads'][:, 0] * 32 + D[0]['heads'][:, 1]; db7 = np.load(a.db7).astype(int)[ix]; os.makedirs(a.outdir, exist_ok=True)
    res, plans = analyse(D, db7, a.boot, load(a.long) if a.long else None)
    for k, b in plans.items(): np.save(f'{a.outdir}/bits_{k}.npy', b)
    if res['choice'] != 'NEITHER': np.save(f'{a.outdir}/bits_STAGE5.npy', plans['W5' + res['choice']])
    refs = dict(DB7=db7)
    if a.hx: refs['HX1017'] = np.load(a.hx).astype(int)[ix]
    res['report_only_plan_diffs'] = {f'{k} - {n}': diffs(b, r) for k, b in plans.items() for n, r in refs.items()}
    json.dump(res, open(f'{a.outdir}/gate.json', 'w'), indent=1, default=AL._jd); print(json.dumps(res, indent=1, default=AL._jd))


if __name__ == '__main__': main()
