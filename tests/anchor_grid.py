"""ANCHOR-GRID BASELINE (user, 2026-09-26): manually selected W / KV anchor configs taken from the
stage-1 fronts, combined as a full W x KV grid, measured, and selected per budget -- i.e. the
two-stage pipeline WITHOUT the stage-2 joint search. It isolates what stage 2 adds over "search
each axis, then pick hand-chosen operating points and combine them".

Anchor rule (no tuning on benchmark labels):
  W  : the lowest-loss stage-1 W archive member within +-half a step of each wbits level
       2.25, 2.375, ..., 4.25 (17 levels)
  KV : the same on the KV archive at eff_kvbits 1.25, 1.50, ..., 4.25 (13 levels)
  The front ends are the uniform configs (uniform 2-bit W = 2.25 bits incl. scales, uniform
  4-bit = 4.25), so uniform anchors are included by construction.
Writes <out>/grid.stats (archive rows [arch, 0.0, wbits, eff_kvbits]) for tests/rescore_archive.py
--axis joint, then post_search --second_expr on the merged, MEASURED iter_0.stats.

    python tests/anchor_grid.py --w_stats <W iter_N.stats> --kv_stats <KV iter_N.stats> --out <dir>

--compose (finding 123, 2026-09-28): COMPOSITION-FIRST stage 2 (Pareto algebra + a calibrated
composition model) instead of a GA over the 336-gene genome. W and KV touch disjoint modules, so every
joint config is a pair (W member, KV member) of the stage-1 archives and memory is exactly additive.
  1. calibrate a predictor of log L_joint from the pair's stage-1 losses f / g (W at KV 4-bit, KV at W
     4-bit) and its (wbits, eff_kvbits) on --n_calib space-filling MEASURED products (the measured
     anchor grid is the natural source): default a GP (Matern-5/2, ARD) -- fitted on 30 pairs, median
     error 1.6% / 1.3%, max 19% / 10% (Llama / Qwen) on ~500 other measured products; the cubic
     polynomial ('--predictor poly') is as accurate in-range but extrapolates to 86% / 503% errors;
  2. cover the (wbits, eff_kvbits) PLANE -- no memory, budget or context length: per (dw x dk) cell the
     predicted-best pair, then eps-Pareto pruning (drop a cell if a cell with <= bits on both axes is
     predicted within (1+eps)), so bits that buy less than eps are not measured (Laumanns-style eps-
     boxes); pairs already measured are skipped. Offline (finding 125): cells 0.0625 x 0.125, eps 1%
     -> front regret 0.7% / 1.3% at ~190 / 250 evaluations vs the 221-point grid's 9.8% / 9.4% at a
     quarter-step tolerance;
  3. measure them (rescore_archive --axis joint) and hand grid + composed to post_search.
Diagnostic (96 / 88 pairs, top-8 per window): held-out docs 8-15, best per window vs grid -2.6% /
-1.1% (Llama wins 10/12 windows) vs NSGA stage 2 (3,500 evals) -0.9% / -0.6% and elite (5,100) -2.1% /
-0.8%.

    python tests/anchor_grid.py --compose --w_stats <W> --kv_stats <KV> --calib_stats <measured grid
        iter_0.stats> [--n_calib 20 --dw 0.0625 --dk 0.125 --eps 0.01] [--exclude_stats ...] --out <dir>

--refine (finding 148, 2026-09-29): the AUTOMATIC, fine-grained anchor grid -- adaptive refinement of the
measured grid, no surrogate. Rows = the W anchors, columns = the KV anchors of the measured grid (--calib_stats);
the gap between two adjacent rows is worth splitting by how much the MEASURED joint loss jumps across it
(mean over the columns of |log L(row a) - log L(row b)|: the staircase regret of skipping the gap under a uniform
prior over the other axis -- no budget), likewise for columns. Each round splits the --max_new
gaps with the largest jumps above --jump_tol (the proxy's resolution: the same config differs by sd 0.5 / 0.7 %
between GPU types) by inserting the anchor-rule member at the gap's midpoint (lowest stage-1 loss within +-a
quarter of the gap) and measuring it against every column (row) -> grid.stats; measure, merge, repeat until no
gap jumps more than --jump_tol or no stage-1 member lies inside a gap. Offline on the 2.5k / 2.2k measured
products: from the 221-point grid it reaches the full fine grid's low-band quality at ~430 / ~590 evaluations
(vs 792 / 825), while no surrogate acquisition (lattice EHVI, +- member effects) beat the fine grid at equal cost.

    python tests/anchor_grid.py --refine --w_stats <W> --kv_stats <KV> --calib_stats <measured grid stats ...>
        [--jump_tol 0.01 --max_new 4] --out <dir>
"""
import argparse
import json
import os

import numpy as np


def archive(stats):
    return json.load(open(stats))['archive']


def pick(A, levels):
    """Per level: the lowest-loss archive member within half a step of it. NOT front-only: the
    stage-1 fronts saturate (the KV front has no member between 2.9 and 4.1 eff bits, finding 92),
    and a hand-picked operating point should still exist at every level. Falls back to nearest."""
    c = np.array([a[2] for a in A]); j = np.array([a[1] for a in A])
    half = np.min(np.diff(levels)) / 2 if len(levels) > 1 else 0.125
    out, seen = [], set()
    for lv in levels:
        m = np.where(np.abs(c - lv) <= half)[0]
        i = int(m[np.argmin(j[m])]) if len(m) else int(np.argmin(np.abs(c - lv)))
        if i not in seen:
            seen.add(i); out.append(A[i])
    return out


def _poly(a, b, deg):
    cols = [np.ones_like(a)]
    for d in range(1, deg + 1):
        cols += [a ** (d - i) * b ** i for i in range(d + 1)]
    return np.column_stack(cols)


def compose(a):
    """Composition-first stage 2 in the W/KV SPACE ONLY (see the module docstring)."""
    wkey = lambda x: json.dumps(x['q']['w'], sort_keys=True)
    kkey = lambda x: json.dumps([x['q']['k'], x['q']['v'], x['p']], sort_keys=True)
    FA, GA = archive(a.w_stats), archive(a.kv_stats)
    Fi = {wkey(e[0]): i for i, e in enumerate(FA)}; Gi = {kkey(e[0]): j for j, e in enumerate(GA)}
    lf = np.log([e[1] for e in FA]); lg = np.log([e[1] for e in GA])
    cw = np.array([e[2] for e in FA]); ck = np.array([e[2] for e in GA])        # wbits / eff_kvbits
    seen, calib = set(), {}
    for st in a.exclude_stats:
        seen |= {json.dumps(e[0], sort_keys=True) for e in archive(st)}
    for st in dict.fromkeys(a.calib_stats):
        for e in archive(st):
            if wkey(e[0]) in Fi and kkey(e[0]) in Gi and e[1] > 0:
                calib[json.dumps(e[0], sort_keys=True)] = (Fi[wkey(e[0])], Gi[kkey(e[0])], np.log(e[1]))
    keys = list(calib); P = list(calib.values())
    if a.n_calib and a.n_calib < len(P):                     # space-filling subset (maximin in comp)
        C = np.array([(cw[i], ck[j]) for i, j, _ in P]); C = (C - C.min(0)) / np.ptp(C, 0)
        ch = [0]; d = np.linalg.norm(C - C[0], axis=1)
        while len(ch) < a.n_calib:
            t = int(np.argmax(d)); ch.append(t); d = np.minimum(d, np.linalg.norm(C - C[t], axis=1))
        P = [P[t] for t in ch]; keys = [keys[t] for t in ch]
    seen |= set(keys)                                        # the calibration pairs count as measured
    P = np.array(P); pi, pj = P[:, 0].astype(int), P[:, 1].astype(int)
    if a.predictor == 'poly':
        coef, *_ = np.linalg.lstsq(_poly(lf[pi], lg[pj], a.deg), P[:, 2], rcond=None)
        predict = lambda i, j: np.exp(_poly(lf[i], lg[j], a.deg) @ coef)
        info = dict(coef=list(coef), deg=a.deg)
    else:
        # GP (Matern-5/2, ARD) on (log f, log g, wbits, eff_kvbits). 2026-09-28 (finding 126): fitted on 30
        # grid pairs and tested on ~500 other measured products it has median error 1.6% / 1.3% and max
        # 19% / 10% (Llama / Qwen) with 96-97% coverage of its 2-sd band, while the cubic polynomial
        # extrapolates wildly off the calibration range (max 86% / 503%) -- and the eps-pruning trusts
        # these predictions, so a blown-up cheap cell would prune real front cells.
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
        Z = lambda i, j: np.column_stack([lf[i], lg[j], cw[i], ck[j]])
        gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[1.0] * 4, nu=2.5) + WhiteKernel(1e-3),
                                      normalize_y=True, n_restarts_optimizer=5, random_state=0).fit(Z(pi, pj), P[:, 2])
        predict = lambda i, j: np.exp(gp.predict(Z(i, j)))
        info = dict(kernel=str(gp.kernel_))
    print(f'[compose] calibrated a {a.predictor} predictor on {len(P)} measured products: {info}')
    # predicted best pair per (dw x dk) comp cell: for a model monotone in (f, g) it is (best W of the
    # W-bin) x (best KV of the KV-bin), but evaluate the top few of each bin to allow interaction
    bw = np.floor(cw / a.dw).astype(int); bk = np.floor(ck / a.dk).astype(int)
    topw = {b: np.where(bw == b)[0][np.argsort(lf[bw == b])[:a.top_bin]] for b in np.unique(bw)}
    topk = {b: np.where(bk == b)[0][np.argsort(lg[bk == b])[:a.top_bin]] for b in np.unique(bk)}
    best = {}
    for b1, I in topw.items():
        for b2, K in topk.items():
            ii, kk = np.repeat(I, len(K)), np.tile(K, len(I))
            mu = predict(ii, kk); t = int(np.argmin(mu))
            best[(b1, b2)] = (int(ii[t]), int(kk[t]), float(mu[t]))
    # eps-Pareto pruning: drop a cell if a cell with <= bins on BOTH axes is predicted within (1+eps)
    keep = {k: v for k, v in best.items()
            if not any(k2 != k and k2[0] <= k[0] and k2[1] <= k[1] and v2[2] <= v[2] * (1 + a.eps)
                       for k2, v2 in best.items())}
    rows, n_seen = [], 0
    for (b1, b2), (i, j, mu) in sorted(keep.items()):
        arch = {'q': {'w': FA[i][0]['q']['w'], 'k': GA[j][0]['q']['k'], 'v': GA[j][0]['q']['v']}, 'p': GA[j][0]['p']}
        if json.dumps(arch, sort_keys=True) in seen:
            n_seen += 1; continue
        rows.append([arch, 0.0, float(cw[i]), float(ck[j])])
    os.makedirs(a.out, exist_ok=True)
    proto = json.load(open(a.w_stats))['protocol']
    json.dump(dict(archive=rows, candidates=[], protocol=proto, iteration=0,
                   compose=dict(predictor=a.predictor, **info, dw=a.dw, dk=a.dk, eps=a.eps, n_calib=len(P),
                                calib=a.calib_stats, calib_keys=keys)),
              open(os.path.join(a.out, 'grid.stats'), 'w'))
    print(f'[compose] {len(FA)} W x {len(GA)} KV = {len(FA) * len(GA):,} pairs; {len(best)} non-empty '
          f'({a.dw} x {a.dk}) cells, {len(keep)} after eps={a.eps} Pareto pruning, {n_seen} already measured '
          f'-> {len(rows)} to measure -> {os.path.join(a.out, "grid.stats")}')

def refine(a):
    """Adaptive anchor-grid refinement by measured jumps (see the module docstring)."""
    wkey = lambda x: json.dumps(x['q']['w'], sort_keys=True)
    kkey = lambda x: json.dumps([x['q']['k'], x['q']['v'], x['p']], sort_keys=True)
    FA, GA = archive(a.w_stats), archive(a.kv_stats)
    Fi = {wkey(e[0]): i for i, e in enumerate(FA)}; Gi = {kkey(e[0]): j for j, e in enumerate(GA)}
    L = {}
    for st in dict.fromkeys(a.calib_stats):
        for e in archive(st):
            if wkey(e[0]) in Fi and kkey(e[0]) in Gi and e[1] > 0:
                L[(Fi[wkey(e[0])], Gi[kkey(e[0])])] = np.log(e[1])
    rows = sorted({i for i, _ in L}, key=lambda i: FA[i][2]); cols = sorted({j for _, j in L}, key=lambda j: GA[j][2])
    split = []
    for axis, A, lines, other in (('W', FA, rows, cols), ('KV', GA, cols, rows)):
        c = np.array([e[2] for e in A]); f = np.array([e[1] for e in A])
        for u, v in zip(lines[:-1], lines[1:]):
            d = [abs(L[(u, o)] - L[(v, o)]) if axis == 'W' else abs(L[(o, u)] - L[(o, v)])
                 for o in other if ((u, o) in L and (v, o) in L if axis == 'W' else (o, u) in L and (o, v) in L)]
            if not d or np.mean(d) <= np.log1p(a.jump_tol):
                continue
            lo, hi = A[u][2], A[v][2]; mid, q = (lo + hi) / 2, (hi - lo) / 4
            m = np.where((np.abs(c - mid) <= q) & (c > lo) & (c < hi))[0]
            if len(m):
                split.append((float(np.mean(d)), axis, int(m[np.argmin(f[m])]), (lo, hi)))
    split = sorted(split, key=lambda t: -t[0])[:a.max_new]
    new = []
    for jump, axis, i, (lo, hi) in split:
        print(f'[refine] split {axis} gap {lo:.3f}-{hi:.3f} (mean measured jump {100 * np.expm1(jump):.1f}%) with member at {(FA if axis == "W" else GA)[i][2]:.3f}')
        new += [(i, j) for j in cols] if axis == 'W' else [(r, i) for r in rows]
    rows_out, seen = [], set()
    for i, j in new:
        arch = {'q': {'w': FA[i][0]['q']['w'], 'k': GA[j][0]['q']['k'], 'v': GA[j][0]['q']['v']}, 'p': GA[j][0]['p']}
        k = json.dumps(arch, sort_keys=True)
        if (i, j) not in L and k not in seen:
            seen.add(k); rows_out.append([arch, 0.0, float(FA[i][2]), float(GA[j][2])])
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(archive=rows_out, candidates=[], protocol=json.load(open(a.w_stats))['protocol'], iteration=0,
                   refine=dict(calib=a.calib_stats, jump_tol=a.jump_tol, max_new=a.max_new, rows=len(rows), cols=len(cols),
                               splits=[[float(t[0]), t[1], t[2], list(t[3])] for t in split])),
              open(os.path.join(a.out, 'grid.stats'), 'w'))
    print(f'[refine] measured grid {len(rows)} W x {len(cols)} KV anchors ({len(L)} pairs); {len(split)} gaps split '
          f'(jump > {100 * a.jump_tol:.1f}%) -> {len(rows_out)} pairs to measure -> {os.path.join(a.out, "grid.stats")}'
          + ('' if split else ' -- CONVERGED'))

if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--w_stats', required=True)
    p.add_argument('--kv_stats', required=True)
    p.add_argument('--w_levels', type=float, nargs='+', default=list(np.arange(2.25, 4.2501, 0.125)))
    p.add_argument('--kv_levels', type=float, nargs='+', default=list(np.arange(1.25, 4.2501, 0.25)))
    p.add_argument('--out', required=True)
    p.add_argument('--compose', action='store_true', help='composition-first stage 2 (see docstring)')
    p.add_argument('--calib_stats', nargs='*', default=[], help='measured joint archives to calibrate on')
    p.add_argument('--exclude_stats', nargs='*', default=[], help='already-measured joint archives (skipped)')
    p.add_argument('--predictor', choices=['gp', 'poly'], default='gp')
    p.add_argument('--deg', type=int, default=3, help='poly predictor only')
    p.add_argument('--n_calib', type=int, default=0, help='space-filling subset of the calib products (0 = all)')
    p.add_argument('--dw', type=float, default=0.0625, help='W-bits cell size of the covered plane')
    p.add_argument('--dk', type=float, default=0.125, help='eff-KV-bits cell size')
    p.add_argument('--eps', type=float, default=0.01, help='eps-Pareto pruning: skip cells that buy < eps')
    p.add_argument('--top_bin', type=int, default=5, help='stage-1 members per bin tried per cell')
    p.add_argument('--refine', action='store_true', help='adaptive refinement of the measured grid (see docstring)')
    p.add_argument('--jump_tol', type=float, default=0.01, help='refine: split a gap only if the measured loss jumps more')
    p.add_argument('--max_new', type=int, default=4, help='refine: rows + columns added per round (largest jumps first)')
    a = p.parse_args()
    if a.compose:
        compose(a); raise SystemExit
    if a.refine:
        refine(a); raise SystemExit
    W = pick(archive(a.w_stats), a.w_levels); K = pick(archive(a.kv_stats), a.kv_levels)
    rows = []
    for w in W:
        for k in K:
            arch = {'q': {'w': w[0]['q']['w'], 'k': k[0]['q']['k'], 'v': k[0]['q']['v']}, 'p': k[0]['p']}
            rows.append([arch, 0.0, w[2], k[2]])
    os.makedirs(a.out, exist_ok=True)
    proto = json.load(open(a.w_stats))['protocol']
    json.dump(dict(archive=rows, candidates=[], protocol=proto, iteration=0,
                   anchors=dict(w_stats=a.w_stats, kv_stats=a.kv_stats,
                                w=[w[2] for w in W], kv=[k[2] for k in K])),
              open(os.path.join(a.out, 'grid.stats'), 'w'))
    print(f'[anchor_grid] W anchors {len(W)}: ' + ' '.join('%.2f' % w[2] for w in W))
    print(f'[anchor_grid] KV anchors {len(K)}: ' + ' '.join('%.2f' % k[2] for k in K))
    print(f'[anchor_grid] {len(rows)} joint configs -> {os.path.join(a.out, "grid.stats")}')
