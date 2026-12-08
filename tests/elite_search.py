"""ELITE LOCAL SEARCH -- a stage 2 built on what actually wins (2026-09-27, findings 96/104/105).

Evidence: the NSGA2 stage 2, even warm-started with the measured anchor grid, found a better
config than the grid on its OWN objective at only 2/10 (Llama) and 1/10 (Qwen) budgets after
3,000 more evaluations -- its recombination offspring are worse than the whole-config elites it
started from. EvoPress (arXiv 2410.14649) gets its efficiency from offspring that stay CLOSE to the
parent (level-switch mutation). So: MAP-Elites over the (wbits, eff_kvbits) plane (budget-agnostic,
context-length-agnostic, like stage 2), with small moves around each cell's elite and the RBF
surrogate (the current stage-2 predictor) screening the offspring:
  archive   seed = measured anchor grid (+ anything else measured); elite(cell) = lowest loss.
  moves     W level-switch  : one linear down a bit-level, a same-type linear (other layer) up one
                              -> wbits unchanged (same numel);
            KV level-switch : two layers of the same kind (K or V) exchange one option step in
                              opposite directions (bits or pruning) -> eff_kvbits ~ unchanged;
            drift           : one module one step up or down (moves to a neighbouring cell);
            cross           : W part of one elite + KV part of a neighbouring cell's elite.
  per round every filled cell proposes n_off offspring from its elite; the RBF (fitted on all
            measured configs, log loss) ranks them; the best-predicted unmeasured one per cell is
            measured; a measured offspring replaces the elite of whichever cell it lands in if it
            is better there.
  output    <out>/iter_<r>.stats: all measured configs -> post_search picks per budget afterwards.

    python tests/elite_search.py --seed_stats <measured grid stats> --out <dir> [--rounds 6]

--sampler ehvi (finding 149, 2026-09-29): PRODUCT BAYESIAN OPTIMISATION on the W x KV eps-band product. Candidates
= (W member, KV member) pairs of the stage-1 eps-bands (thinned to the --per_bin best stage-1 members per bits bin);
GP (Matern-5/2 ARD) on (log f_W, log g_KV, wbits, eff_kvbits) of the measured products = the composition prior;
acquisition = expected improvement of the (loss, memory) attainment curve SUMMED over several context lengths
(--ctx; memory is linear in wbits and eff_kvbits with a context-dependent KV weight), so it stays
context-length-agnostic without spending on W/KV-plane points that no context would deploy; batch of --batch by
kriging believer. Digital-twin benchmark (pfp_twin*): from the 221-point grid it reaches the fine grid's quality at
~1/4-1/2 of the evaluations; plane-lattice EHVI, Thompson, eps-PAL, top-k per cell and a product GA do not.
    python tests/elite_search.py --sampler ehvi --seed_stats <measured grid> --w_stats <W> --kv_stats <KV> \
        --rounds 16 --batch 50 --out <dir>

--sampler sweep (finding 155, 2026-09-30): DENSE W/KV SPLIT SWEEP at fixed budgets. Finding 154: at low budgets the
composition's W/KV exchange rate is wrong in the direction RULER cares about (the shrunk, composition-following pick
loses 1-1.5 RULER pts), i.e. there the MEASURED joint value carries the signal -- so measure the whole split instead of
modelling it: per budget box (+-sweep_box at 16K, the post_search box) the eps-band products are cut into
--sweep_per_box equal-count wbits bins and the lowest-GP-mean unmeasured pair of each bin is measured (one parallel
batch, chunks of --batch written as iter_<r>.stats). post_search then picks from seed grid + sweep.
    python tests/elite_search.py --sampler sweep --sweep_budgets 4.168 4.347 ... --ctx 16384 --workers 4 ...
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tests.dbs_search import KV_OPTS, load  # noqa: E402
from utils.stats_io import write_round as _write_round  # noqa: E402  (one archive file per search, 11-11)
# 11-24 BUG FIX (PROJECT.md 'PRIOR-GUIDED SEARCH'): with --price_adj the seed values were converted to J_r, but --resume then
# OVERWROTE them with the resumed file's plain-J values while every new measurement was stored as J_r, so the 11-24 nv8 runs fit
# their surrogate and front on a mix of J (10,520 resumed configs) and J_r (new ones). Now every archive file records the units of
# its values ('value_adj' = the price_adj json, '' = plain J) and every resume converts to this run's units (_resume_units).
_VALUE_ADJ = ['']
def write_round(out_dir, r, stats):
    if isinstance(stats.get('elite_search'), dict):          # 11-30: a._hv_ref (ndarray, set after round 1) crashed every fresh run's round-2 write
        stats = dict(stats, elite_search={k: (v.tolist() if hasattr(v, 'tolist') else v) for k, v in stats['elite_search'].items()})
    stats.setdefault('value_adj', _VALUE_ADJ[0]); return _write_round(out_dir, r, stats)
def _resume_units(A_, a):
    """map (arch, stored value) of a resumed archive to this run's value units (J, or J_r under --price_adj)"""
    pa = getattr(a, 'price_adj', '') or ''
    if 'value_adj' in A_: fa = A_['value_adj'] or ''
    else:
        fa = ((A_.get('elite_search') or {}).get('price_adj') or '')
        if fa: raise SystemExit('[elite] resume: archive written by a pre-11-24 --price_adj run (mixed J / J_r values) -- refuse')
    if fa == pa: return lambda o_, y_: y_
    if fa: raise SystemExit(f'[elite] resume: archive values are J_r under {fa}, this run uses {pa or "plain J"} -- refuse')
    from utils.price_adj import PriceAdj
    P_ = PriceAdj(pa); print(f'[elite] resume: plain-J archive converted to J_r ({pa})', flush=True)
    return lambda o_, y_: y_ + P_(o_)

W_ORDER = [2, 3, 4]
KV_BITS_GS = [(2, 32), (2, 64), (2, 128), (3, 32), (3, 64), (3, 128), (4, 128)]   # cheap -> rich
PRUNE = [64, 48, 32, 16, 0]                                                          # cheap -> rich


def genome(ar):
    g = [W_ORDER.index(b) for k in ar['q']['w'] for b in ar['q']['w'][k]]
    for t in ('k', 'v'):
        g += [KV_BITS_GS.index(tuple(x)) for x in ar['q'][t]]
        g += [PRUNE.index(p) for p in ar['p'][t]]
    return np.array(g, float)


def gp_predict_fast(gp, Xq, chunk=50000):
    """sklearn GP posterior mean / sd for ConstantKernel * Matern(nu=2.5, ARD) + WhiteKernel, computed with torch on the
    GPU when one is visible (the 456,705-pair universe took ~40 s per round on the master's 8 CPUs, the largest part of
    a 50 x 200 round, 2026-10-03). Same math as GaussianProcessRegressor.predict(return_std=True) with normalize_y;
    falls back to sklearn when torch / CUDA is unavailable (tests/test_gp_predict_fast.py checks the equality)."""
    try:
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('no cuda')
        k = gp.kernel_; c = float(k.k1.k1.constant_value); ls = np.asarray(k.k1.k2.length_scale, float)
        noise = float(k.k2.noise_level); dev = 'cuda'
        Xt = torch.as_tensor(gp.X_train_ / ls, device=dev, dtype=torch.float64)
        al = torch.as_tensor(np.asarray(gp.alpha_).reshape(-1), device=dev, dtype=torch.float64)
        L = torch.as_tensor(gp.L_, device=dev, dtype=torch.float64)
        ym, ys = float(np.ravel(gp._y_train_mean)[0]), float(np.ravel(gp._y_train_std)[0])
        mu, sd = np.empty(len(Xq)), np.empty(len(Xq))
        for s0 in range(0, len(Xq), chunk):
            Xs = torch.as_tensor(Xq[s0:s0 + chunk] / ls, device=dev, dtype=torch.float64)
            r = torch.cdist(Xs, Xt) * np.sqrt(5.0)
            Ks = c * (1 + r + r * r / 3) * torch.exp(-r)
            v = torch.linalg.solve_triangular(L, Ks.T, upper=False)
            var = (c + noise - (v * v).sum(0)).clamp_min(0)
            mu[s0:s0 + chunk] = (Ks @ al * ys + ym).cpu().numpy(); sd[s0:s0 + chunk] = (torch.sqrt(var) * ys).cpu().numpy()
            del Xs, r, Ks, v, var
        return mu, sd
    except Exception:                                           # noqa: BLE001 -- exact sklearn path as the fallback
        mu, sd = np.empty(len(Xq)), np.empty(len(Xq))
        for s0 in range(0, len(Xq), chunk):
            mu[s0:s0 + chunk], sd[s0:s0 + chunk] = gp.predict(Xq[s0:s0 + chunk], return_std=True)
        return mu, sd


def product_ehvi(a, ev, acc, meas, proto, config, gs, comp):
    """Product BO over the stage-1 eps-band pairs (see the module docstring, --sampler ehvi)."""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from tests.dbs_search import load as _load
    from utils.func import get_net_info
    from utils.second_stage import select_eps_band
    wkey = lambda x: json.dumps(x['q']['w'], sort_keys=True)
    kkey = lambda x: json.dumps([x['q']['k'], x['q']['v'], x['p']], sort_keys=True)
    if a.sampler == 'rescore':                                   # 11-30: before members() -- a rescore needs no w_stats / kv_stats
        archs = [t[0] for t in meas.values()]; out = {}
        for r, c0 in enumerate(range(0, len(archs), a.batch), 1):
            batch = archs[c0:c0 + a.batch]
            ys = ev.map(batch) if hasattr(ev, 'map') else [float(list(ev.eval(acc, o_, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                     prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0]) for o_ in batch]
            for o_, y_ in zip(batch, ys):
                if y_ == y_: out[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
            print(f'[rescore] {c0 + len(batch)}/{len(archs)}', flush=True)
        write_round(a.out, 0, dict(archive=[[ar, y_, c[0], c[1]] for ar, y_, c in out.values()], candidates=[], protocol=proto, iteration=0,
                       elite_search=vars(a)))
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'rescore: {len(out)} measured\nTotal time: done\n')
        return

    def members(path, width, key):
        A = _load(path)[1]; j = np.array([e[1] for e in A]); c = np.array([e[2] for e in A])
        band = select_eps_band(j, c, 0, a.eps_rel); b = np.floor(c[band] / width).astype(int); keep = set()
        for u in np.unique(b):
            idx = band[b == u]; keep |= set(idx[np.argsort(j[idx])[:a.per_bin]].tolist())
        idx = {key(A[i][0]): i for i in range(len(A))}
        return A, sorted(keep, key=lambda i: c[i]), idx
    FA, Wi, Fk = members(a.w_stats, 0.03125, wkey); GA, Ki, Gk = members(a.kv_stats, 0.0625, kkey)
    for ar, _, _ in meas.values():                              # measured products' members always in the universe
        if wkey(ar) in Fk and Fk[wkey(ar)] not in Wi: Wi.append(Fk[wkey(ar)])
        if kkey(ar) in Gk and Gk[kkey(ar)] not in Ki: Ki.append(Gk[kkey(ar)])
    lf = np.log([FA[i][1] for i in Wi]); wb = np.array([FA[i][2] for i in Wi])
    lg = np.log([GA[j][1] for j in Ki]); kv = np.array([GA[j][2] for j in Ki])
    wpos = {Wi[t]: t for t in range(len(Wi))}; kpos = {Ki[t]: t for t in range(len(Ki))}
    II, JJ = np.meshgrid(np.arange(len(Wi)), np.arange(len(Ki)), indexing='ij'); II, JJ = II.ravel(), JJ.ravel()
    X = lambda i, j: np.column_stack([lf[i], lg[j], wb[i], kv[j]])
    arch = lambda i, j: {'q': {'w': FA[Wi[i]][0]['q']['w'], 'k': GA[Ki[j]][0]['q']['k'], 'v': GA[Ki[j]][0]['q']['v']}, 'p': GA[Ki[j]][0]['p']}
    # memory is exactly linear in (wbits, eff_kvbits) at a fixed context: fit it per context on a few pairs
    rng = np.random.default_rng(a.seed); smp = rng.integers(len(II), size=24); coef = []
    for n_tok in a.ctx:
        Mm = np.array([get_net_info(arch(II[t], JJ[t]), config, gs, n_token=n_tok, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 for t in smp])
        coef.append(np.linalg.lstsq(np.column_stack([np.ones(len(smp)), wb[II[smp]], kv[JJ[smp]]]), Mm, rcond=None)[0])
    mem = [c[0] + c[1] * wb[II] + c[2] * kv[JJ] for c in coef]
    print(f'[ehvi] universe {len(Wi)} W x {len(Ki)} KV = {len(II):,} pairs (eps {a.eps_rel}, {a.per_bin}/bin); '
          f'memory axes at {a.ctx} tokens; {len(meas)} seed configs', flush=True)
    def measured_products():
        out = []
        for ar, y, _ in meas.values():
            if wkey(ar) in Fk and kkey(ar) in Gk and Fk[wkey(ar)] in wpos and Gk[kkey(ar)] in kpos and y > 0:
                out.append((wpos[Fk[wkey(ar)]], kpos[Gk[kkey(ar)]], np.log(y)))
        return np.array(out)
    if hasattr(ev, 'map') and a.sampler != 'rescore':   # pool sanity: the proxy is deterministic per GPU type (finding 148), so a few stored
        ref = sorted(meas.values(), key=lambda t: t[1])      # products must reproduce before 50 x 200 evals are spent
        ref = ref[::max(len(ref) // 6, 1)][:6]; got = ev.map([t[0] for t in ref])
        rel = [abs(g / t[1] - 1) for g, t in zip(got, ref) if g == g]
        print(f'[ehvi] pool check: {len(rel)}/{len(ref)} re-measured, |rel diff| ' + ' '.join('%.4f' % x for x in rel), flush=True)
        if len(rel) < len(ref) - 1 or np.median(rel) > 0.003:
            raise SystemExit('[ehvi] the pool does not reproduce the stored proxy values (other GPU type / protocol?) -- abort')
    if a.sampler == 'rescore':                                   # every seed config re-measured under proto (--objective)
        archs = [t[0] for t in meas.values()]; out = {}
        for r, c0 in enumerate(range(0, len(archs), a.batch), 1):
            batch = archs[c0:c0 + a.batch]
            ys = ev.map(batch) if hasattr(ev, 'map') else [float(list(ev.eval(acc, o_, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                     prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0]) for o_ in batch]
            for o_, y_ in zip(batch, ys):
                if y_ == y_: out[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
            print(f'[rescore] {c0 + len(batch)}/{len(archs)}', flush=True)
        write_round(a.out, 0, dict(archive=[[ar, y_, c[0], c[1]] for ar, y_, c in out.values()], candidates=[], protocol=proto, iteration=0,
                       elite_search=vars(a)))
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'rescore: {len(out)} measured\nTotal time: done\n')
        return
    if a.sampler == 'sweep':
        Pm = measured_products(); pi, pj, py = Pm[:, 0].astype(int), Pm[:, 1].astype(int), Pm[:, 2]
        gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[1.0] * 4, nu=2.5) + WhiteKernel(1e-3),
                                      normalize_y=True, n_restarts_optimizer=2, random_state=0).fit(X(pi, pj), py)
        done = np.zeros(len(II), bool); done[pi * len(Ki) + pj] = True
        Mc = mem[a.ctx.index(16384)]; pick = []                  # post_search boxes are at 16K
        for b in a.sweep_budgets:
            q = np.flatnonzero((np.abs(Mc - b) <= a.sweep_box * b) & ~done)
            if not len(q): continue
            mu = gp.predict(X(II[q], JJ[q])); w = wb[II[q]]
            bins = np.minimum((np.argsort(np.argsort(w, kind='stable')) * a.sweep_per_box) // len(q), a.sweep_per_box - 1)
            for t in np.unique(bins): pick.append(int(q[bins == t][np.argmin(mu[bins == t])]))
            print(f'[sweep] {b:.3f} GiB: {len(q)} unmeasured products in the box, wbits {w.min():.2f}-{w.max():.2f}, '
                  f'{len(np.unique(bins))} picked', flush=True)
        pick = list(dict.fromkeys(pick))
        for r, c0 in enumerate(range(0, len(pick), a.batch), 1):
            batch = [arch(II[x], JJ[x]) for x in pick[c0:c0 + a.batch]]
            ys = ev.map(batch) if hasattr(ev, 'map') else [float(list(ev.eval(acc, o_, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                     prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0]) for o_ in batch]
            for o_, y_ in zip(batch, ys):
                if y_ == y_: meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
            write_round(a.out, r, dict(archive=[[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()], candidates=[], protocol=proto, iteration=r,
                           elite_search=vars(a)))
            print(f'[sweep] chunk {r}: measured {len(batch)} ({c0 + len(batch)}/{len(pick)})', flush=True)
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'split sweep: {len(meas)} measured\nTotal time: done\n')
        return
    start, theta0 = 1, None
    if a.resume:                                                # continue a run: newest COMPLETE iter file wins
        import glob as _glob
        for f in sorted(_glob.glob(os.path.join(a.out, 'iter_*.stats')), key=lambda p: -int(p.rsplit('_', 1)[1].split('.')[0])):
            try:
                A_ = json.load(open(f))
            except ValueError:
                continue
            cv_ = _resume_units(A_, a)
            for e in A_['archive']:
                meas[json.dumps(e[0], sort_keys=True)] = (e[0], cv_(e[0], float(e[1])), (e[2], e[3]))
            start = int(A_['iteration']) + 1
            print(f'[ehvi] resumed from {f}: {len(meas)} measured, next round {start}', flush=True)
            if A_.get('gp_theta'):                              # warm start: a 3-start fit from scratch took 30+ min at n~2100
                theta0 = np.array(A_['gp_theta'])
            break
    def lbfgs_capped(obj_func, initial_theta, bounds):
        from scipy.optimize import minimize
        res = minimize(obj_func, initial_theta, method='L-BFGS-B', jac=True, bounds=bounds, options={'maxiter': a.gp_maxiter})
        return res.x, res.fun
    if theta0 is None and a.gp_theta:                           # warm start for an archive written before gp_theta existed
        theta0 = np.log(np.array(a.gp_theta, float))
    kern = None
    if theta0 is not None:
        kern = (ConstantKernel(1.0) * Matern(length_scale=[1.0] * 4, nu=2.5) + WhiteKernel(1e-3)).clone_with_theta(theta0)
    for r in range(start, a.rounds + 1):
        t0 = time.time(); Pm = measured_products(); pi, pj, py = Pm[:, 0].astype(int), Pm[:, 1].astype(int), Pm[:, 2]
        done = np.zeros(len(II), bool); done[pi * len(Ki) + pj] = True   # ALL measured, not only the GP's training subset
        if len(py) > a.max_train:                               # keep every product on some context's attainment curve
            keep = np.zeros(len(py), bool)
            for Mc in mem:
                mm = Mc[pi * len(Ki) + pj]; o = np.argsort(mm); run = np.minimum.accumulate(py[o])
                keep[o[py[o] <= run + np.log(1.01)]] = True     # within 1% of the curve at its own memory
            rest = np.flatnonzero(~keep); need = max(a.max_train - keep.sum(), 0)
            keep[np.random.default_rng(r).choice(rest, min(need, len(rest)), replace=False)] = True
            pi, pj, py = pi[keep], pj[keep], py[keep]
        # hyperparameters: full search on the first round, then warm-started from the last fit and re-optimised
        # every 5th round only (a 3-start search at max_train 3000 took 558 s on 4 CPUs, ~2x a round of 50 evals)
        # L-BFGS is capped at --gp_maxiter (sklearn's default 15000 let one re-fit at n=3000 run for 75+ min once two
        # length scales drifted to ~1e3, 2026-10-02)
        if kern is None:
            gp = GaussianProcessRegressor(ConstantKernel(1.0) * Matern(length_scale=[1.0] * 4, nu=2.5) + WhiteKernel(1e-3),
                                          normalize_y=True, n_restarts_optimizer=2, random_state=r, optimizer=lbfgs_capped)
        else:
            gp = GaussianProcessRegressor(kern, normalize_y=True, optimizer=lbfgs_capped if r % 5 == 0 else None)
        gp.fit(X(pi, pj), py); kern = gp.kernel_; tp = [time.time()]      # phase clock: fit | predict | select | map | dump
        mu = np.empty(len(II)); sd = np.empty(len(II))
        mu[:], sd[:] = gp_predict_fast(gp, X(II, JJ))
        # candidates: per (wbits, eff_kv) cell the 8 unmeasured pairs with the lowest lower confidence bound
        cell = np.floor(wb[II] / 0.0625).astype(int) * 1000 + np.floor(kv[JJ] / 0.125).astype(int); lcb = np.where(done, np.inf, mu - 2 * sd)
        o = np.lexsort((lcb, cell)); first = np.r_[0, np.flatnonzero(np.diff(cell[o])) + 1]
        rank = np.arange(len(o)) - np.repeat(first, np.diff(np.r_[first, len(o)])); cand = o[rank < 8]; cand = cand[~done[cand]]
        muP = gp.predict(X(pi, pj)); Ds, Vs = [], []
        if a.axes == 'plane':     # (loss, wbits, eff_kv): corners of a W/KV lattice, a pair counts at corners >= its bits
            Wc = np.arange(np.floor(wb.min() / 0.0625) * 0.0625, wb.max() + 0.0625, 0.0625)
            Kc = np.arange(np.floor(kv.min() / 0.125) * 0.125, kv.max() + 0.125, 0.125)
            Cw, Ck = [x.ravel() for x in np.meshgrid(Wc, Kc, indexing='ij')]
            Dm = (wb[pi][:, None] <= Cw[None] + 1e-9) & (kv[pj][:, None] <= Ck[None] + 1e-9)
            V = np.where(Dm, muP[:, None], np.inf).min(0); ok = np.isfinite(V)
            V = np.where(ok, V, np.nanmax(np.where(ok, V, np.nan)))
            Ds.append((wb[II[cand]][:, None] <= Cw[None] + 1e-9) & (kv[JJ[cand]][:, None] <= Ck[None] + 1e-9)); Vs.append(V)
        for Mc in (mem if a.axes == 'memory' else []):
            L = np.linspace(Mc.min(), Mc.max(), 200); Dm = Mc[pi * len(Ki) + pj][:, None] <= L[None] + 1e-9
            V = np.where(Dm, muP[:, None], np.inf).min(0); V = np.where(np.isfinite(V), V, np.nanmax(np.where(np.isfinite(V), V, np.nan)))
            Ds.append(Mc[cand][:, None] <= L[None] + 1e-9); Vs.append(V)
        pick = []
        if a.strata > 0 and a.axes == 'memory':
            groups = []                                         # (levels mask, incumbent, candidate-in-stratum) per (context, stratum)
            for Mc in mem:
                ed = np.linspace(np.percentile(Mc, 1), np.percentile(Mc, 99), a.strata + 1)
                for t in range(a.strata):
                    L = np.linspace(ed[t], ed[t + 1], 60); Dm = Mc[pi * len(Ki) + pj][:, None] <= L[None] + 1e-9
                    V = np.where(Dm, muP[:, None], np.inf).min(0); V = np.where(np.isfinite(V), V, muP.max())
                    groups.append([Mc[cand][:, None] <= L[None] + 1e-9, V, (Mc[cand] >= ed[t]) & (Mc[cand] < ed[t + 1])])
            k = 0
            while len(pick) < a.batch and k < a.batch * 4 * len(groups):
                D, V, ins = groups[k % len(groups)]; k += 1
                z = (V[None] - mu[cand][:, None]) / sd[cand][:, None]
                ei = (((V[None] - mu[cand][:, None]) * norm.cdf(z) + sd[cand][:, None] * norm.pdf(z)) * D).sum(1)
                ei[~ins] = -1; ei[pick] = -1; x = int(np.argmax(ei))
                if ei[x] <= 1e-12: continue
                pick.append(x)
                for gr in groups: gr[1] = np.where(gr[0][x], np.minimum(gr[1], mu[cand][x]), gr[1])   # kriging believer
        for _ in range(0 if (a.strata > 0 and a.axes == 'memory') else a.batch):
            ei = np.zeros(len(cand))
            for D, V in zip(Ds, Vs):
                z = (V[None] - mu[cand][:, None]) / sd[cand][:, None]
                ei += (((V[None] - mu[cand][:, None]) * norm.cdf(z) + sd[cand][:, None] * norm.pdf(z)) * D).sum(1) / D.shape[1]
            ei[pick] = -1; x = int(np.argmax(ei))
            if ei[x] <= 1e-12: break
            pick.append(x)
            for t in range(len(Vs)): Vs[t] = np.where(Ds[t][x], np.minimum(Vs[t], mu[cand][x]), Vs[t])  # kriging believer
        batch = [arch(II[cand[x]], JJ[cand[x]]) for x in pick]; tp.append(time.time())
        if hasattr(ev, 'map'):                                  # AWQEvalPool: the batch across GPUs, input order kept
            ys = ev.map(batch)
        else:
            ys = [float(list(ev.eval(acc, o_, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                                     prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0])
                  for o_ in batch]
        for o_, y_ in zip(batch, ys):
            if y_ == y_:                                        # nan = a pool failure after retries -> dropped
                meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
        rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
        write_round(a.out, r, dict(archive=rows, candidates=[], protocol=proto, iteration=r, elite_search=vars(a), gp_theta=list(kern.theta) if hasattr(kern, 'theta') else []))
        tp.append(time.time()); ph = np.diff([t0] + tp)                # stalls of up to 67 min seen on Ada masters: where?
        print(f'[ehvi] round {r}: {len(pi)} products in the GP ({gp.kernel_}), {len(cand)} candidates, measured {len(pick)} '
              f'({time.time() - t0:.0f}s = fit {ph[0]:.0f} + predict/select {ph[1]:.0f} + map/dump {ph[2]:.0f})', flush=True)
    open(os.path.join(a.out, 'results.txt'), 'w').write(f'product ehvi: {len(meas)} measured\nTotal time: done\n')


class _CompModel:
    """Composition model of the joint log objective of a product (attention member i, MLP member j, KV member k):
    OLS on the three members' stage-1 log losses (linear, pairwise, squares) + rank-2 interactions over member IDENTITIES
    for the pairs (attention, KV), (MLP, KV), (attention, MLP), fitted by ridge ALS (finding 244). Uncertainty: Laplace
    approximation -- OLS covariance + each identity factor's ridge posterior -- plus the residual variance (held-out z sd
    1.04 / 1.03, finding 248). Vectorised (bincount Gram matrices): ~1 s on 10k products."""
    PR = [(0, 2), (1, 2), (0, 1)]

    def __init__(s, lA, lM, lK, SZ, rank=2):
        s.l, s.SZ, s.rk = (lA, lM, lK), SZ, rank

    def feat(s, I, J, K):
        a, m, k = s.l[0][I], s.l[1][J], s.l[2][K]
        return np.column_stack([np.ones_like(a), a, m, k, a * k, m * k, a * m, a * a, m * m, k * k])

    def inter(s, T, F=None):
        F = s.F if F is None else F
        return sum(np.sum(F[q][0][T[:, q[0]]] * F[q][1][T[:, q[1]]], 1) for q in s.PR)

    def _gram(s, T, q, side, F):
        idx = T[:, q[side]]; Xo = F[q][1 - side][T[:, q[1 - side]]]; S = s.SZ[q[side]]; G = np.zeros((S, s.rk, s.rk))
        for u in range(s.rk):
            for v in range(s.rk):
                G[:, u, v] = np.bincount(idx, weights=Xo[:, u] * Xo[:, v], minlength=S)
        return G, idx, Xo

    def fit(s, T, y, seed=0, it=15):
        rng = np.random.default_rng(seed); X = s.feat(T[:, 0], T[:, 1], T[:, 2])
        s.beta = np.linalg.lstsq(X, y, rcond=None)[0]; s.Ainv = np.linalg.pinv(X.T @ X); r = y - X @ s.beta
        F = {q: [rng.normal(0, 0.01, (s.SZ[q[0]], s.rk)), rng.normal(0, 0.01, (s.SZ[q[1]], s.rk))] for q in s.PR}
        for _ in range(it):
            for q in s.PR:
                for side in (0, 1):
                    rr = r - s.inter(T, F) + np.sum(F[q][0][T[:, q[0]]] * F[q][1][T[:, q[1]]], 1)
                    G, idx, Xo = s._gram(T, q, side, F); b = np.zeros((s.SZ[q[side]], s.rk))
                    for u in range(s.rk): b[:, u] = np.bincount(idx, weights=Xo[:, u] * rr, minlength=s.SZ[q[side]])
                    seen = G[:, 0, 0] > 0
                    F[q][side][seen] = np.linalg.solve(G[seen] + np.eye(s.rk), b[seen][..., None])[..., 0]
        s.F = F; s.s2 = float(np.var(r - s.inter(T)))
        s.C = {q: [np.linalg.inv(s._gram(T, q, 0, F)[0] + np.eye(s.rk)), np.linalg.inv(s._gram(T, q, 1, F)[0] + np.eye(s.rk))] for q in s.PR}
        return s

    def mu(s, T):
        return s.feat(T[:, 0], T[:, 1], T[:, 2]) @ s.beta + s.inter(T)

    def sd(s, T):
        X = s.feat(T[:, 0], T[:, 1], T[:, 2]); v = np.einsum('ij,jk,ik->i', X, s.Ainv, X)
        for q in s.PR:
            for side in (0, 1):
                f = s.F[q][1 - side][T[:, q[1 - side]]]; v = v + np.einsum('ij,ijk,ik->i', f, s.C[q][side][T[:, q[side]]], f)
        return np.sqrt(s.s2 * (1.0 + v))


def torch_einsum_rk(p, B):
    """sum_r p[r] B[r] for B (r, a, m)."""
    return (p @ B.reshape(B.shape[0], -1)).reshape(B.shape[1], B.shape[2])


class _BlockSEGP:
    """GP with a squared-exponential kernel on the per-layer GENOME that factorises over the three gene blocks (2026-10-15,
    finding 260): k(t, t') = sf2 * exp(-|gA-gA'|^2/lA^2) * exp(-|gM-gM'|^2/lM^2) * exp(-|gK-gK'|^2/lK^2) -- one SE kernel on the
    whole genome with a lengthscale per block (not additive: all three parts must be similar). Hyper-parameters by maximum
    marginal likelihood (L-BFGS, warm-started). Because the kernel factorises, the posterior mean of EVERY member of the
    eps-set product at a KV member k is one matrix product KA diag(alpha * kK[k]) KM^T, so the whole fixed candidate set is
    scored exactly every round (no sampling). Far from the data it reverts to the mean -- no RBF-style extrapolation."""

    def __init__(s, UA, UM, UK, dev):
        import torch
        s.t = torch; s.dev = dev
        s.UA, s.UM, s.UK = (torch.as_tensor(U, dtype=torch.float64, device=dev) for U in (UA, UM, UK))
        s.th = None

    def fit(s, D, y, iters=500):     # L-BFGS until its own tolerances (max_iter only a safety net)
        torch = s.t; dev = s.dev; n = len(y)
        D = torch.as_tensor(D, device=dev); yt = torch.as_tensor(y, dtype=torch.float64, device=dev)
        s.D, s.ym = D, yt.mean(); yc = yt - s.ym
        sq = lambda U, idx: torch.cdist(U[idx], U[idx]) ** 2
        DA, DM, DK = sq(s.UA, D[:, 0]), sq(s.UM, D[:, 1]), sq(s.UK, D[:, 2])
        if s.th is None:   # round 1: median heuristic (each block's median pairwise distance); later rounds warm-start from the
                           # previous round's hyper-parameters (user 2026-10-15: "use the previous iteration's GP as the init")
            med = lambda Dm: float(torch.sqrt(torch.median(Dm[Dm > 0])) if (Dm > 0).any() else 1.0)
            s.th = torch.tensor([np.log(med(DA)), np.log(med(DM)), np.log(med(DK)),
                                 float(torch.log(yc.std())), float(torch.log(yc.std() * 0.1))], dtype=torch.float64, device=dev)
        I = torch.eye(n, dtype=torch.float64, device=dev)
        Kf = lambda th_: torch.exp(2 * th_[3] - DA / torch.exp(2 * th_[0]) - DM / torch.exp(2 * th_[1]) - DK / torch.exp(2 * th_[2])) \
            + (torch.exp(2 * th_[4]) + 1e-8) * I
        # GP_FIT_DTYPE=float32 (2026-10-15, user: "how can we reduce the predictor time?"): the hyper-parameter search (one
        # Cholesky per L-BFGS step) in single precision -- consumer GPUs run fp64 at 1/32-1/64 of fp32; the posterior solve
        # below stays fp64. Default fp64.
        F32 = os.environ.get('GP_FIT_DTYPE', 'float64') == 'float32'   # 2026-10-16: back to fp64 by DEFAULT -- the paired search
        # simulation (exact FL, 5 archives) is significantly WORSE for Qwen with the fp32 fit (3-D regret 2.01 vs 1.69, 4-D 2.39
        # vs 1.85; Llama unchanged) although single-fit held-out errors were identical; on A100s fp64 costs little
        if F32:
            DA32, DM32, DK32, yc32, I32 = DA.float(), DM.float(), DK.float(), yc.float(), I.float()
            Kfit = lambda th_: torch.exp(2 * th_[3] - DA32 / torch.exp(2 * th_[0]) - DM32 / torch.exp(2 * th_[1]) - DK32 / torch.exp(2 * th_[2])) \
                + (torch.exp(2 * th_[4]) + 1e-6) * I32
            th = s.th.float().clone().requires_grad_(True); yfit = yc32
        else:
            Kfit = Kf; th = s.th.clone().requires_grad_(True); yfit = yc
        s.nfev = 0
        if iters > 0:                                                   # iters=0: keep the current hyper-parameters (posterior only)
            opt = torch.optim.LBFGS([th], max_iter=iters, line_search_fn='strong_wolfe')
            def closure():
                s.nfev += 1
                opt.zero_grad(); Lc = torch.linalg.cholesky(Kfit(th)); a_ = torch.cholesky_solve(yfit[:, None], Lc)
                l_ = 0.5 * (yfit[:, None] * a_).sum() + torch.log(torch.diagonal(Lc)).sum(); l_.backward(); return l_
            try: opt.step(closure); s.th = th.detach().double()
            except Exception: pass                                      # keep the previous hyper-parameters
        with torch.no_grad():
            s.alpha = torch.cholesky_solve(yc[:, None], torch.linalg.cholesky(Kf(s.th)))[:, 0]
            e = torch.exp(-2 * s.th[:3])
            s.KA = torch.exp(-(torch.cdist(s.UA, s.UA[D[:, 0]]) ** 2) * e[0]).float()        # (|SA|, n)
            s.KM = torch.exp(-(torch.cdist(s.UM, s.UM[D[:, 1]]) ** 2) * e[1]).float()        # (|SM|, n)
            s.KK = torch.exp(-(torch.cdist(s.UK, s.UK[D[:, 2]]) ** 2) * e[2]).float()        # (|SK|, n)
            s.w0 = (torch.exp(2 * s.th[3]) * s.alpha).float()
            # 2026-10-16 (user: "make the predictor faster"): EXACT factorisation of the tables over the DISTINCT
            # attention / MLP members among the n training products (u_A, u_M ~ 1k vs n ~ 10k): table(k) = KA_u S_k KM_u^T
            # with S_k[a, m] = sum of w0 * KK[k] over the training products made of (a, m) -- the same sum regrouped
            ua, s.inv_a = torch.unique(D[:, 0], return_inverse=True); um, s.inv_m = torch.unique(D[:, 1], return_inverse=True)
            s.KA_u = torch.exp(-(torch.cdist(s.UA, s.UA[ua]) ** 2) * e[0]).float()           # (|SA|, u_A)
            s.KM_u = torch.exp(-(torch.cdist(s.UM, s.UM[um]) ** 2) * e[1]).float()           # (|SM|, u_M)
        s.P = None; s.B = None                                          # low-rank tables belong to this fit only
        return s

    def prepare_tables(s, rel_tol=1e-3):
        """2026-10-15 (user: "solve the predictor bottleneck"): the whole-product scoring costs |SA| n |SM| per KV member
        (~8e10 flops at n = 10k, x2 passes x ~2,000 members per round). The KV factor of every table is the row
        C[k] = w0 * KK[k] of the |SK| x n matrix C, whose rank is that of the smooth SE kernel KK -> SVD C = P Q (rank r) and
        precompute r tables B_r = KA diag(Q_r) KM^T once; then table(k) = ym + sum_r P[k, r] B_r. r is AUTOMATIC: the
        smallest rank whose bound on the entry error, sqrt(n) * sigma_{r+1}, is below rel_tol x the GP's noise sd (the
        error is then three orders below what the data can resolve). Falls back to the exact product when r is not small."""
        torch = s.t; n = s.KK.shape[1]
        C = (s.KK * s.w0[None, :]).double()
        U_, S_, Vh = torch.linalg.svd(C, full_matrices=False)
        tol = rel_tol * float(torch.exp(s.th[4])); bound = np.sqrt(n) * torch.cat([S_[1:], S_.new_zeros(1)])
        ok = torch.nonzero(bound <= tol).ravel(); r = int(ok[0]) + 1 if len(ok) else len(S_)
        s.lr_rank = r
        if r * s.KA.shape[0] * s.KM.shape[0] * 4 > 0.5 * (torch.cuda.get_device_properties(0).total_memory if s.dev == 'cuda' else 8e9) or r >= C.shape[0] // 2:
            s.P = None; return r                                         # too large to be worth it: exact tables
        s.P = (U_[:, :r] * S_[:r]).float(); Q = Vh[:r].float()
        s.B = torch.stack([(s.KA * Q[i]) @ s.KM.T for i in range(r)])   # (r, |SA|, |SM|)
        return r

    def table(s, k):
        """posterior mean of every (attention member, MLP member) at KV member k: (|SA|, |SM|) on the device."""
        if getattr(s, 'P', None) is not None:
            return float(s.ym) + torch_einsum_rk(s.P[k], s.B)
        if getattr(s, 'KA_u', None) is not None and os.environ.get('GP_DISTINCT', '1') == '1':
            torch = s.t; uA, uM = s.KA_u.shape[1], s.KM_u.shape[1]
            S = torch.zeros(uA * uM, device=s.KA_u.device, dtype=s.KA_u.dtype)
            S.index_add_(0, s.inv_a * uM + s.inv_m, s.w0 * s.KK[k]); S = S.view(uA, uM)
            nA_, nM_ = s.KA_u.shape[0], s.KM_u.shape[0]
            if nA_ * uA * uM + nA_ * uM * nM_ <= uA * uM * nM_ + nA_ * uA * nM_:   # cheaper multiplication order
                return float(s.ym) + (s.KA_u @ S) @ s.KM_u.T
            return float(s.ym) + s.KA_u @ (S @ s.KM_u.T)
        return float(s.ym) + (s.KA * (s.w0 * s.KK[k])) @ s.KM.T

    def mu(s, T):
        torch = s.t; T = torch.as_tensor(T, device=s.dev)
        return (float(s.ym) + ((s.KA[T[:, 0]] * s.KM[T[:, 1]] * s.KK[T[:, 2]]) @ s.w0)).double().cpu().numpy()


def product_bo3(a, ev, acc, meas, proto, config, gs, comp):
    """--sampler bo3 (2026-10-11): stage-2 BO over the FULL eps-sets of the three stage-1 group searches -- attention-W x
    MLP-W x KV, every member (no per-bin thinning; user: "why don't we consider the entire epsilon pareto frontiers of
    1st search?"). A product = the attention linears of an attention-set member + the MLP linears of an MLP-set member
    + the K / V / pruning of a KV-set member. The universe (~1e10 triples) is not enumerated: each round scores
    --n_rand random triples plus --n_local one-part swaps of the configs near the attainment curves.
    Surrogate: GP on the GENOME (every per-layer choice: 7 linear bits, K / V bits, log2 group, pruned dims; standardised,
    isotropic Matern-5/2 + white noise; user: "we don't have reasons to not using genome inputs"; surrogate_inputs.py:
    genome >= the 6-dim (loss, bits) summary) -- any measured config trains it, member of a set or not.
    Acquisition: as --sampler ehvi -- expected improvement of the (loss, memory) attainment curve per (context, memory
    stratum), batch of --batch by kriging believer. Selection happens afterwards, outside the search."""
    from scipy.stats import norm
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import Matern, WhiteKernel, ConstantKernel
    from tests.dbs_search import load as _load
    from utils.func import get_net_info
    LIN = ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj', 'mlp.gate_proj', 'mlp.up_proj', 'mlp.down_proj']
    ATT, MLP = LIN[:4], LIN[4:]
    numel = {k: v[0] * v[1] for k, v in config['linear_shape'].items()}; nL = int(config['n_block'])
    tot = sum(numel[n] for n in LIN) * nL
    akey = lambda x: json.dumps({n: x['q']['w'][n] for n in ATT}, sort_keys=True)
    mkey = lambda x: json.dumps({n: x['q']['w'][n] for n in MLP}, sort_keys=True)
    kkey = lambda x: json.dumps([x['q']['k'], x['q']['v'], x['p']], sort_keys=True)
    SA, SM, SK = (_load(f)[1] for f in (a.attn_stats, a.mlp_stats, a.kv_stats))
    ia = {akey(e[0]): i for i, e in enumerate(SA)}; im = {mkey(e[0]): i for i, e in enumerate(SM)}; ik = {kkey(e[0]): i for i, e in enumerate(SK)}
    ca = np.array([sum(numel[n] * b for n in ATT for b in e[0]['q']['w'][n]) for e in SA]) / tot   # contribution to wbits
    cm = np.array([sum(numel[n] * b for n in MLP for b in e[0]['q']['w'][n]) for e in SM]) / tot
    ck = np.array([e[2] for e in SK])                                                                # eff_kvbits
    arch = lambda i, j, k: {'q': {'w': {**{n: SA[i][0]['q']['w'][n] for n in ATT}, **{n: SM[j][0]['q']['w'][n] for n in MLP}},
                                  'k': SK[k][0]['q']['k'], 'v': SK[k][0]['q']['v']}, 'p': SK[k][0]['p']}
    # per-part genome blocks: a product's genome is assembled from its parts
    gsA = np.array([[e[0]['q']['w'][n][l] for l in range(nL) for n in ATT] for e in SA], float)
    gsM = np.array([[e[0]['q']['w'][n][l] for l in range(nL) for n in MLP] for e in SM], float)
    gsK = np.array([[v for l in range(nL) for v in (e[0]['q']['k'][l][0], np.log2(e[0]['q']['k'][l][1]), e[0]['q']['v'][l][0],
                                                     np.log2(e[0]['q']['v'][l][1]), e[0]['p']['k'][l], e[0]['p']['v'][l])] for e in SK], float)
    def gx(x):                                                  # genome in [attention | MLP | KV] block order
        return np.r_[[x['q']['w'][n][l] for l in range(nL) for n in ATT], [x['q']['w'][n][l] for l in range(nL) for n in MLP],
                     [v for l in range(nL) for v in (x['q']['k'][l][0], np.log2(x['q']['k'][l][1]), x['q']['v'][l][0],
                                                      np.log2(x['q']['v'][l][1]), x['p']['k'][l], x['p']['v'][l])]]
    gtrip = lambda I, J, K: np.hstack([gsA[I], gsM[J], gsK[K]])
    # memory is exactly linear in (wbits, eff_kvbits) at a fixed context: fit it per context on a few triples
    rng = np.random.default_rng(a.seed); smp = [(rng.integers(len(SA)), rng.integers(len(SM)), rng.integers(len(SK))) for _ in range(24)]
    coef = []
    for n_tok in a.ctx:
        Mm = np.array([get_net_info(arch(*t), config, gs, n_token=n_tok, residual_length=128, attn_sink=8)['memory'] / 2 ** 30 for t in smp])
        coef.append(np.linalg.lstsq(np.column_stack([np.ones(24), [ca[t[0]] + cm[t[1]] for t in smp], [ck[t[2]] for t in smp]]), Mm, rcond=None)[0])
    memf = lambda c, wb, kv: c[0] + c[1] * wb + c[2] * kv
    _La, _Lb = min(a.ctx), max(a.ctx); _cA, _cB = np.array(coef[a.ctx.index(_La)]), np.array(coef[a.ctx.index(_Lb)])
    memL = lambda L, wb, kv: memf(_cA + (L - _La) / max(_Lb - _La, 1) * (_cB - _cA), wb, kv)   # memory is affine in L
    def targets(n, rng_, wb_all, kv_all):
        # deployment targets (L, M): L log-uniform over [min, max] --ctx, M uniform over that length's 1-99% memory range
        out = []
        for _ in range(n):
            L = float(np.exp(rng_.uniform(np.log(_La), np.log(_Lb)))); mm_ = memL(L, wb_all, kv_all)
            out.append((L, float(rng_.uniform(*np.percentile(mm_, [1, 99])))))
        return out
    lA, lM, lK = (np.log(np.array([e[1] for e in S_])) for S_ in (SA, SM, SK))     # stage-1 losses of the members
    def front(lo, co):                                           # Pareto members of one set in (stage-1 loss, cost)
        o = np.lexsort((lo, co)); keep, best = [], np.inf
        for i in o:
            if lo[i] < best: keep.append(i); best = lo[i]
        return np.array(keep)
    FA, FM, FK = front(lA, ca), front(lM, cm), front(lK, ck)
    if getattr(a, 'acq', 'ei') == 'exact':
        print(f'[bo3] exact: fronts attention {len(FA)} x MLP {len(FM)} x KV {len(FK)} = {len(FA) * len(FM) * len(FK):.3g} triples', flush=True)
    print(f'[bo3] eps-sets: attention {len(SA)} x MLP {len(SM)} x KV {len(SK)} = {len(SA) * len(SM) * len(SK):.3g} triples; '
          f'memory axes at {a.ctx} tokens; {len(meas)} measured seed configs', flush=True)
    if hasattr(ev, 'map'):                                       # the proxy is deterministic per GPU type: seeds must reproduce
        ref = sorted(meas.values(), key=lambda t: t[1]); ref = ref[::max(len(ref) // 6, 1)][:6]; got = ev.map([t[0] for t in ref])
        rel = [abs(g / t[1] - 1) for g, t in zip(got, ref) if g == g]
        print(f'[bo3] pool check: {len(rel)}/{len(ref)} re-measured, |rel diff| ' + ' '.join('%.4f' % x for x in rel), flush=True)
        if len(rel) < len(ref) - 1 or np.median(rel) > 0.003:
            raise SystemExit('[bo3] the pool does not reproduce the stored proxy values (other GPU type / protocol?) -- abort')
    start, theta0 = 1, None
    if a.resume:
        import glob as _glob
        for f in sorted(_glob.glob(os.path.join(a.out, 'iter_*.stats')), key=lambda q: -int(q.rsplit('_', 1)[1].split('.')[0])):
            try: A_ = json.load(open(f))
            except ValueError: continue
            cv_ = _resume_units(A_, a); [meas.__setitem__(json.dumps(e[0], sort_keys=True), (e[0], cv_(e[0], float(e[1])), (e[2], e[3]))) for e in A_['archive']]
            start = int(A_['iteration']) + 1; theta0 = np.array(A_['gp_theta']) if A_.get('gp_theta') else None
            print(f'[bo3] resumed from {f}: {len(meas)} measured, next round {start}', flush=True); break
    if a.acq == 'evo':
        # ---- EvoPress-style evolution per deployment cell (2026-10-13; Sieberling et al., ICML 2025: (1+lambda)-EA with
        # budget-preserving "level switch" mutations and multi-step selection on growing calibration data -- the strongest
        # published search for LLM bit allocation). No surrogate, no target lengths: one elite per (L, M) cell (8 lengths
        # log-spaced over --ctx x 12 memory levels). Start = the composed best of the cell (stage-1 values model, as ccr).
        # Mutation: replace one part (attention / MLP / KV) by a random member of its FULL eps-set (off-front members
        # included: interactions are what the composition cannot see) and, if the cell's memory window [0.97 M, M] is left,
        # switch a second part to the member closest in cost that restores it. Selection: 8 offspring on the first quarter
        # of the documents -> the best 2 on ALL documents -> replace the elite if better. Budget = --rounds x --batch x
        # documents doc-evaluations (= the BO arms).
        ND = len(proto['doc_ids']) if proto.get('doc_ids') else int(proto['n_sample'])
        q1 = max(ND // 4, 1); D1 = list(range(q1))
        budget = a.rounds * a.batch * ND; used = 0; lam, top = 8, 2
        Ls = np.exp(np.linspace(np.log(min(a.ctx)), np.log(max(a.ctx)), 8))
        feat = lambda x, y_, z: np.column_stack([np.ones_like(x), x, y_, z, x * z, y_ * z, x * y_, x * x, y_ * y_, z * z])
        tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
        def fullval(t):
            o_ = arch(*t); k_ = json.dumps(o_, sort_keys=True)
            return np.log(meas[k_][1]) if k_ in meas and meas[k_][1] > 0 else None
        def measure_full(ts):
            nonlocal used
            ts = [t for t in dict.fromkeys(ts) if fullval(t) is None]
            if not ts: return
            batch = [arch(*t) for t in ts]; ys = ev.map(batch); used += len(ts) * ND
            for o_, y_ in zip(batch, ys):
                if y_ == y_: meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
        # cells and their composed starts
        M_ = [(t[0], np.log(t[1])) for t in meas.values() if t[1] > 0]
        dec = [(ia[akey(x)], im[mkey(x)], ik[kkey(x)], v) for x, v in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
        Di = np.array([d[:3] for d in dec]); yv = np.array([d[3] for d in dec])
        beta = np.linalg.lstsq(feat(lA[Di[:, 0]], lM[Di[:, 1]], lK[Di[:, 2]]), yv, rcond=None)[0]
        gi, gj, gk = np.meshgrid(FA, FM, FK, indexing='ij'); gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()
        pred = np.empty(len(gi), np.float32)
        for c0 in range(0, len(gi), 1000000):
            sl = slice(c0, c0 + 1000000); pred[sl] = feat(lA[gi[sl]], lM[gj[sl]], lK[gk[sl]]) @ beta
        # NO BINS (user 2026-10-13): 96 random epsilon-constraints on the three costs (w ~ Dirichlet(1,1,1) on costs scaled to
        # their 1-99% range on the composed front, level B uniform over the range of w . cost), drawn once; one elite each
        C3 = [ca[gi], cm[gj], ck[gk]]; lo3 = np.array([np.quantile(x, 0.01) for x in C3]); hi3 = np.array([np.quantile(x, 0.99) for x in C3])
        NC = np.column_stack([(x - l_) / (h_ - l_) for x, l_, h_ in zip(C3, lo3, hi3)]).astype(np.float32)
        crng = np.random.default_rng(1000); cells = []        # [(w, B), elite triple]
        for _ in range(96):
            w3 = crng.dirichlet([1.0, 1.0, 1.0]); sc = NC @ w3.astype(np.float32); Bc = float(crng.uniform(*np.quantile(sc, [0.01, 0.99])))
            bx = np.flatnonzero(sc <= Bc)
            if len(bx): x = bx[np.argmin(pred[bx])]; cells.append([(tuple(float(v) for v in w3), Bc), (int(gi[x]), int(gj[x]), int(gk[x]))])
        ncost = lambda A_i, M_i, K_i: np.column_stack([(ca[A_i] - lo3[0]) / (hi3[0] - lo3[0]), (cm[M_i] - lo3[1]) / (hi3[1] - lo3[1]),
                                                       (ck[K_i] - lo3[2]) / (hi3[2] - lo3[2])])
        def inbox(c, t):
            w3, Bc = c[0]; return float(ncost(np.array([t[0]]), np.array([t[1]]), np.array([t[2]]))[0] @ np.array(w3)) <= Bc
        gen = 0
        if a.resume:
            import glob as _glob
            for f in sorted(_glob.glob(os.path.join(a.out, 'iter_*.stats')), key=lambda q: -int(q.rsplit('_', 1)[1].split('.')[0])):
                try: A_ = json.load(open(f))
                except ValueError: continue
                cv_ = _resume_units(A_, a); [meas.__setitem__(json.dumps(e[0], sort_keys=True), (e[0], cv_(e[0], float(e[1])), (e[2], e[3]))) for e in A_['archive']]
                if A_['evo_cells'] and len(A_['evo_cells'][0]) == 2 and len(A_['evo_cells'][0][0]) == 2:   # constraint cells
                    cells = [[(tuple(c[0][0]), float(c[0][1])), tuple(c[1])] for c in A_['evo_cells']]
                used = int(A_['evo_used']); gen = int(A_['iteration'])
                print(f'[evo] resumed from {f}: generation {gen}, {used} / {budget} doc-evaluations', flush=True); break
        if gen == 0: measure_full([c[1] for c in cells])
        costs = (ca, cm, ck); sizes = (len(SA), len(SM), len(SK))
        while used < budget:
            gen += 1; t0 = time.time(); offs = []                 # (cell index, triple)
            for ci, c_ in enumerate(cells):
                t = c_[1]; tried = set()
                for _ in range(lam * 20):
                    if len([o for o in offs if o[0] == ci]) >= lam: break
                    t2 = list(t); p_ = int(rng.integers(3))
                    near = np.flatnonzero(np.abs(costs[p_] - costs[p_][t[p_]]) <= (0.03 if p_ < 2 else 0.25))
                    t2[p_] = int(rng.choice(near)) if len(near) else int(rng.integers(sizes[p_]))
                    if not inbox(c_, t2):                       # level switch: a second part brings it back into the cost box
                        q_ = int(rng.choice([x for x in range(3) if x != p_]))
                        b = [np.full(sizes[q_], ca[t2[0]]), np.full(sizes[q_], cm[t2[1]]), np.full(sizes[q_], ck[t2[2]])]
                        b[q_] = costs[q_]; w3, Bc = c_[0]
                        nb = np.column_stack([(b[0] - lo3[0]) / (hi3[0] - lo3[0]), (b[1] - lo3[1]) / (hi3[1] - lo3[1]), (b[2] - lo3[2]) / (hi3[2] - lo3[2])])
                        ok_ = np.flatnonzero(nb @ np.array(w3) <= Bc)
                        ok_ = ok_[np.argsort(np.abs(costs[q_][ok_] - costs[q_][t2[q_]]))[:20]]   # stay near the current level
                        if not len(ok_): continue
                        t2[q_] = int(rng.choice(ok_))
                    tt = tuple(t2)
                    if tt == tuple(t) or tt in tried or fullval(tt) is not None: continue
                    tried.add(tt); offs.append((ci, tt))
            # multi-step selection: offspring on the first quarter of the documents, the best `top` per cell on all
            ks = list(dict.fromkeys(o[1] for o in offs)); vals = {}
            if ks:
                ys = ev.map([dict(arch(*tt), _docs=D1) for tt in ks]); used += len(ks) * q1
                vals = {tt: (np.log(y_) if y_ == y_ and y_ > 0 else np.inf) for tt, y_ in zip(ks, ys)}
            fin = []
            for ci in range(len(cells)):
                mine = sorted({o[1] for o in offs if o[0] == ci}, key=lambda tt: vals.get(tt, np.inf))[:top]
                fin += mine
            measure_full(fin)
            upd = 0
            for ci, c_ in enumerate(cells):
                t = c_[1]; best = t; bv = fullval(t) if fullval(t) is not None else np.inf
                for tt in {o[1] for o in offs if o[0] == ci}:
                    v_ = fullval(tt)
                    if v_ is not None and v_ < bv: best, bv = tt, v_
                if best != t: cells[ci][1] = best; upd += 1
            rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
            st_ = dict(archive=rows, candidates=[], protocol=proto, iteration=gen, elite_search=vars(a), evo_used=used,
                       evo_cells=[[[list(c[0][0]), c[0][1]], list(c[1])] for c in cells])
            write_round(a.out, gen, st_)
            print(f'[evo] generation {gen}: {len(offs)} offspring, {len(fin)} measured on all {ND} documents, {upd} / {len(cells)} '
                  f'cell elites improved; {used} / {budget} doc-evaluations ({time.time() - t0:.0f}s)', flush=True)
        write_round(a.out, 200, st_)
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'product bo3: evo {len(meas)} measured, {used} doc-evaluations\nTotal time: done\n')
        return
    if a.acq == 'ccr':
        # ---- compose-correct-race (2026-10-13; user: "why keep BO, which is not for arbitrary length and memory?",
        # "do you understand the intention?"). Stage 2 EXPLOITS the decomposition instead of a black-box search:
        #   compose  the joint objective is predicted from the three parts' stage-1 values (finding 123: R2 0.99) and memory
        #            is additive and affine in L, so the candidates of EVERY deployment (L, M) come from the product of the
        #            three stage-1 fronts at no evaluation cost (Pareto-front arithmetics, Haubelt & Teich 2003; monotone
        #            co-design, Alharbi et al. 2026)
        #   correct  the composition model is refitted on every fully measured product: additive in the stage-1 values +
        #            rank-2 interactions over part identities (finding 244: in-box tau 0.685 -> 0.827 on held-out products)
        #   race     per (L, M) cell the composed top-16 are raced over DOCUMENTS (successive halving, Hyperband / EvoPress
        #            multi-step selection): 16 on the first quarter of the documents -> 8 on the second quarter -> the 4
        #            survivors on ALL documents (their value = the standard objective). Document noise (~2%) is as large as
        #            the gaps between contenders, so evaluations go to separating them, not to exploring.
        # Race groups: 96 random epsilon-constraints on the three costs per round (no bins). Budget =
        # --rounds x --batch x documents doc-evaluations (= the BO arms' 50 x 200 full evaluations). No GP, no lengths.
        ND = len(proto['doc_ids']) if proto.get('doc_ids') else int(proto['n_sample'])
        budget = a.rounds * a.batch * ND; used = 0; thr = None; sd_pool = [0.0, 0]; thr_prev = None; T_prev = None
        Ls = np.exp(np.linspace(np.log(min(a.ctx)), np.log(max(a.ctx)), 8))
        feat = lambda x, y_, z: np.column_stack([np.ones_like(x), x, y_, z, x * z, y_ * z, x * y_, x * x, y_ * y_, z * z])
        part = {}                                                  # triple key -> {document: log value}
        tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
        sw = 0
        if a.resume:
            import glob as _glob
            fs = sorted(_glob.glob(os.path.join(a.out, 'iter_*.stats')), key=lambda q: -int(q.rsplit('_', 1)[1].split('.')[0]))
            for f in fs:
                try: A_ = json.load(open(f))
                except ValueError: continue
                cv_ = _resume_units(A_, a); [meas.__setitem__(json.dumps(e[0], sort_keys=True), (e[0], cv_(e[0], float(e[1])), (e[2], e[3]))) for e in A_['archive']]
                part = {int(k): {int(d_): v for d_, v in d.items()} for k, d in A_.get('ccr_part2', {}).items()}   # per document
                used = int(A_.get('ccr_used', 0)); sw = int(A_['iteration'])
                print(f'[ccr] resumed from {f}: {len(meas)} measured, {used} / {budget} doc-evaluations used', flush=True); break
        # chunk size and the initial per-document noise, measured once: 4 seed configs on one document and on all documents
        probe = [t[0] for t in sorted(meas.values(), key=lambda t: t[1])[::max(len(meas) // 4, 1)][:4]]
        ev.map([dict(x, _docs=[0]) for x in probe]); s1_ = [q for q in getattr(ev, 'secs', []) if q]
        ev.map([dict(x, _docs=list(range(ND))) for x in probe]); sA_ = [q for q in getattr(ev, 'secs', []) if q]
        PD = [q for q in getattr(ev, 'perdoc', []) if q]; used += len(probe) * (ND + 1)
        dsec = max((np.median(sA_) - np.median(s1_)) / max(ND - 1, 1), 1e-3) if s1_ and sA_ else 1.0
        bsec = max(np.median(s1_) - dsec, 0.0) if s1_ else 1.0
        chunk = int(np.clip(np.ceil(bsec / dsec), 1, max(ND // 2, 1)))
        if len(PD) >= 2:
            Yp = np.log(np.array(PD)); Ep = Yp - Yp.mean(1)[:, None] - (Yp.mean(0) - Yp.mean())[None, :]
            sig_d0 = float(np.sqrt((Ep ** 2).sum() / max((Yp.shape[0] - 1) * (Yp.shape[1] - 1), 1)))
        else: sig_d0 = 0.05
        chk = [abs(np.mean(q) / meas[json.dumps(x, sort_keys=True)][1] - 1) for x, q in zip(probe, PD)]
        print(f'[ccr] timing: build {bsec:.1f}s + {dsec:.2f}s per document -> race chunks of {chunk} documents; per-document '
              f'noise {sig_d0:.4f} (log); mean(per-document) vs stored objective |rel diff| ' + ' '.join(f'{c_:.4f}' for c_ in chk), flush=True)
        while used < budget:
            sw += 1; t0 = time.time()
            M_ = [(t[0], np.log(t[1])) for t in meas.values() if t[1] > 0]
            dec = [(ia[akey(x)], im[mkey(x)], ik[kkey(x)], v) for x, v in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
            Di = np.array([d[:3] for d in dec]); yv = np.array([d[3] for d in dec])
            beta = np.linalg.lstsq(feat(lA[Di[:, 0]], lM[Di[:, 1]], lK[Di[:, 2]]), yv, rcond=None)[0]
            r_ = yv - feat(lA[Di[:, 0]], lM[Di[:, 1]], lK[Di[:, 2]]) @ beta
            # rank-2 interactions over part IDENTITIES (attention x KV, MLP x KV, attention x MLP), ALS with ridge 1
            PR = [(0, 2), (1, 2), (0, 1)]; SZ = [len(SA), len(SM), len(SK)]; rk = 2; frng = np.random.default_rng(sw)
            FF = {q: [np.zeros((SZ[q[0]], rk)), np.zeros((SZ[q[1]], rk))] for q in PR}
            for q in PR: FF[q][0][:] = frng.normal(0, 0.01, FF[q][0].shape); FF[q][1][:] = frng.normal(0, 0.01, FF[q][1].shape)
            ipr = lambda t, q: np.sum(FF[q][0][t[:, q[0]]] * FF[q][1][t[:, q[1]]], 1)
            for _ in range(15):
                for q in PR:
                    for side in (0, 1):
                        oth = 1 - side; rr = r_ - sum(ipr(Di, q2) for q2 in PR) + ipr(Di, q)
                        idx = Di[:, q[side]]; Xo = FF[q][oth][Di[:, q[oth]]]
                        for u in np.unique(idx):
                            s_ = idx == u; X_ = Xo[s_]; FF[q][side][u] = np.linalg.solve(X_.T @ X_ + np.eye(rk), X_.T @ rr[s_])
            res = r_ - sum(ipr(Di, q) for q in PR)
            gi, gj, gk = np.meshgrid(FA, FM, FK, indexing='ij'); gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()
            if len(gi) > 3e7:                                      # keep the enumeration bounded
                sel_ = np.random.default_rng(sw).choice(len(gi), int(3e7), replace=False); gi, gj, gk = gi[sel_], gj[sel_], gk[sel_]
            pred = np.empty(len(gi), np.float32)
            for c0 in range(0, len(gi), 1000000):
                sl = slice(c0, c0 + 1000000); tt_ = np.column_stack([gi[sl], gj[sl], gk[sl]])
                pred[sl] = feat(lA[gi[sl]], lM[gj[sl]], lK[gk[sl]]) @ beta + sum(ipr(tt_, q) for q in PR)
            tk_ = tkey(gi, gj, gk); done_ = np.isin(tk_, np.array(sorted(set(int(tkey(*d[:3])) for d in dec) | set(part)), np.int64))
            wb_ = ca[gi] + cm[gj]; kv_ = ck[gk]; cells = []
            # 2026-10-13: cells in COST space -- 12 wbits bins x 8 eff_kvbits bins over the composed front's 1-99% range.
            # Memory at ANY length is c0 + c1 wbits + L c2 eff_kvbits, so the (objective, wbits, eff_kvbits) front holds the
            # best config of every (L, M); length and memory enter only at selection (user: loss / wbits / kvbits search,
            # select by length and memory in the benchmark phase).
            # 2026-10-13 (user: "I prefer no bins; if bins are needed they must be automatic"): NO BINS. Each round draws 96
            # random epsilon-constraints on the three costs of the (objective, attention, MLP, eff_kv) front: a weight vector
            # w ~ Dirichlet(1, 1, 1) over the costs (each scaled to its 1-99% range on the composed front) and a level B uniform
            # over the range of w . cost; the race candidates of a constraint are the 16 best predicted triples with
            # w . cost <= B. Minimising the objective under random constraints reaches every point of the front, convex or not
            # (epsilon-constraint method; random scalarisations, Paria et al. UAI 2019 / Golovin & Zhang 2020). Memory at any
            # length is one such constraint (w ~ (1, 1, L c2 / c1)), so every (L, M) is covered without lengths or bins.
            # 2026-10-13 (user: "why 96 constraints?"): nothing fixed by hand --
            #   round size  starts at 100 full evaluations and grows x1.5 while measured throughput still rises >= 5%
            #   which configs   one per random epsilon-constraint, by THOMPSON SAMPLING on the composition model: a draw
            #               pred + sigma_model * N(0, 1) per feasible candidate, the minimum is measured (exploration follows
            #               the model's own uncertainty); constraints are drawn one at a time until the round is filled
            #   race        document chunks of `chunk` documents (build time / per-document time, measured once); after each
            #               chunk a pick stops when its estimated full mean (documents seen, corrected by the per-document
            #               offsets learned from all complete measurements) is worse than the constraint's measured incumbent
            #               by more than 1.96 standard errors of the pooled per-document noise; the rest are scored on every
            #               document (value = the standard objective)
            C3 = [ca[gi], cm[gj], kv_]; lo3 = [np.quantile(x, 0.01) for x in C3]; hi3 = [np.quantile(x, 0.99) for x in C3]
            NC = np.column_stack([(x - l_) / (h_ - l_) for x, l_, h_ in zip(C3, lo3, hi3)]).astype(np.float32)
            NCm = np.column_stack([(ca[Di[:, 0]] - lo3[0]) / (hi3[0] - lo3[0]), (cm[Di[:, 1]] - lo3[1]) / (hi3[1] - lo3[1]),
                                   (ck[Di[:, 2]] - lo3[2]) / (hi3[2] - lo3[2])])
            crng = np.random.default_rng(1000 + sw); sig_m = float(np.std(res)); t_fit = time.time() - t0
            # round size: grown x1.5 while the measured throughput (doc-evaluations per wall second) still rises by >= 5%
            # -- per-round overheads (refit, picks, pool dispatch tails) get amortised automatically; start: 100 full evals
            if thr is None: T = ND * 100
            elif thr_prev is None or thr > 1.05 * thr_prev: T = T_prev * 1.5
            else: T = T_prev
            T = min(T, max(budget - used, ND)); T_prev = T; thr_prev = thr if thr is not None else thr_prev
            full_ = [v for v in part.values() if len(v) >= ND]
            if len(full_) >= 2:
                Yd = np.array([[r[d] for d in range(ND)] for r in full_]); doff = (Yd - Yd.mean(1, keepdims=True)).mean(0)
                Ed = Yd - Yd.mean(1, keepdims=True) - doff[None, :]; sd_d = float(np.sqrt((Ed ** 2).sum() / max((len(Yd) - 1) * (ND - 1), 1)))
            else: doff = np.zeros(ND); sd_d = sig_d0
            picks, chosen, tries_ = [], set(), 0; t_r0 = time.time(); used0 = used
            sub_ = crng.choice(len(NC), min(len(NC), 100000), replace=False)        # quantiles of w . cost on a subsample
            while len(picks) * chunk < T / 2 and tries_ < 20000:
                tries_ += 1
                w3 = crng.dirichlet([1.0, 1.0, 1.0]); sc = NC @ w3.astype(np.float32)
                Bc = crng.uniform(*np.quantile(sc[sub_], [0.01, 0.99]))
                bx = np.flatnonzero((sc <= Bc) & ~done_)
                if not len(bx): continue
                pb = pred[bx].min(); bx = bx[pred[bx] <= pb + 5.0 * sig_m]         # Thompson minimum lies here w.p. ~1
                x = int(bx[np.argmin(pred[bx] + sig_m * crng.standard_normal(len(bx)).astype(np.float32))])
                if x in chosen: continue
                im_ = NCm @ w3 <= Bc; inc = float(yv[im_].min()) if im_.any() else np.inf
                chosen.add(x); picks.append((x, inc))
            alive = list(picks); seen = 0
            while alive and seen < ND:
                docs = list(range(seen, min(seen + chunk, ND))); seen += len(docs)
                need = [x for x, _ in alive if not all(d in part.get(int(tk_[x]), {}) for d in docs)]
                if need:
                    ev.map([dict(arch(gi[x], gj[x], gk[x]), _docs=docs) for x in need]); used += len(need) * len(docs)
                    for x, pd_ in zip(need, getattr(ev, 'perdoc', [None] * len(need))):
                        if pd_ and len(pd_) == len(docs):
                            part.setdefault(int(tk_[x]), {}).update({d: float(np.log(v)) for d, v in zip(docs, pd_)})
                if seen >= ND: break
                keep = []
                for x, inc in alive:
                    v = [part.get(int(tk_[x]), {}).get(d) for d in range(seen)]
                    if any(q is None for q in v): continue                       # failed evaluation
                    est = float(np.mean(v) - doff[:seen].mean())
                    if est - inc > 1.96 * sd_d / np.sqrt(seen): continue          # clearly no improvement: stop here
                    keep.append((x, inc))
                alive = keep
            fin = sorted({x for x, _ in alive if all(d in part.get(int(tk_[x]), {}) for d in range(ND))})
            for x in fin:
                o_ = arch(gi[x], gj[x], gk[x]); v_ = float(np.mean(np.exp([part[int(tk_[x])][d] for d in range(ND)])))
                meas[json.dumps(o_, sort_keys=True)] = (o_, v_, comp(o_))
            thr = (used - used0) / max(time.time() - t_r0, 1.0)
            cells = [[x] for x, _ in picks]
            rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
            st_ = dict(archive=rows, candidates=[], protocol=proto, iteration=sw, elite_search=vars(a), ccr_used=used,
                       ccr_part2={str(k): {str(d_): v for d_, v in d.items()} for k, d in part.items()}, ccr_chunk=chunk)
            write_round(a.out, sw, st_)
            print(f'[ccr] round {sw}: model on {len(dec)} products (residual sd {np.std(res):.4f} log), {len(gi):.3g} front '
                  f'triples, {len(cells)} constraints / Thompson picks -> {len(fin)} measured on all {ND} documents '
                  f'(round target {T:.0f} doc-evaluations, per-document noise {sd_d:.4f}); '
                  f'{used} / {budget} doc-evaluations ({time.time() - t0:.0f}s)', flush=True)
        write_round(a.out, 200, st_)      # the arms pipeline reads round 200
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'product bo3: ccr {len(meas)} measured, {used} doc-evaluations\nTotal time: done\n')
        return
    if a.acq == 'ts3':
        # ---- Thompson sampling per random budget on the (objective, wbits, eff_kv) front (2026-10-13, findings 248-249;
        # user: "why PSI? it targets multi-KV companions", "why can't we find a method for the eps-front product without
        # length and memory?"). Nothing here knows a length or a memory value.
        #   target      (objective, wbits, eff_kvbits) -- memory at ANY length is c0 + c1 wbits + L c2 eff_kvbits, so this
        #               front holds the best config of every (L, M) (second_search.py's objectives). NOT (objective,
        #               attention, MLP, eff_kv): the joint objective rises with each member's stage-1 loss, so EVERY triple of
        #               the three stage-1 fronts is Pareto-optimal in 4-D -- the 4-D "front" is the whole product (eps-PAL:
        #               94% undecided); 4-D acquisitions spread evaluations over it (pool simulation: worse at every count)
        #   candidates  every triple of the three stage-1 fronts, scored by the composition model with its Laplace
        #               uncertainty (_CompModel), refitted every round on all measured products
        #   pick        one random budget per pick: u uniform over the candidates' (wbits, eff_kv) box (an epsilon-constraint
        #               on both costs, all of them equally likely); one Thompson draw mu + sigma N(0, 1) over the unmeasured
        #               candidates that fit u; its minimum is measured when it beats the measured incumbent of u by the tie
        #               level (1%). Budgets are drawn until the batch is full: no budget count, no bins, no grid
        #   measure     every document (document racing stopped only 7-15% of the picks on 8 documents and halved throughput)
        # Pool simulation (finding 249, 5 seeds): best of greedy / eps-PI / eps-PAL / band-uniform / 4-D Thompson.
        tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
        CMd = _CompModel(lA, lM, lK, [len(SA), len(SM), len(SK)])
        g0 = np.stack(np.meshgrid(FA, FM, FK, indexing='ij'), -1).reshape(-1, 3)        # the product of the stage-1 FRONTS
        EPS_POOL = getattr(a, 'ts3_pool', 'eps') == 'eps'
        if EPS_POOL:   # budget box over the whole eps-set product
            lo2 = (float(ca.min() + cm.min()), float(ck.min())); hi2 = (float(ca.max() + cm.max()), float(ck.max()))
        else:
            lo2 = (float((ca[FA].min() + cm[FM].min())), float(ck[FK].min())); hi2 = (float(ca[FA].max() + cm[FM].max()), float(ck[FK].max()))
        tie = np.log1p(0.01)
        wbits_of = lambda x: sum(numel[n] * b for n in LIN for b in x['q']['w'][n]) / tot
        print(f'[ts3] candidates: {"eps-set product (fronts + one-part swaps + random)" if EPS_POOL else "front product"}; '
              f'{len(g0):.3g} front triples, eps-sets {len(SA)} x {len(SM)} x {len(SK)}; budget box wbits [{lo2[0]:.3f}, {hi2[0]:.3f}] x '
              f'eff_kv [{lo2[1]:.3f}, {hi2[1]:.3f}]', flush=True)
        for r in range(start, a.rounds + 1):
            t0 = time.time()
            M_ = [(t[0], np.log(t[1])) for t in meas.values() if t[1] > 0]
            dec = [(ia[akey(x)], im[mkey(x)], ik[kkey(x)], v) for x, v in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
            Di = np.array([d[:3] for d in dec]); yv = np.array([d[3] for d in dec])
            CMd.fit(Di, yv, seed=r)
            # 2026-10-15 (user: "exploration is allowed; exploitation = never use configs outside the stage-1 eps-Pareto
            # PRODUCT"): the candidates are the WHOLE eps-set product, not only the fronts' product -- 68-77% of the measured
            # stage-2 front uses at least one off-front eps member, and restricting to fronts costs +37% / +19% regret in
            # the pool simulation (finding 257). 1.7e10-3.5e10 triples cannot be scored every round, so each round's pool =
            #   the fronts' product  +  ONE-PART SWAPS of every measured non-dominated (objective, wbits, eff_kv) product into
            #   every member of that part's eps-set (where interactions reorder near-ties)  +  a fresh random sample of the
            #   eps-set product as large as the fronts' product (coverage)
            if EPS_POOL:
                wd = ca[Di[:, 0]] + cm[Di[:, 1]]; kd = ck[Di[:, 2]]; nd = np.ones(len(Di), bool)
                for c0 in range(0, len(Di), 2000):
                    sl = slice(c0, c0 + 2000)
                    nd[sl] = ~((wd[None, :] <= wd[sl, None]) & (kd[None, :] <= kd[sl, None]) & (yv[None, :] < yv[sl, None])).any(1)
                N_ = Di[nd]; parts = [g0]
                for q, S_ in enumerate((SA, SM, SK)):
                    X_ = np.repeat(N_, len(S_), 0); X_[:, q] = np.tile(np.arange(len(S_)), len(N_)); parts.append(X_)
                prng = np.random.default_rng(7 + r)
                parts.append(np.column_stack([prng.integers(len(SA), size=len(g0)), prng.integers(len(SM), size=len(g0)), prng.integers(len(SK), size=len(g0))]))
                G_ = np.concatenate(parts); _, ui = np.unique(tkey(G_[:, 0], G_[:, 1], G_[:, 2]), return_index=True); G_ = G_[ui]
            else:
                G_ = g0
            gi, gj, gk = G_[:, 0], G_[:, 1], G_[:, 2]; del G_
            wb_ = (ca[gi] + cm[gj]).astype(np.float32); kv_ = ck[gk].astype(np.float32); tk_ = tkey(gi, gj, gk)
            pred = np.empty(len(gi), np.float32); sdv = np.empty(len(gi), np.float32)
            for c0 in range(0, len(gi), 500000):
                sl = slice(c0, c0 + 500000); T_ = np.column_stack([gi[sl], gj[sl], gk[sl]]); pred[sl] = CMd.mu(T_); sdv[sl] = CMd.sd(T_)
            ok_ = ~np.isin(tk_, np.array(sorted(set(int(tkey(*d[:3])) for d in dec)), np.int64))
            yall = np.array([v for _, v in M_]); wm = np.array([wbits_of(x) for x, _ in M_]); km = np.array([meas[json.dumps(x, sort_keys=True)][2][1] for x, _ in M_])
            crng = np.random.default_rng(1000 + r); picks, tries, acc_ = [], 0, 0; t1 = time.time()
            while len(picks) < a.batch and tries < 20000:
                tries += 1
                if getattr(a, 'ts3_budget', 'alt') == 'box' or tries % 2:
                    # box cap: wbits <= uw and eff_kv <= uk (covers axis-aligned budgets = short contexts)
                    uw, uk = crng.uniform(lo2[0], hi2[0]), crng.uniform(lo2[1], hi2[1])
                    f_ = np.flatnonzero((wb_ <= uw) & (kv_ <= uk) & ok_); im_ = (wm <= uw) & (km <= uk)
                else:
                    # 2026-10-14 (finding 254): a LINE, the exact shape of a deployment budget (memory = c0 + c1 wbits + (L/128K)
                    # c2 eff_kv): slope uniform over angles in the candidates' normalised plane (every L), level uniform. Box and
                    # line draws alternate -- boxes cover short contexts, lines long ones (pool simulation: regret -21% Llama,
                    # -10% Qwen vs boxes alone, worse at no length; lines alone lose Qwen 16K)
                    ph = crng.uniform(0, np.pi / 2); c_, s_ = np.cos(ph) / (hi2[0] - lo2[0]), np.sin(ph) / (hi2[1] - lo2[1])
                    sc_ = c_ * wb_ + s_ * kv_; Bv = crng.uniform(float(sc_.min()), float(sc_.max()))
                    f_ = np.flatnonzero((sc_ <= Bv) & ok_); im_ = c_ * wm + s_ * km <= Bv
                if not len(f_): continue
                f_ = f_[pred[f_] <= pred[f_].min() + 5.0 * sdv[f_].max()]                 # the draw's minimum lies here w.p. ~1
                dr = pred[f_] + sdv[f_] * crng.standard_normal(len(f_)).astype(np.float32); b_ = int(np.argmin(dr))
                inc = float(yall[im_].min()) if im_.any() else np.inf
                if dr[b_] < inc - tie: picks.append(int(f_[b_])); ok_[f_[b_]] = False
            t2 = time.time()
            batch = [arch(gi[x], gj[x], gk[x]) for x in picks]; ys = ev.map(batch) if batch else []
            for o_, y_ in zip(batch, ys):
                if y_ == y_: meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
            rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
            write_round(a.out, r, dict(archive=rows, candidates=[], protocol=proto, iteration=r, elite_search=vars(a)))
            print(f'[ts3] round {r}: {len(gi):.3g} candidates' + (f' ({int(nd.sum())} measured front configs swapped)' if EPS_POOL else '') +
                  f'; model on {len(dec)} products (residual sd {np.sqrt(CMd.s2):.4f} log, sigma p50 {np.median(sdv):.4f}); '
                  f'{len(picks)} picks from {tries} random budgets; measured {sum(1 for y_ in ys if y_ == y_)}; {len(meas)} total '
                  f'({time.time() - t0:.0f}s = fit/predict {t1 - t0:.0f} + picks {t2 - t1:.0f} + map {time.time() - t2:.0f})', flush=True)
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'product bo3: ts3 {len(meas)} measured\nTotal time: done\n')
        return
    if a.acq == 'hvi':
        # ---- stage 2 = GENOME RBF + greedy HYPERVOLUME-IMPROVEMENT selection over the current archive front (2026-10-15,
        # findings 258-259; user: "use the genome only", "sample randomly but SELECT considering coverage and predicted loss over
        # the current archive's Pareto front", "keep the 4-D (attention, MLP, KV, loss) space").
        #   predictor  stage 1's RBF (cubic, linear tail, predictor/rbf.py, GPU) on the per-layer genome of every measured
        #              product, refitted every round (held-out error 2.4x below the composition model, finding 259)
        #   candidates GENERATED at random inside the stage-1 eps-set product (never outside it): one-part swaps of every measured
        #              non-dominated product into every eps member of that part + a random eps-product sample of equal size
        #   selection  DETERMINISTIC: value(x) = sum over the budget cells u >= x's costs of area(u) * (R(u) - 1% - mu(x))+, R = the
        #              measured staircase; costs = (attention bits, MLP bits, eff_kv) in 4-D (--hvi_space 4d, default: split
        #              variants at equal wbits count as coverage, finding 258) or (wbits, eff_kv) in 3-D. Greedy batch, each pick
        #              enters R at its predicted value (Kriging believer), lazy evaluation (values only shrink).
        #   stop       when no candidate is predicted to improve any budget cell by more than the 1% tie (pool simulation:
        #              ~2,000 evaluations, regret half of ts3's, finding 259)
        #   stage-1 losses are used ONLY to define the eps-sets (which members exist); nothing in this branch reads them --
        #   no composition model, no stage-1 fronts, no ranking by stage-1 values (user 2026-10-15: "we don't need the 1st-stage
        #   loss in the 2nd stage unless selecting the eps-Paretos")
        if not hasattr(sys.modules.get('torch'), 'tensor'): sys.modules.pop('torch', None)
        import torch, heapq
        from predictor.rbf import RBF
        dev = 'cuda' if torch.cuda.is_available() else 'cpu'
        tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
        D4 = getattr(a, 'hvi_space', '4d') == '4d'; tie = np.log1p(0.01); prng = np.random.default_rng(a.seed)
        print(f'[hvi] genome RBF on {dev}; HVI space {"4-D (attention, MLP, eff_kv)" if D4 else "3-D (wbits, eff_kv)"}; eps-sets '
              f'{len(SA)} x {len(SM)} x {len(SK)}', flush=True)
        costs = lambda I, J, K: (np.column_stack([ca[I], cm[J], ck[K]]) if D4 else np.column_stack([ca[I] + cm[J], ck[K]]))
        SEGP = getattr(a, 'hvi_model', 'rbf') == 'segp'
        GROW = False
        if SEGP:
            torch.backends.cuda.matmul.allow_tf32 = False                 # predictions differ by ~1e-3: no TF32 rounding
            unit = lambda G: (G - G.min(0)) / np.maximum(G.max(0) - G.min(0), 1e-9)
            # KV genes = stage 1's encoding (search_space.encode): ONE (bits, group) option index per K / V per layer + the pruned
            # dims (W genes: bits, an affine map of stage 1's option index). Held-out accuracy equal to the (bits, log2 group)
            # split and to one-hot (stage2_pal.py I, ENC=stage1 / effbits / onehot, 2026-10-15): reuse stage 1's
            kopt = sorted({tuple(x) for e in SK for x in e[0]['q']['k']}); vopt = sorted({tuple(x) for e in SK for x in e[0]['q']['v']})
            gsK1 = np.array([[v for l in range(nL) for v in (kopt.index(tuple(e[0]['q']['k'][l])), vopt.index(tuple(e[0]['q']['v'][l])),
                                                            e[0]['p']['k'][l], e[0]['p']['v'][l])] for e in SK], float)
            GROW = bool(getattr(a, 'grow_parts', False)); STEPG = getattr(a, 'grow_move', 'switch') == 'step'
            W_LO, W_HI = float(min(gsA.min(), gsM.min())), float(max(gsA.max(), gsM.max()))
            # --grow_parts: W genes on the fixed bit range (members appended later must share one scale; per-column min / max of
            # the initial set would put a gene that never varied there at 1e9)
            unitW = (lambda G: (G - W_LO) / max(W_HI - W_LO, 1e-9)) if GROW else unit
            gp = _BlockSEGP(unitW(gsA), unitW(gsM), unit(gsK1), dev)

            def grow_add(part, x):
                """append the weight part of arch x to the attention ('a') or MLP ('m') set (cost and genome from x itself)"""
                nonlocal gsA, gsM, ca, cm
                if part == 'a':
                    ia[akey(x)] = len(SA); SA.append([x, float('nan'), float('nan')])
                    gsA = np.vstack([gsA, [[x['q']['w'][n][l] for l in range(nL) for n in ATT]]])
                    ca = np.r_[ca, sum(numel[n] * b for n in ATT for b in x['q']['w'][n]) / tot]
                else:
                    im[mkey(x)] = len(SM); SM.append([x, float('nan'), float('nan')])
                    gsM = np.vstack([gsM, [[x['q']['w'][n][l] for l in range(nL) for n in MLP]]])
                    cm = np.r_[cm, sum(numel[n] * b for n in MLP for b in x['q']['w'][n]) / tot]
            # cost cells of the HVI grid: NO hand-set resolution (user 2026-10-15: "remove heuristics or use automatic ways") --
            # every round the grid has as many cells as the measured front has points (nodes per cost axis = ceil(N_front^(1/d))
            # + 1, at quantiles of the eps product's costs), so the quadrature refines as the front grows
            GRID = {}
            def set_grid(nper):
                if D4:
                    gx_ = [np.unique(np.quantile(c_, np.linspace(0, 1, nper))) for c_ in (ca, cm, ck)]
                    cA = np.minimum(np.searchsorted(gx_[0], ca, 'left'), len(gx_[0]) - 1); cM = np.minimum(np.searchsorted(gx_[1], cm, 'left'), len(gx_[1]) - 1)
                    GRID.update(gx=gx_, cK=np.minimum(np.searchsorted(gx_[2], ck, 'left'), len(gx_[2]) - 1),
                                cellAM=torch.as_tensor(cA[:, None] * len(gx_[1]) + cM[None, :], device=dev), ncell_k=len(gx_[0]) * len(gx_[1]))
                else:
                    wq = np.quantile((ca[:, None] + cm[None, :]).ravel()[::97], np.linspace(0, 1, nper))
                    gx_ = [np.unique(wq), np.unique(np.quantile(ck, np.linspace(0, 1, nper)))]
                    GRID.update(gx=gx_, cK=np.minimum(np.searchsorted(gx_[1], ck, 'left'), len(gx_[1]) - 1),
                                cellAM=torch.as_tensor(np.minimum(np.searchsorted(gx_[0], ca[:, None] + cm[None, :], 'left'), len(gx_[0]) - 1), device=dev),
                                ncell_k=len(gx_[0]))
            EXACT = getattr(a, 'hvi_pool', 'exact') == 'exact' and getattr(a, 'hvi_select', 'hvi') in ('moo', 'cov', 'hb')   # HVI keeps its cells (quadrature)
            def exact_front(Dm, ym):
                """2026-10-15 (user: "why do we use cells? we don't need them, as in the 1st stage"): the EXACT predicted new
                Pareto front of the whole eps-set product -- every UNMEASURED triple that no other triple (measured: its value,
                unmeasured: its posterior mean) with no larger cost on every axis beats. One dominance sweep, nothing cut or
                sampled: members are grouped by equal cost (dense ranks of attention / MLP cost, or of wbits in 3-D); per eff_kv
                group (ascending) the minimum over each cost cell, prefix minima along the cost axes (cummin) and a running
                minimum over eff_kv. A triple is dominated iff that prefix minimum at its own cost -- itself included -- is
                strictly below its own value. Returns (triples, posterior means)."""
                if D4:
                    _, gA = np.unique(np.round(ca, 9), return_inverse=True); _, gM = np.unique(np.round(cm, 9), return_inverse=True)
                    nA, nM = int(gA.max()) + 1, int(gM.max()) + 1; ncell = nA * nM
                    cell = torch.as_tensor(gA[:, None] * nM + gM[None, :], device=dev).reshape(-1)
                else:
                    _, gW = np.unique(np.round(ca[:, None] + cm[None, :], 9).ravel(), return_inverse=True)
                    ncell = int(gW.max()) + 1; cell = torch.as_tensor(gW, device=dev)
                _, gK = np.unique(np.round(ck, 9), return_inverse=True)
                meas_k = {}
                for t, v in zip(Dm, ym): meas_k.setdefault(int(t[2]), []).append((int(t[0]), int(t[1]), float(v)))
                def ztab(k):                                                 # posterior mean, measured entries -> measured value
                    Z = gp.table(k).reshape(-1)
                    if k in meas_k:
                        mk = torch.as_tensor([i * len(SM) + j for i, j, _ in meas_k[k]], device=dev)
                        Z[mk] = torch.as_tensor([v for _, _, v in meas_k[k]], device=dev, dtype=Z.dtype)
                    return Z
                if os.environ.get('GP_LOWRANK', '0') == '1': gp.prepare_tables()   # default off until tests/test_lowrank_table.py passes
                Rr = torch.full((ncell,), float('inf'), device=dev); out_t, out_m = [], []
                for g in range(int(gK.max()) + 1):
                    ks = np.flatnonzero(gK == g); cache = {}
                    if D4:
                        cm_ = torch.full((ncell,), float('inf'), device=dev)
                        for k in ks:
                            Z = ztab(int(k)); cm_.scatter_reduce_(0, cell, Z, reduce='amin')
                            if len(ks) <= 16: cache[int(k)] = Z
                        P = cm_.reshape(nA, nM).cummin(0)[0].cummin(1)[0].reshape(-1)
                        Rr = torch.minimum(Rr, P); thr = Rr[cell]
                    else:   # 2026-10-16: the sorted-pair variant was SLOWER (random 12M-element gathers, 88 s vs 51 s on an A6000) -> cells
                        cm_ = torch.full((ncell,), float('inf'), device=dev)
                        for k in ks:
                            Z = ztab(int(k)); cm_.scatter_reduce_(0, cell, Z, reduce='amin')
                            if len(ks) <= 16: cache[int(k)] = Z
                        Rr = torch.minimum(Rr, cm_.cummin(0)[0]); thr = Rr[cell]
                    for k in ks:
                        Z = cache.get(int(k)); Z = ztab(int(k)) if Z is None else Z
                        ok = ~(thr < Z)
                        if int(k) in meas_k: ok[torch.as_tensor([i * len(SM) + j for i, j, _ in meas_k[int(k)]], device=dev)] = False
                        ix_ = torch.nonzero(ok).ravel()
                        if len(ix_):
                            out_t.append(torch.stack([ix_ // len(SM), ix_ % len(SM), torch.full_like(ix_, int(k))], 1)); out_m.append(Z[ix_])
                if not out_t: return np.zeros((0, 3), int), np.zeros(0)
                return torch.cat(out_t).cpu().numpy(), torch.cat(out_m).double().cpu().numpy()
            def full_pool(Dm):
                """the a.batch lowest-predicted UNMEASURED triples of every cost cell, over the whole eps-set product."""
                cellAM, ncell_k, cK = GRID['cellAM'], GRID['ncell_k'], GRID['cK']
                meas_k = {}
                for t in Dm: meas_k.setdefault(int(t[2]), []).append((int(t[0]), int(t[1])))
                keep_mu, keep_t = [], []
                for k in range(len(SK)):
                    P = gp.table(k)                                         # (|SA|, |SM|)
                    if k in meas_k:
                        am = torch.as_tensor(meas_k[k], device=dev); P[am[:, 0], am[:, 1]] = float('inf')
                    cell = cellAM + int(cK[k]) * ncell_k                    # global cell id per entry
                    flat_mu = P.reshape(-1); flat_c = cell.reshape(-1)
                    o = torch.argsort(flat_mu); oc = flat_c[o]
                    o2 = torch.argsort(oc, stable=True); oc2 = oc[o2]       # grouped by cell, ascending mu inside
                    first = torch.ones_like(oc2, dtype=torch.bool); first[1:] = oc2[1:] != oc2[:-1]
                    start = torch.cummax(torch.where(first, torch.arange(len(oc2), device=dev), torch.zeros_like(oc2)), 0)[0]
                    rank = torch.arange(len(oc2), device=dev) - start
                    sel = o[o2[rank < a.batch]]; sel = sel[torch.isfinite(flat_mu[sel])]
                    keep_mu.append(flat_mu[sel]); keep_t.append(torch.stack([sel // P.shape[1], sel % P.shape[1], torch.full_like(sel, k)], 1))
                    if len(keep_mu) >= 64 or k == len(SK) - 1:          # merge: again the a.batch best per cell
                        mu_ = torch.cat(keep_mu); tt_ = torch.cat(keep_t)
                        cc_ = cellAM[tt_[:, 0], tt_[:, 1]] + torch.as_tensor(cK, device=dev)[tt_[:, 2]] * ncell_k
                        o = torch.argsort(mu_); oc = cc_[o]; o2 = torch.argsort(oc, stable=True); oc2 = oc[o2]
                        first = torch.ones_like(oc2, dtype=torch.bool); first[1:] = oc2[1:] != oc2[:-1]
                        start = torch.cummax(torch.where(first, torch.arange(len(oc2), device=dev), torch.zeros_like(oc2)), 0)[0]
                        sel = o[o2[(torch.arange(len(oc2), device=dev) - start) < a.batch]]
                        keep_mu, keep_t = [mu_[sel]], [tt_[sel]]
                return torch.cat(keep_t).cpu().numpy()
        for r in range(start, a.rounds + 1):
            t0 = time.time()
            M_ = [(t[0], np.log(t[1])) for t in meas.values() if t[1] > 0]
            if GROW:   # weight parts of measured configs that are not members yet (resume / grown members) join their set
                for x, _ in M_:
                    if akey(x) not in ia: grow_add('a', x)
                    if mkey(x) not in im: grow_add('m', x)
            dec = [(ia[akey(x)], im[mkey(x)], ik[kkey(x)], v) for x, v in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
            Di = np.array([d[:3] for d in dec]); yv = np.array([d[3] for d in dec])
            if GROW:
                # 2026-11-01 (PROJECT.md section 6 item (62)): PER-LAYER PROFILE MOVES INSIDE STAGE 2. Stage 1 fixes each part's
                # per-layer profile under an FP16 background, and item (59) found the ranking of profiles flips in the deployed
                # config (9 / 9 Llama attention gaps); a product search over fixed members can never revise a profile. Each round
                # the attention and MLP sets GROW by a.batch members each: level switches (EvoPress, arXiv 2410.14649) of the
                # parts used by the measured non-dominated products -- one linear type, one layer one level up, another one level
                # down -> the member's cost is its parent's exactly, so every memory term of every product is unchanged. The GP
                # (genome kernel) scores them with everything else; nothing else in the round changes.
                # 2026-11-02 --grow_move step (PROJECT.md section 6, CHECK 11-02 18:xx): the stage-1 noise rule's top-end cut is real on
                # fresh documents (s1_xfit.py: NOT), so the higher-cost parts the joint objective prices must be made here; a
                # switch keeps the part's cost, a step moves it one level -- the 4-D front recomposes memory across parts.
                C3g = np.column_stack([ca[Di[:, 0]] + cm[Di[:, 1]], ck[Di[:, 2]]]); ndg = np.ones(len(Di), bool)
                for c0 in range(0, len(Di), 2000):
                    sl = slice(c0, c0 + 2000)
                    ndg[sl] = ~(np.all(C3g[None, :, :] <= C3g[sl, None, :], -1) & (yv[None, :] < yv[sl, None])).any(1)
                rgG = np.random.default_rng([a.seed, r]); n_new = {}
                for part, S_, kf, idx_, LN_ in (('a', SA, akey, ia, ATT), ('m', SM, mkey, im, MLP)):
                    par = np.unique(Di[ndg, 0 if part == 'a' else 1]); n_new[part] = 0
                    for _ in range(50 * a.batch):
                        if n_new[part] >= a.batch: break
                        p_ = S_[int(rgG.choice(par))][0]; n_ = LN_[int(rgG.integers(len(LN_)))]; b_ = p_['q']['w'][n_]
                        if STEPG:    # --grow_move step: one layer of one linear type one level up or down (a lattice neighbour)
                            l_ = int(rgG.integers(len(b_))); d_ = [s_ for s_ in (1, -1) if W_LO <= b_[l_] + s_ <= W_HI]
                            y_ = copy.deepcopy(p_); y_['q']['w'][n_][l_] += d_[int(rgG.integers(len(d_)))]
                        else:
                            up = [l for l, v in enumerate(b_) if v < W_HI]; dn = [l for l, v in enumerate(b_) if v > W_LO]
                            if not up or not dn: continue
                            i_, j_ = up[int(rgG.integers(len(up)))], dn[int(rgG.integers(len(dn)))]
                            if i_ == j_: continue
                            y_ = copy.deepcopy(p_); y_['q']['w'][n_][i_] += 1; y_['q']['w'][n_][j_] -= 1
                        if kf(y_) in idx_: continue
                        grow_add(part, y_); n_new[part] += 1
                th_ = gp.th; gp = _BlockSEGP(unitW(gsA), unitW(gsM), unit(gsK1), dev); gp.th = th_
                print(f'[grow] round {r}: +{n_new["a"]} attention / +{n_new["m"]} MLP members from {int(ndg.sum())} front products '
                      f'-> sets {len(SA)} x {len(SM)} x {len(SK)}', flush=True)
            if SEGP:
                gp.fit(Di, yv); f = None
                tie = float(torch.exp(gp.th[4]))     # the resolution: the GP's own observation-noise sd (marginal likelihood) --
                                                     # gains below it are not resolvable; replaces the hand-set 1% tie
                if getattr(a, 'hvi_margin', 'none') == 'none':
                    tie = 0.0    # 2026-10-15 (user: "we didn't use such things in the 1st stage"): as stage 1 -- the predicted front
                                 # with NO eligibility margin and NO stop rule; the run uses its fixed budget (--rounds x --batch)
            else:
                Xtr = gtrip(Di[:, 0], Di[:, 1], Di[:, 2]); lb_, ub_ = Xtr.min(0), np.maximum(Xtr.max(0), Xtr.min(0) + 1e-9)
                f = RBF(kernel='cubic', tail='linear' if len(Xtr) > Xtr.shape[1] else 'constant', lb=lb_, ub=ub_, device=dev,
                        predict_mem_budget=2 * 1024 ** 3)
                f.fit(Xtr, yv)
            # candidates (dry run 2026-10-15: random eps triples far from every measured genome made the RBF extrapolate --
            # 17.7M "improvers", hypervolume 7.6e24 -- so generation stays where the RBF interpolates):
            #   one-part swaps of the measured 3-D non-dominated products (loss, wbits, eff_kv) into every eps member of that part
            #   + random triples of eps members that each already occur in a measured product, as many as the swaps
            Cd = costs(Di[:, 0], Di[:, 1], Di[:, 2]); C3d = np.column_stack([ca[Di[:, 0]] + cm[Di[:, 1]], ck[Di[:, 2]]]); nd = np.ones(len(Di), bool)
            for c0 in range(0, len(Di), 2000):
                sl = slice(c0, c0 + 2000)
                nd[sl] = ~(np.all(C3d[None, :, :] <= C3d[sl, None, :], -1) & (yv[None, :] < yv[sl, None])).any(1)
            N_ = Di[nd]; parts = []
            if not SEGP:
                for q, S_ in enumerate((SA, SM, SK)):
                    X_ = np.repeat(N_, len(S_), 0); X_[:, q] = np.tile(np.arange(len(S_)), len(N_)); parts.append(X_)
                nsz = sum(len(x_) for x_ in parts); uq = [np.unique(Di[:, q]) for q in range(3)]
                parts.append(np.column_stack([prng.choice(uq[q], nsz) for q in range(3)]))
            if SEGP and not EXACT:
                set_grid(int(np.ceil(nd.sum() ** (1.0 / (3 if D4 else 2)))) + 1)
            if SEGP and EXACT:
                tf0 = time.time(); G_, muE = exact_front(Di, yv)
                print(f'[moo] round {r}: GP fit {tf0 - t0:.1f}s, exact front {time.time() - tf0:.1f}s (KV rank '
                      f'{getattr(gp, "lr_rank", "exact")} of {len(SK)})', flush=True)
            elif SEGP:   # EXACT: every member of the fixed eps-set product is scored; per cost cell only the a.batch lowest
                # predictions can ever be picked (inside one cell the HVI value only falls with the prediction), so the pool
                # = the a.batch best unmeasured triples of every cell -- streamed over the KV members, nothing sampled
                G_ = full_pool(Di)
            else:
                G_ = np.concatenate(parts)
            if not (SEGP and EXACT):
              tk_, ui = np.unique(tkey(G_[:, 0], G_[:, 1], G_[:, 2]), return_index=True); G_ = G_[ui]
              G_ = G_[~np.isin(tkey(G_[:, 0], G_[:, 1], G_[:, 2]), tkey(Di[:, 0], Di[:, 1], Di[:, 2]))]          # unmeasured only
            # staircase R on a quantile grid of the candidates' costs (16 nodes per cost axis: quadrature only)
            Cg = costs(G_[:, 0], G_[:, 1], G_[:, 2]); nax = Cg.shape[1]
            if SEGP and EXACT:                    # the exact front needs no HVI quadrature: its members ARE the eligible set
                mu = muE; t1 = time.time(); R = AR = None
            else:
              gr = GRID['gx'] if SEGP else [np.unique(np.quantile(Cg[:, q], np.linspace(0, 1, 17 if D4 else 65))) for q in range(nax)]   # SEGP: the
              # same fixed cells the full pool was cut by, so 'the a.batch best of a cell' is exact for the HVI value
              ar = [np.diff(np.r_[g_, g_[-1]]) for g_ in gr]; AR = ar[0]
              for q in range(1, nax): AR = np.multiply.outer(AR, ar[q])
              AR = AR / AR.sum(); R = np.full(AR.shape, np.inf)
              ix = [np.searchsorted(gr[q], Cd[:, q], 'left') for q in range(nax)]; okm = np.all([ix[q] < len(gr[q]) for q in range(nax)], 0)
              np.minimum.at(R, tuple(ix[q][okm] for q in range(nax)), yv[okm])
              for q in range(nax): R = np.minimum.accumulate(R, q)
              R = np.where(np.isfinite(R), R, yv.max())
              ci = [np.minimum(np.searchsorted(gr[q], Cg[:, q], 'left'), len(gr[q]) - 1) for q in range(nax)]
              # predict only where it can matter: candidates whose own cell's staircase is above the best possible prediction
              own = R[tuple(ci)]; mu = np.empty(len(G_))
              for c0 in range(0, len(G_), 200000):
                  sl = slice(c0, c0 + 200000)
                  mu[sl] = gp.mu(G_[sl]) if SEGP else np.asarray(f.predict(gtrip(G_[sl, 0], G_[sl, 1], G_[sl, 2]))).ravel()
              t1 = time.time()
            if getattr(a, 'hvi_select', 'hvi') in ('moo', 'cov', 'hb'):
                # ---- 2026-10-15 SELECTION = COVERAGE ONLY (user: "in the selection phase we should only consider coverage",
                # "MOO over each axis' std gaps and the covering radius", "Chebyshev might be good"). Quality enters ONCE, through
                # eligibility: the PREDICTED NEW PARETO FRONT -- candidates whose prediction beats every archive point that is no
                # costlier on every axis by more than the resolution (the GP's noise sd), and that no other such candidate is
                # predicted to dominate. Among them, NSGA-II over 50-config subsets (stage 1's GA operators) minimises
                #   f_q  std of the gaps along each cost axis q (raw units, both ends of the eps-product range included;
                #        attention / MLP / eff_kv in 4-D, wbits / eff_kv in 3-D) -- stage 1's SubsetProblem criterion per axis
                #   f_r  covering radius: the largest distance from an eligible candidate to its nearest archive-front or picked
                #        point, on RANK (quantile) axes (length-free, outlier-robust)
                # and the subset is the finalist with the smallest WORST normalised objective (Chebyshev to the ideal, objectives
                # min-max normalised over the finalists). No predicted gain, weights or counts. Empty eligible set -> stop.
                from pymoo.core.problem import Problem as _Prob
                from pymoo.optimize import minimize as _min
                from pymoo.algorithms.moo.nsga2 import NSGA2 as _NSGA2
                from utils.ga import MySampling as _MS, BinaryCrossover as _BC, MyMutation as _MM
                Cgt = torch.as_tensor(Cg, device=dev); Cdt = torch.as_tensor(Cd, device=dev); yvt = torch.as_tensor(yv, device=dev)
                mut = torch.as_tensor(mu, device=dev); el = torch.ones(len(mu), dtype=torch.bool, device=dev) if EXACT else torch.zeros(len(mu), dtype=torch.bool, device=dev)
                for c0 in (range(0) if EXACT else range(0, len(mu), 4096)):   # exact front: eligibility already exact
                    pass
                for c0 in (range(0) if EXACT else range(0, len(mu), 4096)):   # beats every no-costlier archive point by > the resolution
                    sl = slice(c0, c0 + 4096)
                    dom = (Cdt[None, :, :] <= Cgt[sl, None, :]).all(-1) & (yvt[None, :] <= mut[sl, None] + tie)
                    el[sl] = ~dom.any(1)
                E = torch.nonzero(el).ravel(); CE, mE = Cgt[E], mut[E]; keep = torch.ones(len(E), dtype=torch.bool, device=dev)
                for c0 in (range(0) if EXACT else range(0, len(E), 4096)):    # ... and no other eligible candidate is predicted to dominate it
                    sl = slice(c0, c0 + 4096)
                    keep[sl] = ~((CE[None, :, :] <= CE[sl, None, :]).all(-1) & (mE[None, :] < mE[sl, None])).any(1)
                E = E[keep].cpu().numpy()
                if len(E) == 0:
                    picks = []
                elif len(E) <= a.batch:
                    picks = [int(i_) for i_ in E]
                else:
                    ndA = np.ones(len(Di), bool)
                    for c0 in range(0, len(Di), 2000):
                        sl = slice(c0, c0 + 2000); ndA[sl] = ~(np.all(Cd[None, :, :] <= Cd[sl, None, :], -1) & (yv[None, :] < yv[sl, None])).any(1)
                    Araw, Eraw = Cd[ndA], Cg[E]; lo_r, hi_r = np.minimum(Araw.min(0), Eraw.min(0)), np.maximum(Araw.max(0), Eraw.max(0))
                    # covering radius in LOG-cost space (2026-10-15, user: "why does axis scaling need?"): a log difference is a
                    # relative change, so rescaling any cost axis leaves every distance unchanged -- no normalisation choice at all
                    # (the per-axis gap-std objectives are scale-free already: rescaling an axis rescales only its own objective)
                    Ar, Er = torch.as_tensor(np.log(Araw), device=dev), torch.as_tensor(np.log(Eraw), device=dev)
                    dA = torch.cat([torch.cdist(Er[c0:c0 + 65536], Ar).min(1)[0] for c0 in range(0, len(Er), 65536)])   # chunked: |E| can be large
                    # 2026-10-15 (GPU dry run: the exact 3-D front held 1.3e5 candidates and the |E|-long binary mask took 40 min
                    # per round): the SAME subset problem with each solution stored as its K member indices (sorted) -- stage 1's
                    # operators in index form: crossover keeps the parents' common members and fills from their symmetric
                    # difference (utils.ga.BinaryCrossover), mutation swaps one member for one non-member (MyMutation); the whole
                    # population is evaluated at once on the GPU. Objectives unchanged: per-axis gap std (raw units, range ends
                    # included) + covering radius in log-cost space. Initial population: the greedy farthest-point subset
                    # (2-approximation of the covering radius) + random K-subsets; NSGA-II to pymoo's convergence criterion.
                    from pymoo.core.crossover import Crossover as _Cx
                    from pymoo.core.mutation import Mutation as _Mu
                    from pymoo.termination.default import DefaultMultiObjectiveTermination
                    HB = getattr(a, 'hvi_select', 'hvi') == 'hb'
                    K = a.batch // 2 if HB else a.batch; NE = len(E); srng = np.random.default_rng(int(a.seed) + r)
                    Ef = Er.float(); dAf = dA.float()
                    rawA = torch.as_tensor(Araw, device=dev); rawE = torch.as_tensor(Eraw, device=dev)
                    lo_t, hi_t = torch.as_tensor(lo_r, device=dev), torch.as_tensor(hi_r, device=dev)
                    pc = max(1, int(2e8 // (NE * K)))                 # individuals per covering-radius chunk (GPU memory)
                    def evalF(X):
                        Xt = torch.as_tensor(np.asarray(X, np.int64), device=dev); P_ = len(Xt)
                        Bq = torch.cat([rawA[None].expand(P_, -1, -1), rawE[Xt], lo_t[None, None].expand(P_, 1, -1),
                                        hi_t[None, None].expand(P_, 1, -1)], 1)
                        g = torch.diff(torch.sort(Bq, 1)[0], dim=1).std(1, unbiased=False)              # (P, nax), as np.std
                        cr = torch.empty(P_, device=dev)
                        for c0 in range(0, P_, pc):
                            sel = Xt[c0:c0 + pc]
                            d_ = torch.cdist(Efr, Ef[sel.reshape(-1)]).reshape(NEr, len(sel), K).min(2)[0]
                            cr[c0:c0 + pc] = torch.minimum(dAfr[:, None], d_).max(0)[0]
                        return torch.cat([g.float(), cr[:, None]], 1).double().cpu().numpy()
                    class _CovI(_Prob):
                        def __init__(s_): super().__init__(n_var=K, n_obj=nax + 1, xl=0, xu=NE - 1, vtype=int)
                        def _evaluate(s_, X, out, *ar, **kw): out['F'] = evalF(X)
                    class _CxI(_Cx):
                        def __init__(s_): super().__init__(2, 1)
                        def _do(s_, problem, X, **kw):
                            Y = np.empty((1, X.shape[1], K), np.int64)
                            for k_ in range(X.shape[1]):
                                p1, p2 = X[0, k_].astype(np.int64), X[1, k_].astype(np.int64); both = np.intersect1d(p1, p2); xo = np.setxor1d(p1, p2)
                                Y[0, k_] = np.sort(np.r_[both, srng.choice(xo, K - len(both), replace=False)])
                            return Y
                    class _MuI(_Mu):
                        def _do(s_, problem, X, **kw):
                            X = np.array(X, np.int64)
                            for i_ in range(len(X)):
                                c_ = int(srng.integers(NE))
                                while c_ in X[i_]: c_ = int(srng.integers(NE))
                                X[i_, int(srng.integers(K))] = c_; X[i_] = np.sort(X[i_])
                            return X
                    dg = dA.clone(); seed_ = []
                    for _ in range(K):
                        j_ = int(torch.argmax(dg)); seed_.append(j_); dg = torch.minimum(dg, torch.cdist(Er, Er[j_:j_ + 1])[:, 0]); dg[j_] = -1
                    # 2026-11-14 (user: "why does it take so long"): EXACT row pruning of the covering-radius objective. The greedy
                    # farthest-point subset is a 2-approximation also with the archive front as fixed centres (its K picks and the next
                    # farthest point are pairwise >= r_g apart and >= r_g from the archive), so every K-subset has covering radius
                    # >= r_g / 2 and a candidate with dA < r_g / 2 can never be the argmax of min(dA, d): dropping those rows leaves
                    # every objective value of the GA unchanged and only cuts its cost (float32 margin 1e-4)
                    rowk = dAf >= 0.5 * float(dg.max()) * (1 - 1e-4); Efr, dAfr = Ef[rowk], dAf[rowk]; NEr = int(rowk.sum())
                    pc = max(1, int(2e8 // (NEr * K)))
                    if getattr(a, 'hvi_select', 'hvi') == 'cov':
                      # 2026-10-15 (user: "just use covering-radius farthest sampling"): the selection IS the greedy farthest-point
                      # subset -- each pick is the predicted-front candidate farthest (log-cost space) from the archive front and
                      # the picks so far, i.e. it shrinks the covering radius of the predicted front most. No GA, no gap-std
                      # objectives, no finalist rule, no constants (subset benchmark: the GA never improved this radius)
                      picks = [int(E[j_]) for j_ in seed_]
                      print(f'[cov] round {r}: {NE} predicted-front candidates, covering radius {float(dA.max()):.4f} -> {float(dg[dg >= 0].max()) if (dg >= 0).any() else 0.0:.4f}', flush=True)
                    else:
                      X0 = np.array([np.sort(seed_)] + [np.sort(srng.choice(NE, K, replace=False)) for _ in range(99)], np.int64)
                      # 60 generations, as stage 1's subset GA (2026-10-15): pymoo's default convergence test stopped at ~57
                      # generations on every instance anyway (its 0.5% objective-movement tolerance; synthetic test idx_subset_test.py:
                      # the gap stds keep falling slowly, the covering radius never moves below the greedy seed's)
                      res_ = _min(_CovI(), _NSGA2(pop_size=100, sampling=X0, crossover=_CxI(), mutation=_MuI(), eliminate_duplicates=True),
                                  ('n_gen', 60), seed=int(a.seed) + r, verbose=False)
                      Xs = np.atleast_2d(np.asarray(res_.X, np.int64)); Fs = np.atleast_2d(res_.F); ngen_ = res_.algorithm.n_gen
                      # RANK Chebyshev (user 2026-10-15): rank the finalists on every coverage objective, take the one whose WORST
                      # rank is smallest (ties: smallest rank sum) -- scale-free, no normalisation choice
                      Rk = np.argsort(np.argsort(Fs, 0), 0); key = Rk.max(1) * (len(Fs) * Fs.shape[1] + 1) + Rk.sum(1)
                      picks = [int(i_) for i_ in E[Xs[int(np.argmin(key))]]]
                      print(f'[moo] round {r}: {NE} predicted-front candidates ({NEr} covering-radius rows after exact pruning), {len(Fs)} finalists after {ngen_} generations', flush=True)
                      if HB:
                          # 2026-10-18 (finding 280, user: "why run both searches? only 4-D"): ONE search, every batch half 4-D MOO
                          # (above, K = batch / 2) and half the 3-D farthest-point rule: the predicted 3-D front (wbits = attention
                          # + MLP, eff_kv) inside the 4-D one, farthest (log cost) from the archive's 3-D front and the picks so far
                          C3e = torch.stack([torch.as_tensor(Eraw[:, 0] + Eraw[:, 1], device=dev), torch.as_tensor(Eraw[:, 2], device=dev)], 1)
                          C3m = torch.as_tensor(C3d, device=dev); mE_ = mut[torch.as_tensor(E, device=dev)]; U3 = torch.cat([C3m, C3e]); yU3 = torch.cat([yvt, mE_])
                          # 3-D dominance by ONE sweep (the pairwise test was O(|E|^2): 160 s / round at 2.5M candidates): dense
                          # ranks of wbits and eff_kv; per eff_kv group (ascending) the min value per wbits rank, prefix minimum over
                          # wbits (cummin) and a running minimum over the groups; a point is dominated iff that prefix minimum at
                          # its own wbits -- itself included -- is strictly below its own value (as exact_front)
                          _, wr = torch.unique(torch.round(U3[:, 0] * 1e9), return_inverse=True); _, kr = torch.unique(torch.round(U3[:, 1] * 1e9), return_inverse=True)
                          nW = int(wr.max()) + 1; Rr3 = torch.full((nW,), float('inf'), device=dev, dtype=yU3.dtype); dom3 = torch.zeros(len(yU3), dtype=torch.bool, device=dev)
                          ok_ = torch.argsort(kr); kr_s = kr[ok_]; bnd = torch.nonzero(torch.diff(kr_s)).ravel() + 1
                          for g_ in torch.tensor_split(ok_, bnd.cpu()):
                              cm3 = torch.full((nW,), float('inf'), device=dev, dtype=yU3.dtype); cm3.scatter_reduce_(0, wr[g_], yU3[g_], reduce='amin')
                              Rr3 = torch.minimum(Rr3, cm3.cummin(0)[0]); dom3[g_] = Rr3[wr[g_]] < yU3[g_]
                          in3 = ~dom3[len(C3m):]
                          P3 = torch.nonzero(in3).ravel(); L3 = torch.log(C3e[P3]); LA3 = torch.log(torch.as_tensor(C3d[nd], device=dev))
                          ch = set(picks); Ep = {int(E[j_]): j_ for j_ in range(NE)}
                          LPk = torch.log(C3e[torch.as_tensor([Ep[p_] for p_ in picks], device=dev)]) if picks else LA3[:0]
                          d3 = torch.cdist(L3, torch.cat([LA3, LPk])).min(1)[0] if len(P3) else L3[:, 0]
                          n3 = 0
                          while len(picks) < a.batch and len(P3) and float(d3.max()) >= 0:
                              j_ = int(torch.argmax(d3)); c_ = int(E[int(P3[j_])]); d3 = torch.minimum(d3, torch.cdist(L3, L3[j_:j_ + 1])[:, 0]); d3[j_] = -1
                              if c_ not in ch: picks.append(c_); ch.add(c_); n3 += 1
                          print(f'[hb] round {r}: {len(P3)} predicted 3-D front candidates, {n3} picks by the 3-D farthest-point rule', flush=True)
                elig = E; okp = np.ones(len(mu), bool); hv = float('nan')
            # implausibility guard: a prediction below the best measured value by more than the measured range is extrapolation
            MOOSEL = getattr(a, 'hvi_select', 'hvi') in ('moo', 'cov', 'hb')
            if not MOOSEL:
              span = float(yv.max() - yv.min()); okp = np.isfinite(mu) & (True if SEGP else (mu > yv.min() - span))   # RBF only: drop
            # extrapolations; the GP reverts to its mean far from the data and needs no guard
              elig = np.flatnonzero(okp & (mu < own - tie))
              ORD = getattr(a, 'hvi_value', 'mag') == 'ordinal'          # PSI's ordinal value (second_search_new.py): area only
              def val(i_):
                  sl3 = tuple(slice(ci[q][i_], None) for q in range(nax))
                  if ORD: return float((AR[sl3] * (R[sl3] - tie - mu[i_] > 0)).sum())
                  return float((AR[sl3] * np.maximum(R[sl3] - tie - mu[i_], 0)).sum())
              # exact lazy greedy from UPPER BOUNDS (R is non-increasing towards larger costs, so (own - tie - mu) x the
              # area of the candidate's orthant bounds its value) -- no pass over every eligible candidate
              SAR = AR.copy()
              for q in range(nax): SAR = np.flip(np.cumsum(np.flip(SAR, q), q), q)
              ub = (1.0 if ORD else (own[elig] - tie - mu[elig])) * SAR[tuple(c_[elig] for c_ in ci)]
              hp = [(-float(u_), int(i_)) for u_, i_ in zip(ub, elig) if u_ > 0]; heapq.heapify(hp); picks = []
              while hp and len(picks) < a.batch:
                  nv, i_ = heapq.heappop(hp); v = val(i_)
                  if v <= 0: continue
                  if hp and v < -hp[0][0] - 1e-15: heapq.heappush(hp, (-v, i_)); continue
                  picks.append(i_); sl3 = tuple(slice(ci[q][i_], None) for q in range(nax)); R[sl3] = np.minimum(R[sl3], mu[i_])
              hv = float((AR * (yv.max() - R)).sum())
            t2 = time.time()
            if not picks:
                print(f'[hvi] round {r}: no candidate is predicted to improve the front by more than the resolution '
                      f'({100 * (np.exp(tie) - 1):.2f}%) -> STOP '
                      f'({len(meas)} measured)', flush=True)
                break
            batch = [arch(G_[i_, 0], G_[i_, 1], G_[i_, 2]) for i_ in picks]
            # 2026-10-17: the pool's local worker shares this GPU; the GP / exact-front caches (58 GB at n ~ 5k on Llama's 3,606 KV
            # members) left it < 1 GB -> OOM, 3 failed tries -> config dropped as nan. Return the cache before measuring.
            if 'torch' in sys.modules:
                import gc; gc.collect(); sys.modules['torch'].cuda.empty_cache()
            ys = ev.map(batch)
            for o_, y_ in zip(batch, ys):
                if y_ == y_: meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
            rows = [[ar_, y_, c[0], c[1]] for ar_, y_, c in meas.values()]
            st_ = dict(archive=rows, candidates=[], protocol=proto, iteration=r, elite_search=vars(a))
            write_round(a.out, r, st_)
            # 11-26 (user: 'why is hypervolume nan?'): the MOO / coverage branches never compute a predicted hypervolume (hv = nan
            # placeholder) and their eligible set is the whole exact predicted front (no tie, no implausibility guard), so the old
            # line printed 'nan', '0 implausible dropped' and 'N predicted to improve by > 0.00%' for every round. Print what those
            # branches do, plus the MEASURED front in the 3-D (weight bits, effective KV bits, ln y) space: its size and its exact
            # hypervolume in (log wbits, log eff_kv, ln y) w.r.t. the first round's worst point (exact 3-D HV is ~1 s; the 4-D one
            # timed out at 60 s on 3,000 points). Measured archive = before this round's batch.
            try:                                   # a logging line must never stop a search
                _C3 = np.log(C3d); _nd = np.ones(len(_C3), bool)
                for _c in range(0, len(_C3), 2000):
                    _s = slice(_c, _c + 2000); _nd[_s] = ~(np.all(_C3[None, :, :] <= _C3[_s, None, :], -1) & (yv[None, :] < yv[_s, None])).any(1)
                if not hasattr(a, '_hv_ref'): a._hv_ref = np.r_[_C3.max(0), yv.max()] + 1e-9
                from pymoo.indicators.hv import HV as _HVi
                _mhv = float(_HVi(ref_point=a._hv_ref)(np.c_[_C3[_nd], yv[_nd]]))
            except Exception as _e:
                _nd = np.zeros(1, bool); _mhv = float('nan'); print(f'[hvi] measured-front readout failed: {_e!r}', flush=True)
            sel_ = (f'{len(elig)} exact predicted-front members eligible (coverage selection: no predicted gain, no hypervolume)' if MOOSEL else
                    f'{int((~okp).sum())} implausible dropped, {len(elig)} predicted to improve by > {100 * (np.exp(tie) - 1):.2f}%; predicted front hypervolume {hv:.4f}')
            print(f'[hvi] round {r}: RBF on {len(Di)} products; {len(G_):.3g} candidates ({int(nd.sum())} front configs swapped); {sel_}; '
                  f'{len(picks)} picked; MEASURED front {int(_nd.sum())} configs, hypervolume {_mhv:.6g}; {len(meas)} measured '
                  f'({time.time() - t0:.0f}s = fit/predict {t1 - t0:.0f} + select {t2 - t1:.0f} + map {time.time() - t2:.0f})', flush=True)
        rows = [[ar_, y_, c[0], c[1]] for ar_, y_, c in meas.values()]
        write_round(a.out, 200, dict(archive=rows, candidates=[], protocol=proto, iteration=a.rounds, elite_search=vars(a), hvi_stop_round=r))          # the arms pipeline reads round 200
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'product bo3: hvi {len(meas)} measured, stopped at round {r}\nTotal time: done\n')
        return
    kern = None; strata = a.strata or 4
    for r in range(start, a.rounds + 1):
        t0 = time.time()
        M_ = [(t[0], np.log(t[1])) for t in meas.values() if t[1] > 0]
        Xall = np.array([gx(x) for x, _ in M_]); yall = np.array([v for _, v in M_])
        wbm = np.array([sum(numel[n] * b for n in LIN for b in x['q']['w'][n]) / tot for x, _ in M_])   # same wbits as ca + cm
        kvm = np.array([comp(x)[1] for x, _ in M_])
        memm = [memf(c, wbm, kvm) for c in coef]
        keep = np.zeros(len(yall), bool)                         # every config within 1% of some context's attainment curve
        for Mc in memm:
            o = np.argsort(Mc); run = np.minimum.accumulate(yall[o]); keep[o[yall[o] <= run + np.log(1.01)]] = True
        inc = np.flatnonzero(keep)
        if len(yall) > a.max_train:
            rest = np.flatnonzero(~keep); need = max(a.max_train - keep.sum(), 0)
            keep[np.random.default_rng(r).choice(rest, min(need, len(rest)), replace=False)] = True
        else: keep[:] = True
        mu_g, sd_g = Xall.mean(0), Xall.std(0) + 1e-9; Z = lambda X: (X - mu_g) / sd_g
        tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
        dec = [(ia[akey(x)], im[mkey(x)], ik[kkey(x)], v) for x, v in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
        dset = set(int(tkey(i, j, k)) for i, j, k, _ in dec)
        if a.acq == 'exact':
            # Pareto-algebra model on the members' stage-1 losses (finding 123: R2 0.99), refitted every round
            Di = np.array([d[:3] for d in dec]); yv = np.array([d[3] for d in dec])
            feat = lambda x, y_, z: np.column_stack([np.ones_like(x), x, y_, z, x * z, y_ * z, x * y_])
            beta = np.linalg.lstsq(feat(lA[Di[:, 0]], lM[Di[:, 1]], lK[Di[:, 2]]), yv, rcond=None)[0]
            res_sd = float(np.std(feat(lA[Di[:, 0]], lM[Di[:, 1]], lK[Di[:, 2]]) @ beta - yv)); t0b = time.time()
            gi, gj, gk = np.meshgrid(FA, FM, FK, indexing='ij'); gi, gj, gk = gi.ravel(), gj.ravel(), gk.ravel()
            pred = feat(lA[gi], lM[gj], lK[gk]) @ beta
            meas_ = np.isin(tkey(gi, gj, gk), np.array(sorted(dset), np.int64))
            boxes = []
            for c in coef:
                mc = memf(c, ca[gi] + cm[gj], ck[gk]); lv = np.linspace(np.percentile(mc, 1), np.percentile(mc, 99), 20)
                for B in lv:
                    bx = np.flatnonzero((np.abs(mc - B) <= 0.005 * B) & ~meas_)
                    boxes.append(bx[np.argsort(pred[bx])])
            pick, ptr, seen_ = [], [0] * len(boxes), set()
            while len(pick) < a.batch and any(ptr[b] < len(boxes[b]) for b in range(len(boxes))):
                for b in range(len(boxes)):
                    while ptr[b] < len(boxes[b]) and int(boxes[b][ptr[b]]) in seen_: ptr[b] += 1
                    if ptr[b] < len(boxes[b]) and len(pick) < a.batch:
                        x = int(boxes[b][ptr[b]]); seen_.add(x); pick.append(x); ptr[b] += 1
            I, J, K = gi, gj, gk; LI = []; tp = time.time()
            print(f'[bo3] exact round {r}: model on {len(dec)} decomposable configs, residual sd {res_sd:.4f} (log), '
                  f'beta {np.round(beta, 3).tolist()}, {len(gi):.3g} front triples ({tp - t0b:.0f}s)', flush=True)
            kern = kern or 'exact'
        if a.acq == 'ls':
            # local search (White et al. 2020; den Ottelander et al. 2021 for multi-objective): no surrogate. For each of
            # --batch random deployment targets (L, M): start from the best measured config that fits, swap ONE part for
            # a random member among the 20 closest in cost that keeps the target's memory, measure it.
            yv = np.array([d[3] for d in dec]); Di = np.array([d[:3] for d in dec]); pick_t, seen_ = [], set(dset)
            for L, M in targets(a.batch, rng, ca[Di[:, 0]] + cm[Di[:, 1]], ck[Di[:, 2]]):
                fit_ = np.flatnonzero(memL(L, ca[Di[:, 0]] + cm[Di[:, 1]], ck[Di[:, 2]]) <= M)
                if not len(fit_): continue
                i0, j0, k0 = Di[fit_[np.argmin(yv[fit_])]]
                for _try in range(20):
                    part = int(rng.integers(3)); cost = (ca, cm, ck)[part]; cur = (i0, j0, k0)[part]
                    near = np.argsort(np.abs(cost - cost[cur]))[1:21]; q = int(rng.choice(near))
                    tr = [i0, j0, k0]; tr[part] = q
                    if memL(L, ca[tr[0]] + cm[tr[1]], ck[tr[2]]) > M: continue
                    t_ = int(tkey(*tr))
                    if t_ in seen_: continue
                    seen_.add(t_); pick_t.append(tr); break
            I, J, K = (np.array([t[d] for t in pick_t], int) for d in range(3)); pick = list(range(len(pick_t))); LI = []; tp = time.time()
            kern = kern or 'ls'
        if a.acq == 'rs':
            # 2026-10-13 (user: "again BO? why?"): RANDOM SEARCH control (Li & Talwalkar 2019) -- the same random (L, M)
            # deployment targets as rand, but a uniformly random triple whose memory at L lies in [0.85 M, M] instead of the
            # GP's expected improvement. Same eps-sets, seed, batch and budget: whatever rand gains over this is the GP's.
            Dd_ = np.array([d[:3] for d in dec]); seen_ = set(dset); pick_t = []
            for L, M in targets(a.batch, rng, ca[Dd_[:, 0]] + cm[Dd_[:, 1]], ck[Dd_[:, 2]]):
                for _try in range(400):
                    i, j, k = int(rng.integers(len(SA))), int(rng.integers(len(SM))), int(rng.integers(len(SK)))
                    mm_ = memL(L, ca[i] + cm[j], ck[k])
                    if not (0.85 * M <= mm_ <= M): continue
                    t_ = int(tkey(i, j, k))
                    if t_ in seen_: continue
                    seen_.add(t_); pick_t.append((i, j, k)); break
            I, J, K = (np.array([t[d] for t in pick_t], int) for d in range(3)); pick = list(range(len(pick_t))); LI = []; tp = time.time()
            kern = kern or 'rs'
        if a.acq in ('exact', 'ls', 'rs'): pass
        elif kern is None:
            base = ConstantKernel(1.0) * Matern(length_scale=1.0, nu=2.5) + WhiteKernel(1e-3)
            kern = base.clone_with_theta(theta0) if theta0 is not None else base
            gp = GaussianProcessRegressor(kern, normalize_y=True, n_restarts_optimizer=0 if theta0 is not None else 2, random_state=r)
        else:
            gp = GaussianProcessRegressor(kern, normalize_y=True, optimizer='fmin_l_bfgs_b' if r % 5 == 0 else None)
        if a.acq not in ('exact', 'ls', 'rs'):
            gp.fit(Z(Xall[keep]), yall[keep]); kern = gp.kernel_
        if a.acq == 'nsga':
            # the stage-1 algorithm (search.py _next) on the product genes: NSGA-II on the surrogate, then SubsetProblem
            from pymoo.optimize import minimize as _min
            from pymoo.core.problem import Problem as _Prob
            from pymoo.algorithms.moo.nsga2 import NSGA2 as _NSGA2
            from pymoo.algorithms.soo.nonconvex.ga import GA as _GA
            from pymoo.operators.crossover.binx import BinomialCrossover as _BX
            from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting as _NDS
            from utils.ga import IntMutation as _IM, MySampling as _MS, BinaryCrossover as _BC, MyMutation as _MM
            from search import SubsetProblem as _SP
            class _P(_Prob):
                def __init__(s_):
                    super().__init__(n_var=3, n_obj=3, xl=np.zeros(3, int), xu=np.array([len(SA) - 1, len(SM) - 1, len(SK) - 1]), vtype=int)
                def _evaluate(s_, X, out, *ar, **kw):
                    X = np.asarray(X).round().astype(int)
                    out['F'] = np.column_stack([gp.predict(Z(gtrip(X[:, 0], X[:, 1], X[:, 2]))), ca[X[:, 0]] + cm[X[:, 1]], ck[X[:, 2]]])
            Fd = np.array([[d[3], ca[d[0]] + cm[d[1]], ck[d[2]]] for d in dec]); nd_ = _NDS().do(Fd, only_non_dominated_front=True)
            X0 = np.array([d[:3] for d in dec])[nd_]
            if len(X0) > 200: X0 = X0[rng.choice(len(X0), 200, replace=False)]
            if len(X0) < 200: X0 = np.r_[X0, np.column_stack([rng.integers(len(SA), size=200 - len(X0)), rng.integers(len(SM), size=200 - len(X0)), rng.integers(len(SK), size=200 - len(X0))])]
            res_ = _min(_P(), _NSGA2(pop_size=200, sampling=X0, crossover=_BX(prob=0.9, n_offsprings=1), mutation=_IM(prob=0.1),
                                     eliminate_duplicates=True), termination=('n_gen', 20), verbose=False)
            Xp = np.asarray(res_.pop.get('X')).round().astype(int); Fp = np.asarray(res_.pop.get('F'))
            new_ = ~np.isin(tkey(Xp[:, 0], Xp[:, 1], Xp[:, 2]), np.array(sorted(dset), np.int64))
            Xp, Fp = Xp[new_], Fp[new_]
            _, u_ = np.unique(tkey(Xp[:, 0], Xp[:, 1], Xp[:, 2]), return_index=True); Xp, Fp = Xp[u_], Fp[u_]
            if len(Xp) > a.batch:
                sub = _min(_SP(Fp[:, 1:], Fd[nd_, 1:], a.batch, 2), _GA(pop_size=100, sampling=_MS(), crossover=_BC(), mutation=_MM(),
                           eliminate_duplicates=True), ('n_gen', 60), verbose=False)
                Xp = Xp[np.asarray(sub.X, bool)]
            I, J, K = Xp[:, 0], Xp[:, 1], Xp[:, 2]; pick = list(range(len(Xp))); LI = []; tp = time.time()
        if a.acq in ('ei', 'comp', 'rand', 'bound', 'swap'):
            # candidates: random triples + one-part swaps of the near-curve configs that decompose into set members
            I = rng.integers(len(SA), size=a.n_rand); J = rng.integers(len(SM), size=a.n_rand); K = rng.integers(len(SK), size=a.n_rand)
            LI, LJ, LK = [], [], []
            for t in inc:
                x = M_[t][0]; i, j, k = ia.get(akey(x)), im.get(mkey(x)), ik.get(kkey(x))
                if i is None or j is None or k is None: continue
                for part, n_ in ((0, len(SA)), (1, len(SM)), (2, len(SK))):
                    cost = (ca, cm, ck)[part]; c0 = cost[(i, j, k)[part]]
                    near = np.flatnonzero(np.abs(cost - c0) <= (0.05 if part < 2 else 0.1))   # same bits, other allocation
                    for q in rng.choice(near, min(a.n_local, len(near)), replace=False):
                        tr = [i, j, k]; tr[part] = int(q); LI.append(tr[0]); LJ.append(tr[1]); LK.append(tr[2])
            if a.acq == 'swap':
                # 2026-10-13 (EvoPress, Sieberling et al. ICML 2025: mutations that keep the budget): move W memory between
                # attention and MLP at a constant total -- the trade finding 240 found the RULER gain in -- for every
                # near-curve config; shift d in wbits units (attention = 13-19% of the weights: 0.01-0.2 ~ 0.05-1 attention bit)
                for t in inc:
                    x = M_[t][0]; i, j, k = ia.get(akey(x)), im.get(mkey(x)), ik.get(kkey(x))
                    if i is None or j is None or k is None: continue
                    for _ in range(a.n_local):
                        d = float(rng.choice([-1, 1]) * rng.uniform(0.01, 0.2))
                        i2 = np.flatnonzero(np.abs(ca - (ca[i] + d)) <= 0.004); j2 = np.flatnonzero(np.abs(cm - (cm[j] - d)) <= 0.004)
                        if len(i2) and len(j2): LI.append(int(rng.choice(i2))); LJ.append(int(rng.choice(j2))); LK.append(k)
            if len(LI) > a.n_rand:                                   # cap the local share (it grows with the curve)
                sel = rng.choice(len(LI), a.n_rand, replace=False); LI, LJ, LK = (list(np.array(v)[sel]) for v in (LI, LJ, LK))
            I = np.r_[I, LI].astype(int); J = np.r_[J, LJ].astype(int); K = np.r_[K, LK].astype(int)
            tkey = lambda i, j, k: np.asarray(i, np.int64) * len(SM) * len(SK) + np.asarray(j, np.int64) * len(SK) + np.asarray(k, np.int64)
            tk = tkey(I, J, K); tk, u = np.unique(tk, return_index=True); I, J, K = I[u], J[u], K[u]
            dk = [tkey(ia[akey(x)], im[mkey(x)], ik[kkey(x)]) for x, _ in M_ if akey(x) in ia and mkey(x) in im and kkey(x) in ik]
            nd = ~np.isin(tk, np.array(dk, np.int64)); I, J, K = I[nd], J[nd], K[nd]   # measured triples are not candidates
            if a.acq == 'bound':
                # 2026-10-13: monotone co-design bounds (Alharbi, Dahleh, Zardini 2026 "compositional online learning for
                # multi-objective co-design"; Haubelt & Teich 2003 Pareto-front arithmetics). The joint objective rises with
                # each part's stage-1 loss (finding 123: R2 0.99) and memory is additive, so a candidate P is no better than
                # any measured R whose three parts are all at least as good: LB(P) = max such y_R (minus a 2% tolerance for
                # interactions and noise). P is ADMISSIBLE only if LB(P) beats the best measured objective at P's (W cost,
                # KV cost) or cheaper -- a length-free test (memory at every context is monotone in both costs). Candidates
                # that cannot improve the front for any (L, M) are dropped before EI; the admissible share is the stop signal.
                Dd = np.array([d[:3] for d in dec]); yd = np.array([d[3] for d in dec]); tol = np.log(1.02)
                la_, lm_, lk_ = lA[Dd[:, 0]], lM[Dd[:, 1]], lK[Dd[:, 2]]; cw_, ck_ = ca[Dd[:, 0]] + cm[Dd[:, 1]], ck[Dd[:, 2]]
                LB = np.full(len(I), -np.inf); AT = np.full(len(I), np.inf)
                for c0 in range(0, len(I), 1000):
                    sl = slice(c0, c0 + 1000)
                    dom = (la_[None] <= lA[I[sl]][:, None]) & (lm_[None] <= lM[J[sl]][:, None]) & (lk_[None] <= lK[K[sl]][:, None])
                    LB[sl] = np.where(dom, yd[None], -np.inf).max(1)
                    chp = (cw_[None] <= (ca[I[sl]] + cm[J[sl]])[:, None] + 1e-12) & (ck_[None] <= ck[K[sl]][:, None] + 1e-12)
                    AT[sl] = np.where(chp, yd[None], np.inf).min(1)
                adm = LB - tol < AT
                print(f'[bo3] bound round {r}: {adm.sum()} / {len(adm)} candidates admissible ({100 * adm.mean():.1f}%), '
                      f'LB known for {np.isfinite(LB).mean() * 100:.0f}%', flush=True)
                I, J, K = I[adm], J[adm], K[adm]
            mu = np.empty(len(I)); sd = np.empty(len(I))
            for c0 in range(0, len(I), 20000):
                sl = slice(c0, c0 + 20000); mu[sl], sd[sl] = gp.predict(Z(gtrip(I[sl], J[sl], K[sl])), return_std=True)
            wbc = ca[I] + cm[J]; kvc = ck[K]; memc = [memf(c, wbc, kvc) for c in coef]
            muP = gp.predict(Z(Xall)); tp = time.time()
            groups = []          # per (context, stratum): candidate subset (stratum members, best --ei_pool by LCB), levels, incumbent
            if a.acq == 'comp':
                # length-free (attention-W cost, MLP-W cost, KV cost) space: incumbent at every corner of a 6 x 6 x 10 lattice =
                # best predicted objective among measured configs with all three costs <= the corner; a candidate improves
                # the corners that dominate its costs. Every memory budget at every context is a union of such corners.
                LIN_ = ATT + MLP
                cam = np.array([sum(numel[n] * b for n in ATT for b in x['q']['w'][n]) / tot for x, _ in M_])
                cmm = np.array([sum(numel[n] * b for n in MLP for b in x['q']['w'][n]) / tot for x, _ in M_])
                Cm_ = np.column_stack([cam, cmm, kvm]); Cc = np.column_stack([ca[I], cm[J], ck[K]])
                lv = [np.linspace(np.percentile(Cc[:, d], 1), np.percentile(Cc[:, d], 99), n_) for d, n_ in ((0, 6), (1, 6), (2, 10))]
                Cor = np.array(np.meshgrid(*lv, indexing='ij')).reshape(3, -1).T
                Dm = np.all(Cm_[:, None, :] <= Cor[None] + 1e-9, -1); V0 = np.where(Dm, muP[:, None], np.inf).min(0)
                V0 = np.where(np.isfinite(V0), V0, muP.max())
                wq = np.quantile(Cc[:, 0] + Cc[:, 1], [0.25, 0.5, 0.75]); kq = np.quantile(Cc[:, 2], [1 / 3, 2 / 3])
                gc = np.searchsorted(wq, Cc[:, 0] + Cc[:, 1]) * 3 + np.searchsorted(kq, Cc[:, 2])
                gk = np.searchsorted(wq, Cor[:, 0] + Cor[:, 1]) * 3 + np.searchsorted(kq, Cor[:, 2])
                for g in range(12):
                    cs = np.flatnonzero(gc == g); cs = cs[np.argsort(mu[cs] - 2 * sd[cs])[:a.ei_pool]]
                    sel_ = np.flatnonzero(gk == g)
                    if len(sel_): groups.append([cs, Cor[sel_], V0[sel_], Cc])
            if a.acq in ('rand', 'bound', 'swap'):   # bound / swap (2026-10-13): length-free like rand (user: arbitrary L and M)
                # random deployment targets (Golovin & Zhang 2020: random scalarizations converge to the whole front):
                # each of --batch targets (L, M) is one attainment point; EI of min objective s.t. memory_L <= M
                wbm_ = wbm; kvm_ = kvm
                for L, M in targets(a.batch, rng, np.r_[wbc, wbm_], np.r_[kvc, kvm_]):
                    Mc = memL(L, wbc, kvc); Mm_ = memL(L, wbm_, kvm_)
                    V = muP[Mm_ <= M].min() if (Mm_ <= M).any() else muP.max()
                    cs = np.flatnonzero((Mc <= M) & (Mc >= 0.85 * M)); cs = cs[np.argsort(mu[cs] - 2 * sd[cs])[:a.ei_pool]]
                    groups.append([cs, np.array([M]), np.array([V]), Mc])
            for Mc, Mm_ in (zip(memc, memm) if a.acq == 'ei' else []):
                ed = np.linspace(np.percentile(Mm_, 1), np.percentile(Mm_, 99), strata + 1)
                for s_ in range(strata):
                    L = np.linspace(ed[s_], ed[s_ + 1], 60); Dm = Mm_[:, None] <= L[None] + 1e-9
                    V = np.where(Dm, muP[:, None], np.inf).min(0); V = np.where(np.isfinite(V), V, muP.max())
                    cs = np.flatnonzero((Mc >= ed[s_]) & (Mc < ed[s_ + 1]))
                    cs = cs[np.argsort(mu[cs] - 2 * sd[cs])[:a.ei_pool]]
                    groups.append([cs, L, V, Mc])
            pick, k_ = [], 0
            while len(pick) < a.batch and k_ < a.batch * 4 * len(groups):
                cs, L, V, Mc = groups[k_ % len(groups)]; k_ += 1
                if not len(cs): continue
                D = (np.all(Mc[cs][:, None, :] <= L[None] + 1e-9, -1) if a.acq == 'comp' else Mc[cs][:, None] <= L[None] + 1e-9)
                z = (V[None] - mu[cs][:, None]) / sd[cs][:, None]
                ei = (((V[None] - mu[cs][:, None]) * norm.cdf(z) + sd[cs][:, None] * norm.pdf(z)) * D).sum(1)
                ei[np.isin(cs, pick)] = -1; x_ = int(np.argmax(ei))
                if ei[x_] <= 1e-12: continue
                x = int(cs[x_]); pick.append(x)
                for g_ in groups:                                                                     # kriging believer
                    dom = np.all(g_[3][x] <= g_[1] + 1e-9, -1) if a.acq == 'comp' else g_[3][x] <= g_[1] + 1e-9
                    g_[2] = np.where(dom, np.minimum(g_[2], mu[x]), g_[2])
        batch = [arch(I[x], J[x], K[x]) for x in pick]; t1 = time.time()
        ys = ev.map(batch) if hasattr(ev, 'map') else [float(list(ev.eval(acc, o_, 'loss', loss_func=proto['loss_func'], stride=proto['stride'],
                 prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0]) for o_ in batch]
        for o_, y_ in zip(batch, ys):
            if y_ == y_: meas[json.dumps(o_, sort_keys=True)] = (o_, float(y_), comp(o_))
        rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
        write_round(a.out, r, dict(archive=rows, candidates=[], protocol=proto, iteration=r, elite_search=vars(a), gp_theta=list(kern.theta) if hasattr(kern, 'theta') else []))
        print(f'[bo3] round {r}: GP on {keep.sum()} configs ({kern}), {len(I)} candidates ({len(LI)} local), measured {len(pick)} '
              f'({time.time() - t0:.0f}s = fit+predict {tp - t0:.0f} + select {t1 - tp:.0f} + eval {time.time() - t1:.0f})', flush=True)
    open(os.path.join(a.out, 'results.txt'), 'w').write(f'product bo3: {len(meas)} measured\nTotal time: done\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seed_stats', nargs='+', required=True)
    p.add_argument('--rounds', type=int, default=6); p.add_argument('--n_off', type=int, default=40)
    p.add_argument('--n_bins', type=int, default=10); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--per_round', type=int, default=0,
                   help='>0: CURIOSITY allocation -- this many measurements per round, cells drawn with '
                        'probability ~ (improvements+1)/(trials+2) of that cell so far (0 = one per cell)')
    p.add_argument('--sampler', choices=['elites', 'ehvi', 'sweep', 'rescore', 'bo3'], default='elites',
                   help='ehvi = product BO, sweep = split sweep, rescore = re-measure the seed configs under --objective')
    p.add_argument('--objective', default='',
                   help='a metric_specs task name (e.g. recall_nll_pp512_s16_sl16384) replacing the seed archive\'s '
                        'protocol; seeds measured under another protocol must first be re-measured (--sampler rescore)')
    p.add_argument('--loss_func', default='', help='11-26: swap ONLY the loss of the seed protocol (same documents / window / cache), e.g. rjsd')
    p.add_argument('--value', default='', choices=['', 'cpf'], help='11-30: search value other than the protocol loss; cpf = code position fidelity (utils/cpf_metric.py), pool workers only')
    p.add_argument('--sweep_budgets', type=float, nargs='+', default=[], help='sweep: budgets (GiB at 16K)')
    p.add_argument('--sweep_per_box', type=int, default=48, help='sweep: wbits bins (= measurements) per budget box')
    p.add_argument('--sweep_box', type=float, default=0.005, help='sweep: relative half-width of a budget box')
    p.add_argument('--w_stats', default=''); p.add_argument('--kv_stats', default='')
    p.add_argument('--attn_stats', default='', help='bo3: attention-W group eps-set (re-scored stage-1 archive)')
    p.add_argument('--mlp_stats', default='', help='bo3: MLP-W group eps-set')
    p.add_argument('--n_rand', type=int, default=40000, help='bo3: random triples scored per round')
    p.add_argument('--n_local', type=int, default=20, help='bo3: one-part swaps per near-curve config and part per round')
    p.add_argument('--grow_parts', action='store_true', help='bo3 + segp (2026-11-01, PROJECT.md item (62)): every round the attention and '
                   'MLP sets grow by --batch level-switch members each (one layer +1 level, another -1, same linear type: cost-preserving) '
                   'of the parts in the measured non-dominated products -- per-layer profiles revisable inside stage 2')
    p.add_argument('--grow_move', choices=['switch', 'step'], default='switch', help='--grow_parts move: switch = the level switch above '
                   '(the part keeps its cost; default), step = one layer of one linear type one level up or down (the part\'s cost moves '
                   'one level; 2026-11-02, the stage-1 sets end below the top of the cost range)')
    p.add_argument('--hvi_margin', choices=['none', 'noise'], default='none', help='hvi/moo eligibility margin: none = as stage 1 (predicted '
                   'front, fixed budget; default), noise = beat the archive by the GP noise sd and stop when nothing does')
    p.add_argument('--hvi_pool', choices=['exact', 'cell'], default='exact', help='segp candidates: exact = the exact predicted new '
                   'Pareto front of the whole eps product (dominance sweep, no cells; 2026-10-15); cell = the a.batch best per cost cell (old)')
    p.add_argument('--hvi_select', choices=['hvi', 'moo', 'cov', 'hb'], default='hvi', help='hvi branch selection: hvi = greedy hypervolume improvement; '
                   'moo = coverage only -- NSGA-II over subsets of the predicted new Pareto front (per-axis gap std + covering radius), '
                   'Chebyshev finalist (finding 261)')
    p.add_argument('--hvi_value', choices=['mag', 'ordinal'], default='mag', help='hvi value of a candidate: mag = hypervolume improvement '
                   '(area x gain), ordinal = PSI (second_search_new.py): the area of budget cells it would win, gain ignored')
    p.add_argument('--hvi_model', choices=['segp', 'rbf'], default='rbf', help='hvi predictor: segp = block-factorised SE GP on the genome, '
                   'EXACT scoring of the whole eps-set product (finding 260); rbf = cubic RBF on a generated subset (the first hvi arms)')
    p.add_argument('--hvi_space', choices=['4d', '3d'], default='4d', help='hvi: cost space of the hypervolume -- 4d = (attention bits, '
                   'MLP bits, eff_kv) (finding 258, default), 3d = (wbits, eff_kv)')
    p.add_argument('--ts3_pool', choices=['eps', 'front'], default='eps', help='ts3 candidates: eps = the eps-set product (fronts + one-part '
                   'swaps of the measured front into every eps member + random eps triples; finding 257, default), front = the fronts only')
    p.add_argument('--ts3_budget', choices=['alt', 'box'], default='alt', help='ts3: budget shape per pick -- alt = box caps and deployment '
                   'lines alternating (finding 254, default), box = box caps only (the ts3 / ts3_ent runs of 2026-10-13)')
    p.add_argument('--acq', choices=['ei', 'nsga', 'exact', 'comp', 'rand', 'ls', 'bound', 'swap', 'rs', 'ccr', 'evo', 'ts3', 'hvi'], default='ei',
                   help='bo3 candidate selection (2026-10-12 3-arm comparison, same eps-sets / seed / batch / pool): ei = GP '
                        'attainment EI per (context, stratum) [the BO]; nsga = the STAGE-1 algorithm on the product '
                        'representation (NSGA-II pop 200 x 20 generations on the same GP mean over genes (attention, MLP, KV '
                        'member), binomial crossover 0.9 = part exchange, IntMutation 0.1, then search.py SubsetProblem picks '
                        '--batch spread over (wbits, eff_kvbits)); exact = Pareto-algebra model: OLS of log objective on the '
                        'three members\' stage-1 log losses + pairwise products, enumerated EXACTLY over the product of the '
                        'three stage-1 Pareto fronts, best unmeasured triple per (context, 20 memory levels) box; comp = the '
                        'same GP and candidates as ei, but EI of the attainment SURFACE in the length-free (attention-W cost, '
                        'MLP-W cost, KV cost) space (6 x 6 x 10 corner lattice, 12 groups by W total x KV): every memory '
                        'budget at every context length at once (user 2026-10-12); rand = same GP, EI at --batch RANDOM '
                        'deployment targets (L log-uniform over the --ctx span, memory uniform) per round (random '
                        'scalarizations, Golovin & Zhang 2020); ls = local search without surrogate: one-part swaps of the '
                        'best fitting config at random targets (White et al. 2020); bound = rand + certified pruning of candidates that '
                        'cannot improve the (objective, W cost, KV cost) front under monotone composition (2026-10-13); '
                        'swap = rand + budget-preserving attention <-> MLP candidates (EvoPress-style); both use the rand '
                        '(random (L, M) target) acquisition: no fixed lengths; rs = random search control: same targets, uniform '
                        'random triple in the memory window, no surrogate; ccr = compose-correct-race: candidates of every (L, M) '
                        'composed from the stage-1 fronts, raced over documents (successive halving), no GP')
    p.add_argument('--ei_pool', type=int, default=3000, help='bo3: per (context, stratum), EI is computed on the best this-many '
                   'candidates by lower confidence bound (the EI loop over all candidates took ~15 min per round at round 100)')
    p.add_argument('--eps_rel', type=float, default=0.05, help='ehvi: stage-1 eps-band (relative)')
    p.add_argument('--per_bin', type=int, default=12, help='ehvi: best stage-1 members kept per bits bin')
    p.add_argument('--ctx', type=int, nargs='+', default=[4096, 16384, 65536], help='ehvi: context lengths of the memory axes')
    p.add_argument('--axes', choices=['memory', 'plane'], default='memory',
                   help='ehvi: memory = (loss, memory@ctx) attainment summed over --ctx; plane = 3-objective (loss, wbits, '
                        'eff_kvbits) hypervolume on a 0.0625 x 0.125 lattice of the W/KV plane (no cost weighting)')
    p.add_argument('--strata', type=int, default=0,
                   help='ehvi memory axes: >0 = STRATIFIED batch -- each context\'s memory range is cut into this many '
                        'equal strata and every batch takes an equal share from each (context, stratum), by EI summed '
                        'over that stratum only (summed EHVI piles up at the flat high-memory end, finding 150)')
    p.add_argument('--batch', type=int, default=50, help='ehvi: measurements per round')
    p.add_argument('--workers', type=int, default=0, help='ehvi: >0 = evaluate each batch on this many GPUs (utils/awq_pool)')
    p.add_argument('--gp_maxiter', type=int, default=100, help='ehvi: L-BFGS iteration cap of every GP hyperparameter fit')
    p.add_argument('--gp_theta', type=float, nargs='*', default=[],
                   help='ehvi --resume: kernel hyperparameters (constant, 4 length scales, noise; NOT log) when the newest '
                        'iter file predates gp_theta -- read them off the last round line of the log')
    p.add_argument('--max_bundle', type=int, default=2,
                   help='pool: archs per dispatched bundle (a W build is ~2 s vs a ~30 s eval -> small bundles balance GPUs)')
    p.add_argument('--resume', action='store_true', help='ehvi: continue from the newest iter_<r>.stats in --out')
    p.add_argument('--max_train', type=int, default=3000,
                   help='ehvi: GP training cap -- every product on an attainment curve is kept, the rest subsampled')
    p.add_argument('--out', required=True); p.add_argument('--awq_table', required=True)
    p.add_argument('--route_fisher', default='', help='head-gate Fisher json (tests/far_read.py fisher): the search value is the Fisher-weighted routing divergence (PROJECT.md 11-09 06:19)')
    p.add_argument('--price_adj', default='', help='2026-11-22 calibrated-price value J_r = J + sum_m (r_g - 1) d_m(b_m): json from tests/analysis/jr_g1p.py (utils/price_adj.py); seed values, resumed archive and every new measurement are J_r')
    p.add_argument('--model_path', default='/SSD/huggingface/meta-llama')
    p.add_argument('--model_name', default='Llama-3.1-8B-Instruct')
    p.add_argument('--config', default='config/llama.json')
    a = p.parse_args()
    rng = np.random.default_rng(a.seed)
    import torch  # noqa: F401
    from accelerate import Accelerator
    from evaluator import LlamaEvaluator
    from model.kv_rotation import enable_kv_rotation, self_test
    from predictor.rbf import RBF
    from utils.func import get_net_info, process_dtype
    config = json.load(open(a.config))[a.model_name]
    gs = {'w': 128, 'k': 128, 'v': 128}
    comp = lambda ar: (lambda ni: (ni['wbits'], ni['eff_kvbits']))(get_net_info(ar, config, gs))
    meas = {}
    proto = None
    for sp in a.seed_stats:
        s, U = load(sp); proto = proto or s['protocol']
        for e in U: meas[json.dumps(e[0], sort_keys=True)] = (e[0], float(e[1]), comp(e[0]))
    print(f'[elite] seed: {len(meas)} measured configs', flush=True)
    PADJ = None
    if a.price_adj:                                              # 2026-11-22: J_r (PROJECT.md 'CALIBRATED-PRICE SEARCH')
        from utils.price_adj import PriceAdj
        PADJ = PriceAdj(a.price_adj)
        _VALUE_ADJ[0] = a.price_adj
        meas = {k_: (o_, y_ + PADJ(o_), c_) for k_, (o_, y_, c_) in meas.items()}
        neg = sum(v[1] <= 0 for v in meas.values())
        print(f'[elite] price_adj {a.price_adj}: seed values are J_r; non-positive J_r {neg} / {len(meas)}', flush=True)
        if neg: raise SystemExit('[elite] J_r <= 0 on seed configs: the log-value surrogate cannot take it -- abort')
    if a.objective:                                              # 2026-09-30 (finding 166): swap the search objective
        from utils.metric_specs import task_knobs
        kn = task_knobs(a.objective, require={'metric': 'loss', 'use_key_token': False}, context='elite_search --objective')
        same = proto.get('metric_task') == a.objective
        proto = dict(proto, metric_task=a.objective, dataset=kn['dataset'], n_sample=kn['n_sample'], seqlen=kn['seqlen'],
                     min_seqlen=kn['min_seqlen'], loss_func=kn['loss_func'], stride=kn['stride'],
                     prefill_prompt=kn['prefill_prompt'], last_tokens=kn['last_tokens'], score=kn['score'])
        if kn['data_seed'] != a.seed:
            raise SystemExit(f'[elite] --objective {a.objective} pins data_seed {kn["data_seed"]}: run with --seed {kn["data_seed"]}')
        if not same and a.sampler != 'rescore':
            raise SystemExit(f'[elite] the seed archive was measured under another protocol; re-measure it first '
                             f'(--sampler rescore --objective {a.objective}) and seed from that output')
    if a.value and proto.get('value', '') != a.value:          # 11-30: other search value (PROJECT.md CPF); seeds must be re-measured
        if a.sampler != 'rescore': raise SystemExit(f'[elite] seeds were measured under value {proto.get("value", "") or "loss"}: rescore them first (--sampler rescore --value {a.value})')
        proto = dict(proto, value=a.value); print(f'[elite] value -> {a.value}', flush=True)
    if proto.get('value') and a.workers <= 0: raise SystemExit('[elite] --value runs on the pool workers only (--workers >= 1)')
    if a.loss_func and proto.get('loss_func') != a.loss_func:    # 11-26: same protocol, other loss (PROJECT.md, first-order reading)
        if a.sampler != 'rescore': raise SystemExit(f'[elite] seeds were measured under {proto.get("loss_func")}: rescore them under {a.loss_func} first (--sampler rescore --loss_func {a.loss_func})')
        proto = dict(proto, loss_func=a.loss_func)
        print(f'[elite] loss_func -> {a.loss_func}', flush=True)
    C = np.array([m[2] for m in meas.values()])
    gw = np.linspace(C[:, 0].min(), C[:, 0].max() + 1e-9, a.n_bins + 1)
    gk = np.linspace(C[:, 1].min(), C[:, 1].max() + 1e-9, a.n_bins + 1)
    cell = lambda c: (int(np.clip(np.searchsorted(gw, c[0], 'right') - 1, 0, a.n_bins - 1)),
                      int(np.clip(np.searchsorted(gk, c[1], 'right') - 1, 0, a.n_bins - 1)))
    lin = list(next(iter(meas.values()))[0]['q']['w'].keys())
    nl = len(next(iter(meas.values()))[0]['q']['w'][lin[0]]); L = len(next(iter(meas.values()))[0]['q']['k'])

    def elites():
        E = {}
        for key, (ar, y, c) in meas.items():
            k = cell(c)
            if k not in E or y < E[k][1]: E[k] = (ar, y, c)
        return E

    def mutate(ar, E, ck):
        ar = copy.deepcopy(ar); r = rng.random()
        if r < 0.35:                                             # W level-switch (same linear type)
            k = lin[rng.integers(len(lin))]; bits = ar['q']['w'][k]
            dn = [l for l in range(nl) if bits[l] > 2]; up = [l for l in range(nl) if bits[l] < 4]
            if dn and up:
                i, j = rng.choice(dn), rng.choice(up)
                if i != j: bits[i] -= 1; bits[j] += 1
        elif r < 0.65:                                           # KV level-switch (same kind)
            t = ('k', 'v')[rng.integers(2)]; field = rng.integers(2)   # 0 = bits/gs, 1 = pruning
            if field == 0:
                idx = [KV_BITS_GS.index(tuple(x)) for x in ar['q'][t]]
                dn = [l for l in range(L) if idx[l] > 0]; up = [l for l in range(L) if idx[l] < len(KV_BITS_GS) - 1]
                if dn and up:
                    i, j = rng.choice(dn), rng.choice(up)
                    if i != j:
                        ar['q'][t][i] = list(KV_BITS_GS[idx[i] - 1]); ar['q'][t][j] = list(KV_BITS_GS[idx[j] + 1])
            else:
                idx = [PRUNE.index(x) for x in ar['p'][t]]
                dn = [l for l in range(L) if idx[l] > 0]; up = [l for l in range(L) if idx[l] < len(PRUNE) - 1]
                if dn and up:
                    i, j = rng.choice(dn), rng.choice(up)
                    if i != j: ar['p'][t][i] = PRUNE[idx[i] - 1]; ar['p'][t][j] = PRUNE[idx[j] + 1]
        elif r < 0.85:                                           # drift: one module one step
            if rng.random() < 0.5:
                k = lin[rng.integers(len(lin))]; l = rng.integers(nl)
                ar['q']['w'][k][l] = int(np.clip(ar['q']['w'][k][l] + rng.choice([-1, 1]), 2, 4))
            else:
                t = ('k', 'v')[rng.integers(2)]; l = rng.integers(L)
                i = KV_BITS_GS.index(tuple(ar['q'][t][l])); i = int(np.clip(i + rng.choice([-1, 1]), 0, len(KV_BITS_GS) - 1))
                ar['q'][t][l] = list(KV_BITS_GS[i])
        else:                                                    # cross: W of this elite + KV of a neighbour's
            nb = [k for k in E if abs(k[0] - ck[0]) <= 1 and abs(k[1] - ck[1]) <= 1 and k != ck]
            if nb:
                o = E[nb[rng.integers(len(nb))]][0]
                ar['q']['k'] = copy.deepcopy(o['q']['k']); ar['q']['v'] = copy.deepcopy(o['q']['v']); ar['p'] = copy.deepcopy(o['p'])
        return ar

    def run_elites(EVAL):
        # 11-26: the MAP-Elites genome search as a function of the batch evaluator (single GPU: ev.eval; pool: pool.map)
        stats = {}                                                   # cell -> [trials, improvements]
        hist = []                                                    # per round: {cell: elite loss}
        for r in range(1, a.rounds + 1):
            t0 = time.time(); E = elites()
            X = np.array([genome(m[0]) for m in meas.values()]); y = np.log([m[1] for m in meas.values()])
            ub = np.array([2] * (len(lin) * nl) + ([len(KV_BITS_GS) - 1] * L + [len(PRUNE) - 1] * L) * 2, float)
            # a linear tail needs n > genome dim (353 for Llama); a small seed (e.g. the 229-pair composition set)
            # falls back to a constant tail until the archive is large enough
            f = RBF(kernel='cubic', tail='linear' if len(X) > X.shape[1] else 'constant', lb=np.zeros_like(ub), ub=ub); f.fit(X, y)
            batch, improved, src = [], 0, []
            if a.per_round:
                ks = list(E); w = np.array([(stats.get(k, [0, 0])[1] + 1) / (stats.get(k, [0, 0])[0] + 2) for k in ks])
                pick = rng.choice(len(ks), size=a.per_round, replace=True, p=w / w.sum())
                plan = {}
                for i in pick: plan[ks[i]] = plan.get(ks[i], 0) + 1
            else:
                plan = {k: 1 for k in E}
            for ck, (ar, yb, c) in E.items():
                if ck not in plan: continue
                offs = {}
                for _ in range(a.n_off):
                    o = mutate(ar, E, ck); key = json.dumps(o, sort_keys=True)
                    if key not in meas and key not in offs: offs[key] = o
                if not offs: continue
                O = list(offs.values()); pr = np.asarray(f.predict(np.array([genome(o) for o in O]))).ravel()
                for t in np.argsort(pr)[:plan[ck]]:
                    batch.append(O[int(t)]); src.append(ck)
            ys = EVAL(batch) if batch else []
            for o, ck0, yv in zip(batch, src, ys):
                if not (yv == yv): continue                         # nan = failed measurement (pool retries exhausted)
                yv = float(yv); c = comp(o)
                k = cell(c); st = stats.setdefault(ck0, [0, 0]); st[0] += 1
                if k in E and yv < E[k][1]: improved += 1; st[1] += 1
                meas[json.dumps(o, sort_keys=True)] = (o, yv, c)
            rows = [[ar, y_, c[0], c[1]] for ar, y_, c in meas.values()]
            write_round(a.out, r, dict(archive=rows, candidates=[], protocol=proto, iteration=r, elite_search=vars(a)))
            print(f'[elite] round {r}: {len(E)} elite cells, measured {len(batch)}, improved an elite in {improved} '
                  f'({time.time() - t0:.0f}s)', flush=True)
            hist.append({k: v[1] for k, v in elites().items()})
        open(os.path.join(a.out, 'results.txt'), 'w').write(f'elite search: {len(meas)} measured\nTotal time: done\n')
    self_test(); enable_kv_rotation(parts='kv'); acc = Accelerator()
    if a.sampler in ('ehvi', 'sweep', 'rescore', 'bo3', 'elites') and a.workers > 0:                 # multi-GPU: the pool's workers own the models (11-26: + elites)
        os.environ['ACTQUANT_KV_ROTATE'] = 'kv'                # re-applied in every spawned worker (enable_from_env)
        from utils.awq_pool import AWQEvalPool
        os.makedirs(a.out, exist_ok=True)
        cfg = dict(seed=a.seed, config=a.config, model_name=a.model_name, model_path=a.model_path,
                   method={'w': ['awq_table'], 'kv': ['kivi', 'think']}, quant_model_paths=None,
                   seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=proto['n_sample'],
                   dataset=proto['dataset'], dtype='bfloat16', bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
                   group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
                   residual_length=proto['residual_length'], attn_sink=proto['attn_sink'], k_quant_scheme='channel',
                   v_quant_scheme='token', loss_func=proto['loss_func'], last_tokens=proto['last_tokens'],
                   stride=proto['stride'], prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'),
                   awq_table=a.awq_table, worker_log_dir=os.path.join(a.out, 'awq_logs'), doc_ids=proto.get('doc_ids'),
                   route_fisher=a.route_fisher or None, value=proto.get('value', ''))   # 2026-11-09: Fisher-weighted routing divergence as the value (utils/route_metric.py); 11-30 value=cpf
        import torch
        pool = AWQEvalPool([str(g) for g in range(min(a.workers, torch.cuda.device_count()))], cfg, recycle_after=64,
                           max_bundle=a.max_bundle, qdir=os.path.join(a.out, 'pool_q'))   # + helpers: awq_table.sh helper <out>/pool_q
        if PADJ is not None:                                     # every new measurement returns J_r
            class _P:
                def __init__(s_, p_): s_.p = p_
                def map(s_, batch): return [y_ + PADJ(o_) if y_ == y_ else y_ for o_, y_ in zip(batch, s_.p.map(batch))]
                def __getattr__(s_, k_): return getattr(s_.p, k_)
            pool_ = _P(pool)
        else:
            pool_ = pool
        try:
            if a.sampler == 'elites': return run_elites(pool_.map)   # 11-26: genome-level elite search on the pool (EvoPress-style baseline)
            return (product_bo3 if a.sampler == 'bo3' else product_ehvi)(a, pool_, None, meas, proto, config, gs, comp)
        finally:
            pool.close()
    ev = LlamaEvaluator(
        config, accelerator=acc, device_map={'': 0}, model_id=f'{a.model_path}/{a.model_name}',
        method={'w': ['awq_table'], 'kv': ['kivi', 'think']},
        seqlen=proto['seqlen'], min_seqlen=proto['min_seqlen'], n_sample=proto['n_sample'],
        datasets=[proto['dataset']], dtype=process_dtype('bfloat16'),
        bits={'w': [2, 3, 4], 'k': [2, 3, 4], 'v': [2, 3, 4]},
        group_size={'w': 128, 'k': [[32, 64, 128], [32, 64, 128], [128]], 'v': [[32, 64, 128], [32, 64, 128], [128]]},
        residual_length=proto['residual_length'], attn_sink=proto['attn_sink'],
        k_quant_scheme='channel', v_quant_scheme='token', loss_func=proto['loss_func'],
        last_tokens=proto['last_tokens'], awq_table=a.awq_table, route_fisher=a.route_fisher or None)
    os.makedirs(a.out, exist_ok=True)
    if a.sampler in ('ehvi', 'sweep', 'rescore', 'bo3'):
        return (product_bo3 if a.sampler == 'bo3' else product_ehvi)(a, ev, acc, meas, proto, config, gs, comp)
    return run_elites(lambda batch: [float(list(ev.eval(acc, o, 'loss', loss_func=proto['loss_func'], stride=proto['stride'], prefill_prompt=proto['prefill_prompt'], score=proto.get('score', 'last'))[0].values())[0]) for o in batch])


if __name__ == '__main__':
    main()
