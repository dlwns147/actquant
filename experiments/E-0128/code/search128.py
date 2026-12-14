"""E-0128 p1 search128: ONE multi-objective search over the joint KV x state encoding (enc128): DOE -> surrogate on f1 -> NSGA2 on (pred f1, f2, f3) ->
subset selection of n candidates for front coverage -> evaluate (inbox / cells of eval128 workers) -> refit.  The loop is search.py's (SearchThink):
 - surrogate: RBF cubic + linear tail (= predictor/rbf.py math, scipy RBFInterpolator) on sqrt(f1) [sqrty_rbf], and an sklearn ARD-Matern GP on sqrt(f1); the one with the better
   Kendall tau on held-out points is used each iteration (held-out = the points measured since the last fit, predicted BEFORE they were measured; 5-fold CV at iteration 0),
 - NSGA2 (pymoo) on 3 objectives, integer variables (SBX / PM + rounding),
 - SubsetProblem copied from /login2-data/leesangjun/SJ/actquant/search/search.py (class unchanged, not imported: search.py pulls in the whole model stack) with
   GA pop 100 x 60 generations selecting n of the NSGA2 candidates in the (f2, f3) comp space against the measured non-dominated set.
 f1 = last512 JSD (mean over traces) of the standard protocol; f2 = KV bytes / token; f3 = state bytes (enc128). Stop: 64 GPU-h total, or HV gain < 1 % over 3 iterations.
usage: python3 search128.py --root R [--n 12] [--doe-sobol 30] [--max-iter 40] [--gpu-h-cap 64] [--fake]   (R: results dir with inbox/, cells/, archive/; jobs file for GPU-h)"""
import argparse, json, os, sys, time, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enc128 as E
from scipy.interpolate import RBFInterpolator
from scipy.stats import kendalltau, qmc
from pymoo.core.problem import Problem
from pymoo.algorithms.moo.nsga2 import NSGA2
from pymoo.algorithms.soo.nonconvex.ga import GA
from pymoo.operators.crossover.sbx import SBX
from pymoo.operators.mutation.pm import PM
from pymoo.operators.repair.rounding import RoundingRepair
from pymoo.operators.sampling.rnd import IntegerRandomSampling
from pymoo.core.sampling import Sampling
from pymoo.core.crossover import Crossover
from pymoo.core.mutation import Mutation
from pymoo.optimize import minimize
from pymoo.indicators.hv import Hypervolume
from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting

LO, HI = E.bounds()
F1_REF = 0.05                                                   # HV reference for f1 (log10 scale below); points above are outside the HV


def fobj(x): return E.f2(x), E.f3(x)


# ---- SubsetProblem: verbatim from search.py (class SubsetProblem), MySampling / BinaryCrossover / MyMutation: the usual exact-K binary operators ----
class SubsetProblem(Problem):
    def __init__(self, candidates, archive, K, n_obj, endpoints=None):
        super().__init__(n_var=len(candidates), n_obj=1, n_constr=1, xl=0, xu=1, type_var=bool)
        self.archive = archive; self.candidates = candidates; self.n_max = K; self.endpoints = endpoints

    def _evaluate(self, x, out, *args, **kwargs):
        f = np.full((x.shape[0], 1), np.nan); g = np.full((x.shape[0], 1), np.nan)
        for i, _x in enumerate(x):
            base = np.concatenate((self.archive, self.candidates[_x]), axis=0)
            tmp = np.sort(base, axis=0); f[i, 0] = np.std(np.diff(tmp, axis=0))
            g[i, 0] = (self.n_max - np.sum(_x)) ** 2
        out["F"] = f; out["G"] = g


class MySampling(Sampling):
    def _do(self, problem, n_samples, **kwargs):
        X = np.full((n_samples, problem.n_var), False, dtype=bool)
        for k in range(n_samples):
            I = np.random.permutation(problem.n_var)[:problem.n_max]; X[k, I] = True
        return X


class BinaryCrossover(Crossover):
    def __init__(self): super().__init__(2, 2)

    def _do(self, problem, X, **kwargs):
        n_parents, n_matings, n_var = X.shape; _X = np.full((self.n_offsprings, n_matings, problem.n_var), False)
        for k in range(n_matings):
            p1, p2 = X[0, k], X[1, k]; both = np.logical_and(p1, p2); _X[0, k, both] = True; _X[1, k, both] = True
            I = np.where(np.logical_xor(p1, p2))[0]; S = I[np.random.permutation(len(I))][:int(len(I) / 2)]
            _X[0, k, S] = True; other = np.setdiff1d(I, S); _X[1, k, other] = True
        return _X


class MyMutation(Mutation):
    def _do(self, problem, X, **kwargs):
        for i in range(X.shape[0]):
            X[i, :] = X[i, :]; is_false = np.where(np.logical_not(X[i, :]))[0]; is_true = np.where(X[i, :])[0]
            if len(is_false) and len(is_true): X[i, np.random.choice(is_false)] = True; X[i, np.random.choice(is_true)] = False
        return X


# ---- surrogate ----
class Surrogate:
    def __init__(s, kind): s.kind = kind

    def fit(s, X, y):
        s.t = np.sqrt(np.maximum(y, 0)); s.mu = s.t.mean(); s.sd = s.t.std() + 1e-12; z = (s.t - s.mu) / s.sd
        U = s.u(X)
        if s.kind == 'rbf': s.m = RBFInterpolator(U, z, kernel='cubic', degree=1 if len(z) > E.NX + 1 else 0, smoothing=1e-6)   # linear tail needs > 112 points (rbf.py also offers the constant tail)
        else:
            from sklearn.gaussian_process import GaussianProcessRegressor as GPR
            from sklearn.gaussian_process.kernels import Matern, ConstantKernel as C, WhiteKernel
            k = C(1.0, (1e-2, 1e2)) * Matern(length_scale=np.full(U.shape[1], 3.0), length_scale_bounds=(0.3, 50), nu=2.5) + WhiteKernel(1e-3, (1e-6, 1e-1))
            s.m = GPR(k, normalize_y=False, n_restarts_optimizer=0, random_state=0).fit(U, z)
        return s

    def u(s, X): return (np.asarray(X, float) - LO) / (HI - LO)

    def predict(s, X):
        z = s.m(s.u(X)) if s.kind == 'rbf' else s.m.predict(s.u(X))
        return np.maximum(z * s.sd + s.mu, 0) ** 2


def score(pred, y):
    r2 = 1 - ((pred - y) ** 2).sum() / max(((y - y.mean()) ** 2).sum(), 1e-30); return float(r2), float(kendalltau(pred, y)[0])


def cv_scores(kind, X, y, folds=5, seed=0):
    idx = np.random.default_rng(seed).permutation(len(y)); P = np.zeros(len(y))
    for f in range(folds):
        te = idx[f::folds]; tr = np.setdiff1d(idx, te); P[te] = Surrogate(kind).fit(X[tr], y[tr]).predict(X[te])
    return score(P, y)


# ---- archive / front / hv ----
def front_idx(F): return NonDominatedSorting().do(F, only_non_dominated_front=True)


def hv_of(f1, f2, f3):
    P = np.stack([np.log10(np.maximum(f1, 1e-9)), f2 / 8704.0, f3 / float(E.FP32 + E.CONV)], 1)
    P = P[(f1 <= F1_REF)]
    if len(P) == 0: return 0.0
    lo = np.array([-9.0, 0.0, 0.0]); hi = np.array([np.log10(F1_REF), 1.01, 1.01])
    Z = (P - lo) / (hi - lo); Z = Z[(Z < 1).all(1)]
    return float(Hypervolume(ref_point=np.ones(3)).do(Z)) if len(Z) else 0.0


def doe(n_sobol, seed=0):
    X = []
    for lv in range(6):                                          # uniform state level x uniform KV level (18 corners / edges incl. all-fp32 state, all-2-bit)
        for kv in range(3): X.append(np.array([kv] * 16 + [lv] * 96))
    X += [np.array([0] * 16 + [5] * 96), np.array([2] * 16 + [0] * 96)] if False else []
    S = qmc.Sobol(E.NX, scramble=True, seed=seed).random(n_sobol)
    X += [np.minimum(np.floor(LO + s * (HI - LO + 1)).astype(int), HI) for s in S]
    seen, out = set(), []
    for x in X:
        if tuple(x) not in seen: seen.add(tuple(x)); out.append(x)
    return out


class Searcher:
    def __init__(s, a):
        s.a = a; R = a.root; s.R = R
        for d in ('inbox', 'cells', 'archive'): os.makedirs(f'{R}/{d}', exist_ok=True)
        s.pts = {}                                               # pid -> dict(x, f1, ...)
        if os.path.exists(f'{R}/points.jsonl'):
            for ln in open(f'{R}/points.jsonl'):
                d = json.loads(ln); s.pts[d['pid']] = d

    def save_pt(s, d):
        s.pts[d['pid']] = d
        with open(f'{s.R}/points.jsonl', 'a') as fh: fh.write(json.dumps(d) + '\n')

    def submit(s, X, it, kind):
        pids = []
        for i, x in enumerate(X):
            pid = f'i{it:02d}{kind[0]}{i:03d}'
            if os.path.exists(f'{s.R}/inbox/{pid}.json'): pids.append(pid); continue
            f2, f3 = fobj(x)
            d = dict(pid=pid, it=it, kind=kind, x=[int(v) for v in x], f2=f2, f3=f3, pending=True, t_submit=time.time())
            s.save_pt(d)
            json.dump(dict(id=pid, W=E.kv_widths(x), state_bits=E.state_bits(x, s.rank).tolist()), open(f'{s.R}/inbox/{pid}.json.tmp', 'w')); os.replace(f'{s.R}/inbox/{pid}.json.tmp', f'{s.R}/inbox/{pid}.json')
            pids.append(pid)
        return pids

    def wait(s, pids):
        t0 = time.time(); todo = set(pids)
        while todo:
            for pid in sorted(todo):
                f = f'{s.R}/cells/{pid}.json'
                if os.path.exists(f):
                    c = json.load(open(f)); d = dict(s.pts[pid]); d.update(f1=c['last512'], whole=c['whole'], pos8=c['pos8_16K'], sec=c['sec'], top1=c['top1_mean'], bad=(c['count_not_one'], c['token_mismatch'], c['preempted'], c['over_rows']), pending=False)
                    s.save_pt(d); todo.discard(pid)
                elif os.path.exists(f'{s.R}/cells/{pid}.err'):
                    d = dict(s.pts[pid]); d.update(pending=False, f1=None, bad=[1, 0, 0, 0], error=True); s.save_pt(d); todo.discard(pid)
            if todo:
                if os.path.exists(f'{s.R}/PAUSE_STOP'): raise SystemExit('stopped')
                time.sleep(20)

    def gpu_h(s):
        t = 0.0
        jf = s.a.jobs
        if jf and os.path.exists(jf):
            for ln in open(jf):
                try: d = json.loads(ln)
                except ValueError: continue
                if d.get('event') == 'end' and d.get('exp') == 'E-0128': t += (d['end'] - d['start']) / 3600
        return t

    def measured(s):
        P = [d for d in s.pts.values() if not d.get('pending') and d.get('f1') is not None and not any(d.get('bad', [0]))]
        P.sort(key=lambda d: d['pid']); return P

    def run(s):
        a = s.a; E.set_ring(a.res); s.rank = E.load_rank(a.calib)
        if not s.measured() and not any(d.get('pending') for d in s.pts.values()):
            s.wait(s.submit(doe(a.doe_sobol, a.seed), 0, 'doe'))
        else: s.wait([d['pid'] for d in s.pts.values() if d.get('pending')])
        hist = []; it = max(d['it'] for d in s.pts.values())
        prev = None
        while it < a.max_iter:
            P = s.measured(); X = np.array([d['x'] for d in P]); y = np.array([d['f1'] for d in P]); F2 = np.array([d['f2'] for d in P]); F3 = np.array([d['f3'] for d in P])
            # held-out check of the previous model on the points measured since
            fit = {}
            if prev is not None:
                new = [d for d in P if d['it'] == it and d['kind'] != 'doe']
                if len(new) >= 4:
                    Xn = np.array([d['x'] for d in new]); yn = np.array([d['f1'] for d in new])
                    fit['heldout_prev_model'] = dict(kind=prev.kind, n=len(new), r2_kendall=score(prev.predict(Xn), yn))
            cv = {k: cv_scores(k, X, y) for k in ('rbf', 'gp')} if len(y) >= 12 else {'rbf': (0, 0)}
            ok = [k for k in cv if cv[k][0] > -1] or ['gp' if 'gp' in cv else 'rbf']; kind = max(ok, key=lambda k: cv[k][1]); sur = Surrogate(kind).fit(X, y); prev = sur
            fit.update(cv_r2_kendall=cv, used=kind)
            hv = hv_of(y, F2, F3); hist.append(hv)
            fr = front_idx(np.stack([y, F2, F3], 1))
            json.dump(dict(iter=it, n_measured=len(P), gpu_h=s.gpu_h(), hv=hv, fit=fit, front=[dict(pid=P[i]['pid'], x=P[i]['x'], f1=P[i]['f1'], f2=P[i]['f2'], f3=P[i]['f3']) for i in fr],
                           points=[dict(pid=d['pid'], it=d['it'], kind=d['kind'], x=d['x'], f1=d['f1'], f2=d['f2'], f3=d['f3'], whole=d.get('whole'), pos8=d.get('pos8'), sec=d.get('sec')) for d in P]),
                      open(f'{s.R}/archive/iter_{it}.json', 'w'))
            print(f'[search128] iter {it} measured {len(P)} front {len(fr)} hv {hv:.5f} gpu_h {s.gpu_h():.2f} surrogate {kind} cv {cv} {fit.get("heldout_prev_model", "")}', flush=True)
            if s.gpu_h() >= a.gpu_h_cap: print('[search128] stop: GPU-h cap', flush=True); break
            if len(hist) > 3 and hist[-4] > 0 and hist[-1] / hist[-4] - 1 < 0.01: print('[search128] stop: HV gain < 1 % over 3 iterations', flush=True); break
            Xc = s.propose(sur, X, y, F2, F3); it += 1
            s.wait(s.submit(Xc, it, 'search'))
        open(f'{s.R}/inbox/STOP', 'w').write('done\n')

    def propose(s, sur, X, y, F2, F3):
        class Prob(Problem):
            def __init__(p): super().__init__(n_var=E.NX, n_obj=3, xl=LO, xu=HI, vtype=int)
            def _evaluate(p, xs, out, *args, **kw):
                xs = np.rint(xs).astype(int); out['F'] = np.stack([sur.predict(xs), [E.f2(x) for x in xs], [E.f3(x) for x in xs]], 1)
        rng = np.random.default_rng(len(y)); seed = X[np.argsort(y)[:min(40, len(y))]]
        init = np.concatenate([seed, rng.integers(LO, HI + 1, size=(a_pop - len(seed), E.NX))]) if (a_pop := s.a.pop) > len(seed) else seed
        alg = NSGA2(pop_size=a_pop, sampling=init.astype(float), crossover=SBX(prob=0.9, eta=15, vtype=float, repair=RoundingRepair()),
                    mutation=PM(prob=2.0 / E.NX, eta=20, vtype=float, repair=RoundingRepair()), eliminate_duplicates=True)
        res = minimize(Prob(), alg, ('n_gen', s.a.gens), seed=int(len(y)), verbose=False)
        C = np.rint(res.pop.get('X')).astype(int); seen = {tuple(x) for x in X.tolist()} | {tuple(d['x']) for d in s.pts.values()}
        keep = [i for i, x in enumerate(C) if tuple(x) not in seen]; C = C[keep]
        C = np.unique(C, axis=0)
        n = s.a.n
        if len(C) <= n: return list(C)
        comp = np.stack([[E.f2(x) for x in C], [E.f3(x) for x in C]], 1).astype(float)
        base = np.stack([F2, F3], 1).astype(float); nd = base[front_idx(np.stack([y, F2, F3], 1))]
        sc = np.array([E.FP32 + E.CONV, 1.0]); scale = np.maximum(np.abs(np.concatenate([comp, base])).max(0), 1.0)
        prob = SubsetProblem(comp / scale, nd / scale, n, 2)
        r = minimize(prob, GA(pop_size=100, sampling=MySampling(), crossover=BinaryCrossover(), mutation=MyMutation(), eliminate_duplicates=True), ('n_gen', 60), verbose=False, seed=1)
        sel = np.where(np.asarray(r.X).ravel() if np.ndim(r.X) == 1 else r.X[0])[0]
        return list(C[sel])


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True); p.add_argument('--n', type=int, default=12); p.add_argument('--doe-sobol', type=int, default=30); p.add_argument('--max-iter', type=int, default=40)
    p.add_argument('--gpu-h-cap', type=float, default=64); p.add_argument('--jobs', default=''); p.add_argument('--pop', type=int, default=200); p.add_argument('--gens', type=int, default=60)
    p.add_argument('--calib', default='results/calib128.npz'); p.add_argument('--res', default='code/reservation.json'); p.add_argument('--seed', type=int, default=0)
    p.add_argument('--fake', action='store_true')
    a = p.parse_args()
    if a.fake:
        import threading
        def fake_worker():
            E.set_ring(a.res); rk = E.load_rank(a.calib); w = np.random.default_rng(5).random(E.NX) * 1e-4 * (1 + np.arange(E.NX) % 7)
            while not os.path.exists(f'{a.root}/inbox/STOP'):
                for f in sorted(glob.glob(f'{a.root}/inbox/*.json')):
                    pid = os.path.basename(f)[:-5]
                    if os.path.exists(f'{a.root}/cells/{pid}.json'): continue
                    x = np.array(json.load(open(f'{a.root}/inbox/{pid}.json'))['x']) if 'x' in json.load(open(f)) else None
                    pts = [json.loads(l) for l in open(f'{a.root}/points.jsonl')]; x = np.array(next(d for d in pts if d['pid'] == pid)['x'])
                    f1 = float(((x - 2) ** 2 * w).sum() * 0.2 + 1e-4)
                    json.dump(dict(last512=f1, whole=f1, pos8_16K=f1, sec=1, top1_mean=0.99, count_not_one=0, token_mismatch=0, preempted=0, over_rows=0), open(f'{a.root}/cells/{pid}.json', 'w'))
                time.sleep(1)
        threading.Thread(target=fake_worker, daemon=True).start()
    Searcher(a).run()
