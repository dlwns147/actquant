"""E-0009 CPU sensitivity simulation on the sealed design matrices: runs the complete discovery + frozen hold-out + bootstrap
analysis on simulated paired wrong-answer data with shared episode and query difficulty.
Response model (per config c, episode e, query q): P(wrong) = sigmoid(alpha + u_e + v_eq + tau_c) + delta/100 * x_c, clipped
to [0, 1]; u_e ~ N(0, 1), v_eq ~ N(0, 1) shared by every config of the split (paired difficulty), tau_c ~ N(0, 0.15) a
diffuse per-config effect; alpha calibrated so the mean wrong rate equals the historical rate (5.155 GiB: 0.410 = 1 - 0.590,
5.762 GiB: 0.012 = 1 - 0.988; s0le semantic accuracy at 16K, seeds 1000/1001). FP16 wrong = 0 (historical FP16 accuracy 1.000).
x_c: 'null' -> 0; 'knee' -> 1{w_j < 3} for a random eligible module j; 'raw' -> (4 - w_j) / 2.
    python3 -u tests/rloop/e0009_sim.py --manifest M --budget 5.155 --cond knee --delta 5 --reps 24 --out f.json"""
import argparse, json, os, sys, time
os.environ.setdefault('OMP_NUM_THREADS', '1'); os.environ.setdefault('OPENBLAS_NUM_THREADS', '1'); os.environ.setdefault('MKL_NUM_THREADS', '1')
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import e0009_lib as L
ap = argparse.ArgumentParser(); ap.add_argument('--manifest', required=True); ap.add_argument('--budget', required=True); ap.add_argument('--cond', required=True, choices=['null', 'knee', 'raw'])
ap.add_argument('--delta', type=float, default=0.0); ap.add_argument('--reps', type=int, default=24); ap.add_argument('--seed', type=int, default=0); ap.add_argument('--B', type=int, default=500)
ap.add_argument('--procs', type=int, default=4); ap.add_argument('--out', required=True); a = ap.parse_args()
MAN = json.load(open(a.manifest)); P0 = {'5.155': 0.410, '5.762': 0.012}[a.budget]
cf = [c for c in MAN['configs'] if c['budget'] == a.budget]
Wd = np.array([c['widths'] for c in cf if c['split'] == 'disc']); Wh = np.array([c['widths'] for c in cf if c['split'] == 'hold'])
EL = np.array(MAN['budgets'][a.budget]['eligible_modules']); NE, NQ = 32, 8
sig = lambda x: 1 / (1 + np.exp(-x))
_r = np.random.default_rng(12345); _z = _r.normal(size=200000) * np.sqrt(2 + 0.15 ** 2)
lo, hi = -15.0, 15.0
for _ in range(80):
    mid = (lo + hi) / 2
    if sig(mid + _z).mean() < P0: lo = mid
    else: hi = mid
ALPHA = (lo + hi) / 2
Z = 2.498                                     # two-sided simultaneous 95 % over 4 gains, Bonferroni: 1 - 0.05/8 quantile

def sim_split(r, W, j):
    u = r.normal(size=(NE, 1)); v = r.normal(size=(NE, NQ)); tau = r.normal(scale=0.15, size=len(W))
    if a.cond == 'null': x = np.zeros(len(W))
    elif a.cond == 'knee': x = (W[:, j] < 3).astype(float)
    else: x = (4 - W[:, j]) / 2.0
    p = np.clip(sig(ALPHA + u[None] + v[None] + tau[:, None, None]) + a.delta / 100 * x[:, None, None], 0, 1)
    wrong = (r.random(p.shape) < p).astype(float)
    return L.damage_matrix(wrong, np.zeros((NE, NQ)))

def one(rep):
    r = np.random.default_rng([a.seed, rep, int(a.delta * 100), {'null': 0, 'knee': 1, 'raw': 2}[a.cond], int(float(a.budget) * 1000)])
    j = int(r.choice(EL)); Dd = sim_split(r, Wd, j); Dh = sim_split(r, Wh, j)
    m = L.discover(Wd, Dd.mean(1), EL); m['raw_coef'] = L.fit_raw(Wd, Dd.mean(1), m['modules'])
    g1, g2, _ = L.gains(Wh, Dh.mean(1), m); bs = L.boot_gains(Wh, Dh, m, B=a.B, seed=rep)
    lb = np.nanquantile(bs, 0.05 / 8, axis=0)
    return dict(rep=rep, planted=j, found=list(zip(m['modules'], m['cutoffs'])), k=m['k'], gain_mean=g1, gain_raw=g2, lb_mean=float(lb[0]), lb_raw=float(lb[1]),
                win_mean=bool(lb[0] > 0), win_raw=bool(lb[1] > 0), win_both=bool(lb[0] > 0 and lb[1] > 0),
                recovered=bool(m['modules'][:1] == [j] or j in m['modules']), mean_wrong_disc=float(Dd.mean()) / 100)

t0 = time.time()
with Pool(a.procs) as pool: res = pool.map(one, range(a.reps))
out = dict(budget=a.budget, cond=a.cond, delta_pp=a.delta, reps=a.reps, alpha=ALPHA, p0=P0, B=a.B, quantile=0.05 / 8, secs=time.time() - t0,
           power_both=float(np.mean([x['win_both'] for x in res])), win_mean=float(np.mean([x['win_mean'] for x in res])), win_raw=float(np.mean([x['win_raw'] for x in res])),
           recovered=float(np.mean([x['recovered'] for x in res])), rows=res)
json.dump(out, open(a.out, 'w'), indent=1, default=lambda o: int(o) if isinstance(o, np.integer) else float(o))
print(f'[sim] {a.budget} {a.cond} delta {a.delta}: win_both {out["power_both"]:.2f} win_mean {out["win_mean"]:.2f} win_raw {out["win_raw"]:.2f} recovered {out["recovered"]:.2f} ({out["secs"]:.0f} s)', flush=True)
