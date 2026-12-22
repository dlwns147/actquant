"""E-0190 stage 0a: calibrated read bases per head from recorded kernel inputs (rec187.py records), two folds by history.
INJECTION AND READ (engine timing, replay187d 'rread'): E enters the state at write t (O' = Q(om) = om + E). Read s = 1..HOR later sees A_{t+s} ... A_{t+1} E,
A = a (I - beta k k^T), through q_{t+s}: read error E^T g_s, g_s = A_{t+1} ... A_{t+s} q_{t+s} (hook185.oracle_reads on the inputs t+1 .. t+HOR).
  W = sum over the writes t (every STEP-th with a full horizon in the record) and s of g_s g_s^T, so sum of squared reads = tr(E^T W E) for one E; cross terms between the
  errors of different writes are left out (plan.md, Theory).
PER VALUE HEAD: a = exp(g) and beta are recorded per value head (gates of the kernel), so A, g and W differ between the two value heads that share a key head; a W per key head would
  mix them. Q = sum over all recorded t of q q^T is per KEY head by nature and is stored once per value head (equal rows). A per-value-head table is twice i1's per-key-head table.
Normalisation: each history's W and Q are divided by their trace, then summed over the fitting histories (stab185 rule: no history dominates).
FOLDS: rids sorted, numpy default_rng(0).permutation; first half = fold A, second half = B. basis_A.npz is fitted on A only and is for use on B; basis_B.npz the reverse.
  keys: U_W, U_Q [nh, 128, 16] (orthonormal, leading first), ev_W, ev_Q [nh, 16], diag_W, diag_Q [nh, 128] (summed normalised matrices), heads, fit_rids, eval_rids, hor, step.
stat0a.npz: [histories, heads] shares of the history's OWN future read energy (its W) inside 8 rows / directions chosen on the OTHER fold: raw_W (largest diag of the fitted W),
  dir_W (top-8 eigenvectors), dir_Q; ceilings chosen on the history itself: raw_own, dir_own; tail = share of reads HOR/2+1..HOR in the W trace (is HOR long enough?).
usage: calw190.py --jobs specs/replay_calho.txt --only rec_cal_ --root /SSD/actquant_rloop/E-0187 --outdir out/basis [--heads all|FILE] [--dev cuda] [--hor 64] [--step 4]"""
import os, sys, json, time, argparse
import numpy as np, torch
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..', 'E-0187', 'code'))
import replay187 as RP
from hook185 import oracle_reads
K = RP.K; RMAX = 16; R0A = 8


def folds(rids):
    r = sorted(rids); assert len(set(r)) == len(r); p = np.random.default_rng(0).permutation(len(r)); h = len(r) // 2
    return dict(A=sorted(r[i] for i in p[:h]), B=sorted(r[i] for i in p[h:]))


def job_list(path, only, root='', mx=0):
    """[(record path, output base name)] of a replay187 jobs file"""
    j = [l.split() for l in open(path) if l.strip() and not l.startswith('#')]; j = [(os.path.join(root, x[0]), os.path.basename(x[1])) for x in j if only in x[0]]; assert j, 'no job line matches'
    return j[:mx] if mx else j


def head_list(R, heads): return [(j, h) for j in range(R['NL']) for h in range(R['H'])] if heads == 'all' else [tuple(x) for x in json.load(open(heads))]


def hist_stats(R, heads, dev, hor=64, step=4, batch=16):
    """(W, Q [nh, K, K] fp64 on CPU, tail [nh]) of one history, not normalised"""
    X = RP.prep(R['inputs'], heads, R['Hk'], R['H'], dev, R['layers'][0]['l2']); T, nh = R['T'], len(heads); ws = list(range(0, T - hor, step)); assert ws, 'record shorter than the horizon'
    W = torch.zeros(nh, K, K, dtype=torch.float64, device=dev); late = torch.zeros(nh, dtype=torch.float64, device=dev)
    for c in range(0, len(ws), batch):
        w = ws[c:c + batch]; f = lambda n: torch.stack([X[n][t + 1:t + 1 + hor] for t in w], 1).flatten(1, 2)                   # [hor, writes * nh, .]
        G = oracle_reads(f('q'), f('k'), f('a'), f('b')).view(len(w), nh, hor, K); late += G[:, :, hor // 2:].double().pow(2).sum((0, 2, 3))
        G = G.transpose(0, 1).reshape(nh, -1, K); W += (G.transpose(1, 2) @ G).double()
    Q = torch.einsum('tnk,tnl->nkl', X['q'], X['q']).double(); return W.cpu(), Q.cpu(), (late / tr(W).clamp_min(1e-300)).cpu()


def tr(M): return M.diagonal(dim1=-2, dim2=-1).sum(-1)
def norm(M): return M / tr(M)[:, None, None].clamp_min(1e-300)
def top(M, r=RMAX):
    ev, U = torch.linalg.eigh((M + M.transpose(-1, -2)) / 2); return U.flip(-1)[..., :r].contiguous(), ev.flip(-1)[..., :r].clamp_min(0)
def inside(M, U): return torch.einsum('nkr,nkl,nlr->n', U, M, U)


def fit(stats, rids):
    """basis of the listed histories only. stats: rid -> (W, Q, tail)"""
    o = {}
    for i, n in enumerate('WQ'):
        S = sum(norm(stats[r][i]) for r in rids); U, ev = top(S); o.update({'U_' + n: U.float().numpy(), 'ev_' + n: ev.numpy(), 'diag_' + n: S.diagonal(dim1=-2, dim2=-1).numpy().copy()})
    return o


def stat0a(stats, F, B):
    """shares of each history's W inside 8 rows / directions fitted on the other fold"""
    rid = sorted(stats); o = {k: [] for k in ('raw_W', 'dir_W', 'dir_Q', 'raw_own', 'dir_own', 'tail')}
    for r in rid:
        b = B['B' if r in F['A'] else 'A']; W = norm(stats[r][0]); d = W.diagonal(dim1=-2, dim2=-1); assert r in F['A'] or r in F['B']
        o['raw_W'].append(d.gather(1, torch.tensor(b['diag_W']).topk(R0A, 1).indices).sum(1)); o['raw_own'].append(d.topk(R0A, 1).values.sum(1))
        for n in 'WQ': o['dir_' + n].append(inside(W, torch.tensor(b['U_' + n][..., :R0A]).double()))
        o['dir_own'].append(inside(W, top(W, R0A)[0])); o['tail'].append(stats[r][2])
    return dict(rids=np.array(rid), **{k: torch.stack(v).numpy() for k, v in o.items()})


def main():
    p = argparse.ArgumentParser(); p.add_argument('--jobs', required=True); p.add_argument('--only', default=''); p.add_argument('--root', default=''); p.add_argument('--outdir', required=True)
    p.add_argument('--heads', default='all'); p.add_argument('--dev', default='cuda'); p.add_argument('--hor', type=int, default=64); p.add_argument('--step', type=int, default=4); a = p.parse_args()
    stats = {}; w0 = None; dev = torch.device(a.dev); os.makedirs(a.outdir, exist_ok=True)
    for f, _ in job_list(a.jobs, a.only, a.root):
        t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False); assert R['kind'] == 'R'; hd = head_list(R, a.heads); r = str(R['rid']); assert r not in stats
        stats[r] = hist_stats(R, hd, dev, a.hor, a.step); w = np.array([int(R['layers'][j]['bits'][h]) for j, h in hd]); assert w0 is None or np.array_equal(w, w0); w0 = w
        print(f'[calw190] {r} T {R["T"]} {time.time() - t0:.1f}s', flush=True)
    F = folds(stats); B = {n: fit(stats, F[n]) for n in 'AB'}
    for n, o in (('A', 'B'), ('B', 'A')): np.savez(f'{a.outdir}/basis_{n}.npz', **B[n], heads=np.array(hd), fit_rids=np.array(F[n]), eval_rids=np.array(F[o]), hor=a.hor, step=a.step)
    s = stat0a(stats, F, B); np.savez(f'{a.outdir}/stat0a.npz', **s, heads=np.array(hd), w0=w0); print('folds', F); print({k: round(float(v.mean()), 4) for k, v in s.items() if k != 'rids'}, flush=True)


if __name__ == '__main__': main()
