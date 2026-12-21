"""stab185.py OUT.json: stable-subspace diagnostic (frozen rule in log.md 12-21). CPU. See the log line for definitions."""
import sys, os, json, glob, numpy as np, torch
DEV = os.environ.get('STAB_DEV', 'cpu')
_GEN = torch.Generator(device=DEV).manual_seed(0) if DEV != 'cpu' else None   # device for the per-write linear algebra only (definitions unchanged); default CPU
sys.path.insert(0, '/SSD/actquant_rloop/E-0185/code')
from hook185 import oracle_reads, top_eig_sub
torch.set_num_threads(4)
HOR, R, K, REP, STEP = 64, 8, 128, 2, 8
O = '/SSD/actquant_rloop/E-0185/out'
spec = {}
for f in glob.glob('/SSD/actquant_rloop/E-0185/specs/x1rec[TS]_00.json'):
    for r in json.load(open(f))['rows']: spec[r['rid']] = r
def load(fn):
    z = np.load(fn); rid = fn.split('.rec_')[1][:-4]; r = spec[rid]
    return dict(rid=rid, win=r['meta']['window'], t_b=r['meta']['t_b'], W=r['meta']['W'], n0=int(z['n0']),
                q=torch.tensor(z['q']).float(), k=torch.tensor(z['k']).float(), a=torch.tensor(z['a']).float(), b=torch.tensor(z['b']).float())
H = [load(f) for f in sorted(glob.glob(f'{O}/x1rec[TS]_00.jsonl.rec_*.npz'))]
print('histories', len(H), {w: sum(h['win'] == w for h in H) for w in 'TS'}, flush=True)
def top(M, r=R):
    if DEV == 'cpu': return torch.linalg.eigh(M.double())[1].flip(-1)[..., :r].float()
    M = M.to(DEV); sh = M.shape   # GPU: subspace iteration + Rayleigh-Ritz (hook185.top_eig_sub, batched Jacobi), parity-gated vs CPU eigh
    return top_eig_sub(M.reshape(-1, sh[-2], sh[-1]), r, iters=30, gen=_GEN).reshape(*sh[:-2], sh[-1], r)
def writes_of(h):
    """yields per write: Omega [24, 32, K, K], past-64 q cov, cumulative and EMA(0.99) q cov (queries since the record start)"""
    q = h['q'].to(DEV).repeat_interleave(REP, 2); k = h['k'].to(DEV).repeat_interleave(REP, 2); a, b = h['a'].to(DEV), h['b'].to(DEV); T = q.shape[0]
    C1 = torch.zeros(24, 32, K, K, device=DEV); C99 = torch.zeros(24, 32, K, K, device=DEV); last = 0
    for n in range(h['t_b'], h['t_b'] + h['W'], STEP):
        i0 = n + 1 - h['n0']
        if i0 + HOR > T: break
        for t in range(last, i0):
            qq = q[t, :, :, :, None] * q[t, :, :, None, :]; C1 += qq; C99 = 0.99 * C99 + qq
        last = i0
        Gm = oracle_reads(q[i0:i0 + HOR].reshape(HOR, -1, K), k[i0:i0 + HOR].reshape(HOR, -1, K), a[i0:i0 + HOR].reshape(HOR, -1), b[i0:i0 + HOR].reshape(HOR, -1))
        Om = (Gm.transpose(1, 2) @ Gm).reshape(24, 32, K, K); Qp = q[i0 - 64:i0].permute(1, 2, 0, 3)
        yield dict(n=n, Om=Om, Cp=Qp.transpose(-1, -2) @ Qp, C1=C1, C99=C99)
cap = lambda B, Om: (torch.einsum('jhkr,jhkl,jhlr->jh', B.to(Om.device), Om, B.to(Om.device)) / Om.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30))
ovl = lambda B, X: ((B.to(X.device).transpose(-1, -2) @ X) ** 2).sum((-1, -2)) / R
# pass 1: per-history pooled q covariance (whole record) and pooled Omega (its writes), normalised per history so no history dominates
poolq, poolg = {}, {}
for h in H:
    q = h['q'].repeat_interleave(REP, 2); Cq = torch.einsum('tjhk,tjhl->jhkl', q, q); poolq[h['rid']] = Cq / Cq.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None]
    G = sum(w['Om'] for w in writes_of(h)).cpu(); poolg[h['rid']] = G / G.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None].clamp_min(1e-30)
    print('pool', h['rid'], flush=True)
res = {}; rng = np.random.default_rng(0)
def boot(v):
    v = np.asarray(v, float); b = v[rng.integers(0, len(v), (2000, len(v)))].mean(1); return dict(m=float(v.mean()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), n=len(v))
for ev, cn in (('T', 'S'), ('S', 'T')):
    rids = [h['rid'] for h in H if h['win'] == ev]; cal = [h['rid'] for h in H if h['win'] == cn]
    SQ = sum(poolq[r] for r in rids); SG = sum(poolg[r] for r in rids)
    Bq_x = top(sum(poolq[r] for r in cal)); Bg_x = top(sum(poolg[r] for r in cal))
    keys = ('oracle', 'causal', 'static_q_cross', 'static_g_cross', 'static_q_loo', 'static_g_loo', 'ema_cum', 'ema_0.99')
    per = {k_: [] for k_ in keys}; ov = {k_: [] for k_ in keys if k_ != 'oracle'}
    for h in H:
        if h['win'] != ev: continue
        Bq_l = top(SQ - poolq[h['rid']]); Bg_l = top(SG - poolg[h['rid']])
        acc = {k_: [] for k_ in keys}; ac2 = {k_: [] for k_ in ov}
        for w in writes_of(h):
            X = top(w['Om'])
            bs = dict(oracle=X, causal=top(w['Cp']), static_q_cross=Bq_x, static_g_cross=Bg_x, static_q_loo=Bq_l, static_g_loo=Bg_l, ema_cum=top(w['C1']))
            bs['ema_0.99'] = top(w['C99'])
            for k_, B in bs.items():
                acc[k_].append(float(cap(B, w['Om']).mean()))
                if k_ != 'oracle': ac2[k_].append(float(ovl(B, X).mean()))
        for k_ in keys: per[k_].append(np.mean(acc[k_]))
        for k_ in ov: ov[k_].append(np.mean(ac2[k_]))
        print(ev, h['rid'], {k_: round(per[k_][-1], 3) for k_ in keys}, flush=True)
    o = np.array(per['oracle'])
    res[ev] = dict(calibration_cross=cn, n_hist=len(rids), capture={k_: boot(v) for k_, v in per.items()},
                   capture_over_oracle={k_: boot(np.array(v) / o) for k_, v in per.items() if k_ != 'oracle'},
                   overlap_with_X={k_: boot(v) for k_, v in ov.items()},
                   minus_causal={k_: boot(np.array(v) - np.array(per['causal'])) for k_, v in per.items() if k_ not in ('oracle', 'causal')})
json.dump(res, open(sys.argv[1], 'w'), indent=1)
