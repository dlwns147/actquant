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
