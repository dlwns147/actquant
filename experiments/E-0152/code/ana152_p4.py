"""E-0152 p4: JSD = U + H split (support-only mass vs common tokens). numpy only, CPU. -> results/p4_results.json"""
import os; os.environ['OMP_NUM_THREADS']='1'
import json, numpy as np, sys
sys.path.insert(0, os.path.dirname(__file__))
from ana152_p3 import L, uniq, sp, R
LN2H = np.log(2) / 2
def split(a, b):
    ia, pa = a; ib, pb = b
    eq = ia[:, :, None] == ib[:, None, :]
    pb_a = (eq * pb[:, None, :]).sum(2); pa_b = (eq * pa[:, :, None]).sum(1)
    def t(p, q):
        k = p > 0; return np.where(k, p * np.log(np.where(k, 2 * p / np.where(k, p + q, 1), 1)), 0).sum(1)
    J = 0.5 * (t(pa, pb_a) + t(pb, pa_b))
    U = LN2H * ((pa * ((pa > 0) & (pb_a == 0))).sum(1) + (pb * ((pb > 0) & (pa_b == 0))).sum(1))
    return J, U
NX, NB = 24, 14
rng = np.random.default_rng(1524)
M = np.zeros((2, NX, 14336)); MU = np.zeros_like(M); DU = np.zeros_like(M); DH = np.zeros_like(M)
chk = {}; err = 0.
for w in (0, 1):
    Rr = L('ref', w); A = L('base', w)
    assert uniq(Rr[0]) and uniq(A[0])
    for s in (Rr, A): assert np.allclose(s[1].sum(1), 1, atol=1e-5); chk[f'min row sum doc{w}'] = float(s[1].sum(1).min())
    JAR, UAR = split(A, Rr); err = max(err, np.abs(JAR - UAR - (JAR - UAR)).max())
    HAR = JAR - UAR; assert HAR.min() > -1e-12
    for n in range(NX):
        B = L(f'x{n:02d}', w)
        JM, UM = split(B, A); JBR, UBR = split(B, Rr)
        M[w, n] = JM; MU[w, n] = UM
        DU[w, n] = UBR - UAR; DH[w, n] = (JBR - UBR) - HAR
        chk.setdefault('min H', 1.0); chk['min H'] = min(chk['min H'], float((JM - UM).min()), float((JBR - UBR).min()))
        chk.setdefault('max U-J', -1.0); chk['max U-J'] = max(chk['max U-J'], float((UM - JM).max()))
# exact-identity check vs p3 cached D and M
p3 = json.load(open(f'{R}/p3_results.json'))['means']
Dfull = DU + DH
for un, ws in (('doc1', [0]), ('doc2', [1])):
    Dm = Dfull[ws].reshape(len(ws), NX, NB, 1024).mean(3).mean((0, 2)); Mm = M[ws].reshape(len(ws), NX, NB, 1024).mean(3).mean((0, 2))
    chk[f'max|D-D_p3| {un}'] = float(np.abs(Dm - np.array(p3[f'{un}|all']['D'])).max())
    chk[f'max|M-M_p3| {un}'] = float(np.abs(Mm - np.array(p3[f'{un}|all']['M'])).max())
chk['U+H==JSD by construction; H=J-U, min H>=0']=bool(chk['min H'] > -1e-12)
print(chk)
assert chk['min H'] > -1e-9 and chk['max|D-D_p3| doc1'] < 1e-9 and chk['max|M-M_p3| doc1'] < 1e-9 and chk['max|D-D_p3| doc2'] < 1e-9
H = M - MU
fc = json.load(open(f'{R}/p3_forecasts.json'))['exchanges']
lay = np.array([r['rival_min_layer'] for r in fc], float); step = np.array([r['step'] for r in fc])
blk = lambda X: X.reshape(2, NX, NB, 1024).mean(3)
B = dict(M=blk(M), U=blk(MU), H=blk(H), DU=blk(DU), DH=blk(DH))
wins = dict(all=list(range(NB)), early=[0, 1, 2, 3], late=list(range(8, 14)))
units = dict(doc1=[0], doc2=[1], pooled=[0, 1])
def stat(X, un, wn):
    v = X[units[un]][:, :, wins[wn]].transpose(1, 0, 2).reshape(NX, -1); return v.mean(1), v.std(1, ddof=1) / np.sqrt(v.shape[1])
def boot(x, y, idx=None):
    idx = np.arange(len(x)) if idx is None else idx; r = sp(x[idx], y[idx]); bs = []
    for _ in range(4000):
        i = rng.choice(idx, len(idx)); v = sp(x[i], y[i])
        if v == v: bs.append(v)
    return r, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))
cov = lambda a, b: float(np.cov(a, b)[0, 1])
out = dict(checks=chk, means={}, spearman=[], shares={}, steps=[], agree={})
for un in units:
    for wn in wins:
        m = {k: stat(B[k], un, wn) for k in B}; key = f'{un}|{wn}'
        out['means'][key] = {k: dict(mean=float(v[0].mean()), se_mean_over_ex=float(np.sqrt((v[1] ** 2).mean() / NX)), per_ex=v[0].tolist()) for k, v in m.items()}
        for k in ('U', 'H', 'DU', 'DH'):
            r, lo, hi = boot(lay, m[k][0]); out['spearman'].append(dict(unit=un, window=wn, target=k, rho=r, lo=lo, hi=hi))
        cm = cov(lay, m['M'][0])
        out['shares'][key] = dict(CovLayer_M=cm, CovLayer_U=cov(lay, m['U'][0]), CovLayer_H=cov(lay, m['H'][0]), share_U=cov(lay, m['U'][0]) / cm, share_H=cov(lay, m['H'][0]) / cm)
        for st in sorted(set(step)):
            idx = np.where(step == st)[0]
            for k in ('U', 'H', 'DU', 'DH'):
                rho = sp(lay[idx], m[k][0][idx]) if len(idx) >= 3 else np.nan
                out['steps'].append(dict(unit=un, window=wn, step=str(st), n=int(len(idx)), target=k, rho=None if rho != rho else float(rho)))
for wn in wins:
    out['agree'][wn] = {k: sp(stat(B[k], 'doc1', wn)[0], stat(B[k], 'doc2', wn)[0]) for k in ('M', 'U', 'H', 'DU', 'DH')}
json.dump(out, open(f'{R}/p4_results.json', 'w'), indent=1)
print('done')
