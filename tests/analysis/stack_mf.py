# 11-26 TWO NEW-KIND TESTS on the stored multi-aspect rows (zero GPU; pools as mm_read: Qwen3 86, Llama 94, Qwen2.5 96, RULER labels).
# (A) LEARNED-METRIC UPPER BOUND: instead of one more single reading, the best LINEAR COMBINATION of all 15 stored readings (J, root J,
#     reverse KL, entropy gap, cosine, norm ratio, top-10, tempered JSD x2, J / root J on wikitext2, c4, long gov), memory and memory^2
#     as covariates, ridge penalty chosen by inner 5-fold CV (no constant set by hand), predictions CROSS-FITTED (10 folds over configs:
#     no config is scored by a model that saw it). Same procedure with J alone = the control. Equal-memory pair agreement (pairs within
#     1 % memory, origin correlation of dRULER with the predicted difference); config bootstrap of (stack - J-only). If even the best
#     combination does not beat J out of sample, the teacher-forced output family is exhausted as a whole, not one variant at a time.
# (B) MULTI-FIDELITY VALUE (search efficiency): J on the first k of the 16 search documents (k = 2, 4, 8) vs all 16: rank agreement with
#     J16 across configs and within equal-memory pairs, and RULER agreement. Cost per evaluation ~ k / 16. If J4 orders like J16, a
#     multi-fidelity surrogate (cheap J4 screening informs the GP; every PICK still fully measured) would buy ~4x candidates per GPU-hour.
import numpy as np
src = open('tests/analysis/mm_read.py').read(); exec(src[:src.index('R = {n: read')])
from scipy.stats import spearmanr
def pairs(M): n = len(M); return np.array([(a, b) for a in range(n) for b in range(a + 1, n) if abs(M[a] - M[b]) / M[a] < 0.01])
def agree(dy, v, w=None):
    w = np.ones(len(dy)) if w is None else w; return float((w * dy * v).sum() / np.sqrt((w * dy ** 2).sum() * (w * v ** 2).sum()))
def ridge_cv(X, y, lams, k=5, rng=None):
    idx = rng.permutation(len(y)); F = np.array_split(idx, k); err = []
    for lam in lams:
        e = 0.0
        for f in F:
            tr = np.setdiff1d(idx, f); b = fit(X[tr], y[tr], lam); e += ((X[f] @ b[1:] + b[0] - y[f]) ** 2).sum()
        err.append(e)
    return lams[int(np.argmin(err))]
def fit(X, y, lam):
    mu, sd = X.mean(0), X.std(0) + 1e-12; Z = (X - mu) / sd; ym = y.mean()
    w = np.linalg.solve(Z.T @ Z + lam * np.eye(Z.shape[1]), Z.T @ (y - ym)); return np.r_[ym - (mu / sd) @ w, w / sd]
def crossfit(X, y, seed=0):
    rng = np.random.default_rng(seed); idx = rng.permutation(len(y)); F = np.array_split(idx, 10); p = np.zeros(len(y)); lams = np.logspace(-3, 3, 13)
    for f in F:
        tr = np.setdiff1d(idx, f); lam = ridge_cv(X[tr], y[tr], lams, rng=rng); b = fit(X[tr], y[tr], lam); p[f] = X[f] @ b[1:] + b[0]
    return p
def run(nm, rows, docs):
    M = np.array([r[0] for r in rows]); y = np.array([r[1] for r in rows]); names = [k for k in rows[0][2] if k != '_srcs']
    R = np.column_stack([[r[2][k] for r in rows] for k in names]); C = np.column_stack([M, M ** 2])
    P = pairs(M); A, B = P.T; dy = y[A] - y[B]; n = len(y)
    # v2 (same night, before reading v1's numbers as a result): v1 cross-fitted over 10 folds, so a pair whose configs sat in different
    # folds was scored by two different models -> fold noise that hurt the fitted J-only control (0.57 vs raw 0.77). v2: random 2-fold
    # splits, fit on one half's configs, score ONLY pairs with both configs in the other half (one model per pair); compared with raw -lnJ
    # on the same pairs (no fit, nothing to overfit). 200 splits; interval = 2.5-97.5 % over splits of a config bootstrap + split.
    rg = np.random.default_rng(1); dS, dJf, aS_, aR_ = [], [], [], []; lams = np.logspace(-3, 3, 13)
    XS, XJ = np.column_stack([R, C]), np.column_stack([R[:, [0]], C])
    for t in range(200):
        bsx = rg.integers(n, size=n) if t else np.arange(n)          # t = 0: the data as observed; else a config bootstrap
        u = np.bincount(bsx, minlength=n); half = rg.random(n) < 0.5
        for h in (half, ~half):
            tr = np.flatnonzero(~h & (u > 0)); te = h & (u > 0)
            if len(tr) < 20: continue
            trr = np.repeat(tr, u[tr])
            bS = fit(XS[trr], y[trr], ridge_cv(XS[trr], y[trr], lams, rng=rg)); bJ = fit(XJ[trr], y[trr], ridge_cv(XJ[trr], y[trr], lams, rng=rg))
            k_ = te[A] & te[B]
            if k_.sum() < 10: continue
            w = (u[A] * u[B])[k_].astype(float); a_, b_ = A[k_], B[k_]
            sS = agree(dy[k_], (XS[a_] - XS[b_]) @ bS[1:], w); sJ = agree(dy[k_], (XJ[a_] - XJ[b_]) @ bJ[1:], w); sR = agree(dy[k_], -(R[a_, 0] - R[b_, 0]), w)
            dS.append(sS - sR); dJf.append(sJ - sR); aS_.append(sS); aR_.append(sR)
    lo, hi = np.percentile(dS, [2.5, 97.5])
    print(f'== {nm}: {n} configs, {len(P)} equal-memory pairs')
    print(f'  (A) agreement with RULER on held-out pairs: raw -lnJ {np.median(aR_):+.3f} | stack of {len(names)} readings {np.median(aS_):+.3f} | stack minus raw J {np.median(dS):+.3f} [{lo:+.3f}, {hi:+.3f}] | fitted J-only minus raw J {np.median(dJf):+.3f} (control: should be ~0)')
    if docs is None: return
    D = np.array(docs); J16 = np.log(D.mean(1)); line = '  (B)'
    for k in (2, 4, 8):
        Jk = np.log(D[:, :k].mean(1)); rho = spearmanr(Jk, J16)[0]; po = np.mean(np.sign(Jk[A] - Jk[B]) == np.sign(J16[A] - J16[B]))
        line += f' | k={k}: rho(J{k},J16) {rho:.3f}, equal-memory pair order = J16 {po:.3f}, RULER agreement {agree(dy, -(Jk[A] - Jk[B])):+.3f}'
    print(line + f' | k=16 RULER agreement {agree(dy, -(J16[A] - J16[B])):+.3f}')
def docs_of(m, keyrows):
    return None
# per-document J of the search documents (same row order as the pools): rebuild with the doc vectors kept
_feats = feats
def feats(x):
    o = _feats(x); o['_docs'] = x['src']['chat:gov_report']['jsd']; return o
for nm, rows in (('Qwen2.5', rot('Qwen2.5-7B-Instruct', '2609280220')), ('Qwen3', qwen3()), ('Llama', rot('Llama-3.1-8B-Instruct', '2609281800'))):
    docs = [r[2].pop('_docs') for r in rows]; run(nm, rows, docs)
print('RULE (written before the read): (A) the readings family is exhausted for RULER if the stack-minus-J CI contains or is below 0 on all three models; (B) multi-fidelity is worth building if k=4 keeps equal-memory pair order = J16 >= 0.90 and RULER agreement within 0.03 of J16 on all three.')
