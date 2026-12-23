"""dir191.py: EXPLORATORY. Is the plan's effect on the next-token law a systematic signed vector over token identities, and which tokens split finishing plans (HX1017, HG7) from the others (DB7, W5E, W5S)? Saved top-20 log p of forced rows, step 2 / 2c. d[token] = sum over places of p_P - p_EX (union of both top-20 lists), per 1,000 places; split halves of 32 texts for reliability"""
import numpy as np, sys
from transformers import AutoTokenizer
T = AutoTokenizer.from_pretrained('/SSD/actquant_rloop/models/q35_4b_w4awqclipstd_bf16'); D = '/SSD/actquant_rloop/E-0191/out/rep/'; V = 260000; X = {}; Q = {}
for p in ('HX1017', 'HG7', 'DB7', 'W5E', 'W5S'):
    for f in ([f'rep_{p}_0', f'rep_{p}_1'] if p in ('HX1017', 'DB7') else [f'pl_{p}']):
        z = np.load(D + f + '.jsonl.tok.npz'); I, L, A, t = z['ids'], z['lp'], z['arm'], z['text']; R = {(str(t[r]), str(A[r])): r for r in range(len(A)) if str(A[r]) in ('EX', 'P')}
        for tx in {k[0] for k in R}:
            v = np.zeros(V)
            for a, s in (('P', 1), ('EX', -1)): r = R[tx, a]; v += s * np.bincount(I[r, 3:].ravel(), np.exp(L[r, 3:].astype(float)).ravel(), V); Q[tx] = Q.get(tx, 0) + (np.bincount(I[r, 3:].ravel(), np.exp(L[r, 3:].astype(float)).ravel(), V) if a == 'EX' and p == 'DB7' else 0)
            X[p, tx] = v * 1e3 / 4093
TX = sorted(Q); base = sum(Q[t] for t in TX) / 32 * 1e3 / 4093; keep = np.nonzero(base > .3)[0]; w = 1 / np.sqrt(base[keep]); P = ['HX1017', 'HG7', 'DB7', 'W5E', 'W5S']; M = {p: np.array([X[p, t][keep] for t in TX]) * w for p in P}; print('tokens', len(keep))
rng = np.random.default_rng(0); H = [rng.permutation(32) for _ in range(200)]; c = lambda a, b: np.corrcoef(a, b)[0, 1]
print('split-half correlation, row plan half 1 with column plan half 2'); [print('%7s' % p, [round(float(np.mean([c(M[p][h[:16]].mean(0), M[q][h[16:]].mean(0)) for h in H])), 2) for q in P]) for p in P]
d = (M['HX1017'] + M['HG7']) / 2 - (M['DB7'] + M['W5E'] + M['W5S']) / 3; tt = d.mean(0) / (d.std(0) / np.sqrt(32)); worst = np.where(tt > 0, np.minimum.reduce([(M[a] - M[b]).mean(0) / ((M[a] - M[b]).std(0) / 32 ** .5) for a in P[:2] for b in P[2:]]), -np.maximum.reduce([(M[a] - M[b]).mean(0) / ((M[a] - M[b]).std(0) / 32 ** .5) for a in P[:2] for b in P[2:]]))
for sg, n in ((1, 'more in finishing plans'), (-1, 'less in finishing plans')):
    k = [i for i in np.argsort(-worst) if tt[i] * sg > 0][:22]; print(n); [print('  ', repr(T.decode([keep[i]])), 'base %.2f' % base[keep[i]], 'worst pair t %.1f' % worst[i], {p: round(float((M[p][:, i] / w[i]).mean()), 3) for p in P}) for i in k]
