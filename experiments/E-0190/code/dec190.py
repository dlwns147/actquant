"""dec190.py: decomposition of the HG7 cost from saved grids (review 1223-0945 D2, partner p12). A = p69 single head, exact KV, stride 128; B = p75 single head, KV3, stride 16; D = p65 eight heads together, KV3, stride 16. No GPU, post hoc on known plans. Missing p75 cells stay missing. cwd experiments/"""
import numpy as np, sys
sys.path.insert(0, 'E-0128/code'); import enc128 as E
I = [2, 3, 4, 6, 8]; A = np.minimum.accumulate(np.maximum(np.load('E-0187/code/costs69.npz')['mean'], 0), 1); se69 = np.load('E-0187/code/costs69.npz')['se'][:, 0]; B = np.stack([np.load(f'E-0128/results/p75/cost_w{w}.npy').ravel() for w in (2, 3, 4)], 1); sB = np.load('E-0128/results/p75/se_w2.npy').ravel()
r = E.load_rank('E-0128/results/calib128.npz'); gid = np.zeros(768, int); L = np.arange(768) // 32
for j in range(24):
    for k in range(4): gid[j * 32 + r[j, k * 8:(k + 1) * 8]] = 4 * j + k
z = np.load('E-0128/results/p65/costs_p65.npz'); D = np.stack([z[f'c{w}'] for w in I], 1); gs = lambda c: np.bincount(gid, c, 96); gl = np.arange(96) // 4
P = {n: np.load(f).ravel() for n, f in dict(HX1017='E-0187/code/bits_HX1017.npy', HG7='E-0190/code/bits_HG7.npy', H7='E-0128/results/p69/dp/bits_H7.npy', DB7='E-0189/code/bits_DB7.npy', W5S='E-0190/code/bits_W5S.npy').items()}
rk = lambda x: np.argsort(np.argsort(x)); sp = lambda a, b: np.corrcoef(rk(a), rk(b))[0, 1]; auc = lambda s, y: (rk(s)[y].mean() - (y.sum() - 1) / 2) / (~y).sum()
gA, gB, gD = gs(A[:, 0]), gs(np.maximum(B[:, 0], 0)), D[:, 0]; H = A[:, 0] * (gD / np.maximum(gA, 1e-30))[gid]; HB = np.maximum(B[:, 0], 0) * (gD / np.maximum(gB, 1e-30))[gid]; bands = ((0, 9), (10, 17), (18, 23)); b = lambda c, l: [round(1e3 * c[(l >= x) & (l <= y)].sum(), 2) for x, y in bands]
print('2-bit cost by band (1e-3)  A', b(A[:, 0], L), ' B', b(np.maximum(B[:, 0], 0), L), ' D', b(gD, gl))
print('group level, all 96: spearman A-D %.2f B-D %.2f A-B %.2f' % (sp(gA, gD), sp(gB, gD), sp(gA, gB)), '| within layers 10-17 (32 groups): A-D %.2f B-D %.2f A-B %.2f' % tuple(sp(x[(gl >= 10) & (gl <= 17)], y[(gl >= 10) & (gl <= 17)]) for x, y in ((gA, gD), (gB, gD), (gA, gB))))
q = lambda v: np.percentile(v, (25, 50, 75)).round(2).tolist()
print('together / sum of singles, KV3 both (D/B), quartiles by band', [q((gD / np.maximum(gB, 1e-30))[(gl >= x) & (gl <= y)]) for x, y in bands]); print('KV and stride effect on singles (B/A)            ', [q((gB / np.maximum(gA, 1e-30))[(gl >= x) & (gl <= y)]) for x, y in bands])
print('heads above 2 SE at 2 bit: p69 %d, p75 %d of 768; layers 10-17: %d, %d of 256' % ((A[:, 0] > 2 * se69).sum(), (B[:, 0] > 2 * sB).sum(), (A[:, 0] > 2 * se69)[(L >= 10) & (L <= 17)].sum(), (B[:, 0] > 2 * sB)[(L >= 10) & (L <= 17)].sum()))
m = (L >= 10) & (L <= 17); y = m & (P['H7'] == 2) & (P['HG7'] > 2); c = m & (P['H7'] == 2); print('heads HG7 lifts above 2 bits in layers 10-17:', y.sum(), 'of', c.sum(), 'at 2 bits in H7')
for n, s in (('A', A[:, 0]), ('B', B[:, 0]), ('A x group factor', H), ('B x group factor', HB), ('group factor D/A only', (gD / np.maximum(gA, 1e-30))[gid]), ('group factor D/B only', (gD / np.maximum(gB, 1e-30))[gid])): print('   AUC for the lifted heads by', n, '%.2f' % auc(s[c], y[c]))
for n, p in P.items(): k = p == 2; print(n, '2-bit heads: summed 2-bit cost, layers 10-17 (1e-3): A %.2f B %.2f HG %.2f | all: A %.2f B %.2f HG %.2f' % tuple(1e3 * s[k & w].sum() for w in (m, L >= 0) for s in (A[:, 0], np.maximum(B[:, 0], 0), H)))
# rebuild HG7 from layer scales only: cost = A x one factor per layer (same for every head and width), DP at HX1017's bytes
sys.path.insert(0, 'E-0187/code'); import alloc187 as AL
S = {'A only': np.ones(24), 'A x layer factor B/A (KV3, single)': np.bincount(L, np.maximum(B[:, 0], 0)) / np.bincount(L, A[:, 0]), 'A x layer factor D/A (KV3, groups)': np.bincount(gl, gD) / np.bincount(L, A[:, 0])}
full = np.stack([A[:, i] * (D[:, i] / np.maximum(gs(A[:, i]), 1e-30))[gid] for i in range(5)], 1); tot = lambda C, p, w: 1e3 * sum(C[h, I.index(int(p[h]))] for h in np.where(w)[0])
for n, s in S.items():
    p = np.array([I[i] for i in AL.dp(A * s[L][:, None], AL.CAP)]); print(f'{n:38s} bits 0-9 / 10-17 / 18-23', [round(float(p[(L >= x) & (L <= y)].mean()), 2) for x, y in bands], '| HG cost 10-17 %.2f all %.2f' % (tot(full, p, m), tot(full, p, L >= 0)), '| same width as HG7 in 10-17: %.2f' % (p == P['HG7'])[m].mean(), 'lifted heads recovered %d of 44' % ((p > 2) & y).sum())
print('HG7 itself                             bits', [round(float(P['HG7'][(L >= x) & (L <= e)].mean()), 2) for x, e in bands], '| HG cost 10-17 %.2f all %.2f' % (tot(full, P['HG7'], m), tot(full, P['HG7'], L >= 0)))
