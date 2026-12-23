"""anahx190.py: which measured cost separates the plans that finish from those that do not (post hoc, plans already scored). Head cost = p69 single-head next-token JSD (KV exact); group cost = the same rescaled so 8 heads quantized together, KV 3 bit on, match p65. Sums by layer band. cwd experiments/"""
import numpy as np, sys
sys.path.insert(0, 'E-0128/code'); import enc128 as E
I = [2, 3, 4, 6, 8]; c = np.minimum.accumulate(np.maximum(np.load('E-0187/code/costs69.npz')['mean'], 0), 1); r = E.load_rank('E-0128/results/calib128.npz'); gid = np.zeros(768, int)
for j in range(24):
    for k in range(4): gid[j * 32 + r[j, k * 8:(k + 1) * 8]] = 4 * j + k
z = np.load('E-0128/results/p65/costs_p65.npz'); G = np.stack([z[f'c{w}'] for w in I], 1); cg = np.zeros((96, 5)); np.add.at(cg, gid, c); H = c * np.where(cg > 0, G / np.maximum(cg, 1e-30), 1)[gid]; L = np.arange(768) // 32
P = dict(HX1017='E-0187/code/bits_HX1017.npy', HG7='E-0128/results/p69/dp/bits_HG7.npy', DB7='E-0189/code/bits_DB7.npy', H7='E-0128/results/p69/dp/bits_H7.npy', HX0='E-0128/results/p73/bits_HX0.npy', W5S='E-0190/code/bits_W5S.npy', W5E='E-0190/code/bits_W5E.npy', W5O='E-0190/code/bits_W5O.npy')
A = dict(HX1017='89.6 | nb 47.0 | old 55.8', HG7='- | - | old 53.5', DB7='82.0 | nb 32.5 | old 46.7', H7='- | - | old 37.9', HX0='- | - | old 32.5', W5S='80.3 | nb 30.8', W5E='- | nb 31.2', W5O='32.5 (166)')
print('plan  accuracy | finish off benchmark | old codec MATH ; sums 1e-3 for layers 0-9, 10-17, 18-23, all')
for n, f in P.items():
    b = np.load(f).ravel(); t = np.array([H[h, I.index(int(b[h]))] for h in range(768)]) * 1e3; u = np.array([c[h, I.index(int(b[h]))] for h in range(768)]) * 1e3; s = lambda v: ' '.join('%5.2f' % v[(L >= a) & (L <= e)].sum() for a, e in ((0, 9), (10, 17), (18, 23), (0, 23))); print(f'{n:7s} {A[n]:32s} group {s(t)}   head {s(u)}')
