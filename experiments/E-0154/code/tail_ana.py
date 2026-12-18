import numpy as np, sys
D = sys.argv[1]
for pl in ['P50D7', 'P50DG7', 'G7k3']:
    z = np.load(f'{D}/{pl}_pert-1.npz'); cw = z['cw']; t = cw.sum(0); tot = t.sum()
    o = np.argsort(-t)[:12]; print(pl, 'total', round(float(tot), 1), 'top tokens (pos, share):', [(int(i), round(float(t[i] / tot), 3)) for i in o])
    print('  layer share of top-12 mass:', np.round(cw[:, o].sum(1) / cw[:, o].sum(), 3)[[0, 3, 6, 9, 12, 15, 18, 21, 23]], ' share of tokens>=16 with token id check later; median token cw', float(np.median(t)))
    print('  cum share by position block of 2048:', np.round(t.reshape(8, 2048).sum(1) / tot, 3))
