"""E-0138 p1: scale check per layer, layers 0-5 (numpy): median over heads of measured p76 width-2 JSD cost / (ALPHA*price), for A, B, C; and bits by layer of the three plans."""
import numpy as np, json, sys
d = sys.argv[1]; ALPHA = 4.6e-4
M = np.load(f'{d}/costs76_L0_5.npz'); m = M['mean'][:192, 0]; out = {}
for nm in 'ABC':
    c = np.load(f'{d}/arm_{nm}.npz')['cost'][:192, 0] * ALPHA
    out[nm] = dict(ratio_by_layer=[float(np.median(m[j*32:(j+1)*32] / c[j*32:(j+1)*32])) for j in range(6)], log10_ratio_sd_all=float(np.std(np.log10(m / c))))
bits = {nm: np.load(f'{d}/../plans/bits_{nm}.npy') for nm in 'ABC'}
out['mean_width_by_layer'] = {nm: [float(bits[nm][j*32:(j+1)*32].mean()) for j in range(24)] for nm in 'ABC'}
json.dump(out, open(f'{d}/scale138.json', 'w'), indent=1); print(json.dumps({k: v for k, v in out.items() if k != 'mean_width_by_layer'}, indent=1)); print({nm: [round(x, 2) for x in out['mean_width_by_layer'][nm]] for nm in 'ABC'})
