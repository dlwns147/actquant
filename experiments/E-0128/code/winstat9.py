"""E-0128 p9: per-cell, per-trace, per-length-window mean JSD from kept npz. usage (container, cwd /SSD/actquant_rloop/E-0128): python3 code/winstat9.py <cells_dir> <out.npz> [glob]
out: names [N], win [N, 4, 40] (mean JSD of trace i over generated tokens in [0,2K) [2K,4K) [4K,8K) [8K,16K); NaN if the trace has no token there), cum [N, 4, 40] (mean over [0, min(L, len)) for L = 2K,4K,8K,16K)."""
import sys, glob, json
import numpy as np
d, out = sys.argv[1:3]; pat = sys.argv[3] if len(sys.argv) > 3 else '*'
Ls = json.load(open('results/p8/lens40.json')); EDG = [0, 2048, 4096, 8192, 16384]
fs = sorted(glob.glob(f'{d}/{pat}.npz')); names = []; W = np.full((len(fs), 4, len(Ls)), np.nan); C = np.full((len(fs), 4, len(Ls)), np.nan)
for n, f in enumerate(fs):
    j = np.load(f)['jsd']; names.append(f.split('/')[-1][:-4])
    for i, L in enumerate(Ls):
        for w in range(4):
            lo, hi = EDG[w], min(EDG[w + 1], L)
            if hi > lo: W[n, w, i] = j[i, lo:hi].astype(np.float64).mean()
            if EDG[w + 1] and L > 0: C[n, w, i] = j[i, :min(EDG[w + 1], L)].astype(np.float64).mean()
np.savez(out, names=np.array(names), win=W, cum=C, lens=np.array(Ls)); print(len(fs), 'cells ->', out)
