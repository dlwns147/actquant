"""E-0128 p24: per-cell per-trace per-length-bin mean JSD -> units_win npz + costs npz (same format as p9 costs9.npz).
usage (container, cwd E-0128): python3 code/mkwin24.py <cells_dir> <traces.json> <units.json> <out_prefix> [trace_ids_json]
win[cell, bin, trace] = mean JSD over gen positions of the trace inside bin (0-2K,2-4K,4-8K,8-16K), NaN if trace has no token there."""
import sys, json, glob, os
import numpy as np
cd, trf, unf, out = sys.argv[1:5]
TR = json.load(open(trf)); U = json.load(open(unf))
sel = list(range(len(TR)))
if len(sys.argv) > 5: ids = json.load(open(sys.argv[5])); pos = {t['id']: i for i, t in enumerate(TR)}; sel = [pos[x] for x in ids]   # keep the given order = row order of the cell npz
Ls = [len(TR[i]['gen_ids']) for i in sel]; edges = [0, 2048, 4096, 8192, 16384]
names = sorted(os.path.basename(f)[:-4] for f in glob.glob(f'{cd}/PLAN_*_m1000_s128.npz'))
win = np.full((len(names), 4, len(sel)), np.nan, dtype=np.float64)
for c, n in enumerate(names):
    z = np.load(f'{cd}/{n}.npz'); j = z['jsd']
    assert j.shape[0] >= len(sel)
    for k, i in enumerate(sel):
        row = j[k if j.shape[0] == len(sel) else i]
        for w in range(4):
            a, b = edges[w], min(edges[w + 1], Ls[k])
            if b > a: win[c, w, k] = row[a:b].astype(np.float64).mean()
np.savez(out + '_win.npz', names=np.array(names), win=win, n=len(sel))
print(len(names), 'cells', len(sel), 'traces; per-bin valid traces', [(~np.isnan(win[0, w])).sum() for w in range(4)])
