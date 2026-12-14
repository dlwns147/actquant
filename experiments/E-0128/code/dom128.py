"""E-0128 p3b: does any already measured plan (E-0124 plans + K3-fp32 / K3-S20, fast128 sub16 cells in tok16/) dominate the DP front (measured front cells, cells_v1/fp*)?
Direct: a measured plan A is flagged if some measured front plan has f2<=, f3<= and measured JSD > A's (A better at no more bytes) -> 'dominated-by-A' check; reversed: front measured plans better than A.
Model-mapped: min predicted DP cost over the whole front (97185 pts) with f2'<=f2, f3'<=f3, mapped by the linear fit measured = a*pred + b on the 34 measured front points.
usage: python3 dom128.py results/p3b > results/p3b/dom128.md"""
import json, glob, os, sys
import numpy as np
D = sys.argv[1]; SCR = 2162688; CONV = 1179648; FP32 = 50331648; DD = 128; QPH = 8 * (DD + DD + 8)
def hb(b): return 4 * DD * DD if b == 32 else 2 * DD * DD if b == 16 else b * DD * DD // 8 + 2 * DD + (2 * DD * DD // 32 if b == 2 else 2 * DD)
def f23(p):
    W = np.array(p['W']); f2 = int((32 * W + 8).sum()); sb = np.array(p['state_bits']).reshape(-1)
    f3 = FP32 + CONV if (sb == 32).all() else int(sum(hb(int(b)) for b in sb) + 24 * 32 * QPH + 4 * 24 + SCR + CONV); return f2, f3
fr = np.load(f'{D}/../dp/v1/front.npz') if os.path.exists(f'{D}/../dp/v1/front.npz') else np.load('results/dp/v1/front.npz')
F = []
for f in sorted(glob.glob('results/dp/v1/plans/fp*.json')):
    p = json.load(open(f)); c = f'{D}/cells_v1/{p["id"]}.json'
    if os.path.exists(c): F.append((p['id'], p['f2'], p['f3'], p['cost'], json.load(open(c))['last512']))
F = np.array([x[1:] for x in F]); a, b = np.polyfit(F[:, 2], F[:, 3], 1)
rows = []
for f in sorted(glob.glob(f'{D}/plans_p2/*.json')):
    n = os.path.basename(f)[:-5]; c = f'{D}/tok16/{n}.json'
    if not os.path.exists(c): continue
    p = json.load(open(f)); f2, f3 = f23(p); m = json.load(open(c))['last512']
    ok = (fr['f2'] <= f2) & (fr['f3'] <= f3); pm = fr['cost'][ok].min() * a + b if ok.any() else float('nan')
    dm = (F[:, 0] <= f2) & (F[:, 1] <= f3); best = F[dm, 3].min() if dm.any() else float('nan')
    rows.append((n, f2, f3, m, pm, best))
print(f'fit measured = {a:.3f} * pred + {b:.3e} on {len(F)} front plans\n')
print('| measured plan | f2 B/tok | f3 MB | measured f1 (fast128 sub16) | DP front mapped f1 at <= (f2, f3) | best measured front cell at <= (f2, f3) | A better than model-mapped front? | A better than measured front cell? |\n|---|---:|---:|---:|---:|---:|---|---|')
for n, f2, f3, m, pm, best in rows: print(f'| {n} | {f2} | {f3 / 1e6:.2f} | {m:.3e} | {pm:.3e} | {best:.3e} | {"YES" if m < pm else "no"} | {"YES" if (best == best and m < best) else ("-" if best != best else "no")} |')
