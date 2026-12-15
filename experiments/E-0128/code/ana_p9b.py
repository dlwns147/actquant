"""E-0128 p9 (b) summary (container, numpy): chunk-measured window costs vs v1 (fast128, last512, A0 teacher), noise floor, front shape.  python3 code/ana_p9b.py > p9/ana_b.txt"""
import numpy as np, sys
sys.path.insert(0, 'code'); import enc128 as E, dp128 as D
E.set_ring('code/reservation.json'); rank = E.load_rank('results/calib128.npz')
z = np.load('p9/costs9.npz'); v1 = np.load('results/costs_v1.npz')
def rk(a): return np.argsort(np.argsort(a)).astype(float)
def sp(a, b): return float(np.corrcoef(rk(a), rk(b))[0, 1])
print('noise: median SE of a unit delta per window (x1e-6):', [round(float(np.median(np.concatenate([z['kv_se'][w].ravel(), z['st_se'][w][:, 1:].ravel()]))) * 1e6, 2) for w in range(4)])
for w in range(4):
    kv = z['kv'][w]; st = z['st'][w][:, 1:]; kse = z['kv_se'][w]; sse = z['st_se'][w][:, 1:]
    a = np.concatenate([kv.ravel(), st.ravel()]); s = np.concatenate([kse.ravel(), sse.ravel()])
    print(f'window {w}: KV units mean {kv.mean():.2e} max {kv.max():.2e} | state units mean {st.mean():.2e} max {st.max():.2e}; share with |delta| < 2 SE: KV {(np.abs(kv) < 2 * kse).mean():.2f} state {(np.abs(st) < 2 * sse).mean():.2f}; negative: KV {(kv < 0).mean():.2f} state {(st < 0).mean():.2f}')
    for i, wd in enumerate((16, 8, 6, 4, 2)): print(f'   state width {wd}: mean {st[:, i].mean():.2e} median {np.median(st[:, i]):.2e} within 2SE {(np.abs(st[:, i]) < 2 * sse[:, i]).mean():.2f}')
    for i, wd in enumerate((4, 3, 2)): print(f'   KV width {wd}: mean {kv[:, i].mean():.2e} max {kv[:, i].max():.2e}')
    r1k = v1['kv_raw'].ravel(); r1s = v1['st_raw'][:, 1:].ravel()
    print(f'   Spearman vs v1 raw: KV {sp(kv.ravel(), r1k):.3f}  state {sp(st.ravel(), r1s):.3f}   (v1 raw includes negatives, no clip)')
# K vs V and layer profile of KV costs at 2 bit, window 1 and 3
for w in (0, 3):
    kv = z['kv'][w][:, 2].reshape(8, 2); print(f'window {w} KV 2-bit cost x1e-6 by layer [K, V]:', np.round(kv * 1e6, 1).tolist())
# fronts: ratio of best joint plan per budget (state share) per window at L = window top
LS = (2048, 4096, 8192, 16384)
for w in range(4):
    r = D.run(z['kv'][w], z['st'][w], rank, None); L = LS[w]
    tot = r['f3'] + E.RING + E.up(L) * r['f2'] + E.QRING + E.STAGE
    print(f'window {w} front {len(tot)} pts, L={L // 1024}K: min bytes {tot.min() / 1e6:.1f} MB')
    for M in (40, 60, 90, 130, 200):
        ok = np.where(tot <= M * 1e6)[0]
        if len(ok) == 0: print(f'   M {M}: infeasible'); continue
        i = ok[np.argmin(r['cost'][ok])]; kvb = E.RING + E.up(L) * r['f2'][i]; print(f'   M {M}: pred cost {r["cost"][i]:.3e} KV {kvb / 1e6:.1f} MB state {r["f3"][i] / 1e6:.1f} MB ratio {kvb / r["f3"][i]:.2f}')
