"""E-0188 step 2 (review v2) width plans for the funded all-head sidecar test. CPU, numpy only.
Price: p69 (E-0128 results/p69 costs69.npz: measured single-head next-token JSD vs the fp32-state reference over 64 calibration windows,
one head at width w, all others fp32; clipped >= 0 and isotonic in width = alloc187.c69_iso). p69 is the ONLY per-head width price on
record; E-0187 found that the exact DP on p69 reproduces E-0128 H7 (3/768 heads differ), and H7 lost 18 pp of accuracy to HX1017
(p73: 37.9 vs 55.8 %), so a DP(p69) plan carries H7's structure, not HX1017's accuracy-selected layers 10-17.
DP = E-0187 alloc187.dp (H7-style multiple-choice knapsack, exact in 256-B units, ties -> narrower), byte copy code/alloc187.py
(md5 ccfeae04...), same costs69.npz / bits_HX1017.npy copies.
Plans (layer-major 24 x 32 widths):
  DPF = dp(c69) at the full budget 6,997,856 B (arm 2: width-only control)
  DPR = dp(c69) with 399,360 B withheld (= 768 heads x 520 B SC8c m=4 incl. fp16 scales = 1,560 DP units) (arms 3 and 4)
  HXG = secondary (not in the review's four arms): HX1017's own allocator (E-0128 p73 greedy on c69, = E-0187 bytes187.greedy that made
        D4F) started from HX1017 with all 768 heads free, budget 6,997,856 - 399,360 (arms 5 / 6: the funding taken from the incumbent's
        accuracy-selected structure instead of from H7's).
Sidecar ledger: per head K m int8 codes + m fp16 scales = 128 x 4 + 4 x 2 = 520 B (= lib188.sidecar_bytes(4)); 768 heads = 399,360 B
= 1,560 x 256 B.
usage: alloc188s2.py OUT.json   (writes OUT_bits.npz with HX, DPF, DPR, HXG)"""
import sys, os, json
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import alloc187 as A

K = 128; M_SC = 4
SC_HEAD = K * M_SC + 2 * M_SC                    # int8 codes + fp16 scale per column = 520 B
SC_TOTAL = SC_HEAD * A.n                         # 399,360 B
assert SC_TOTAL % A.UNIT == 0
SC_UNITS = SC_TOTAL // A.UNIT                    # 1,560
MENU = A.MENU


def greedy(c, b0, ref):
    """E-0187 bytes187.greedy (= E-0128 p73 mkp73hyb): downgrade by least cost increase per byte saved until <= ref, then upgrade by
    largest cost decrease per byte while it fits"""
    hb = A.hb; by = A.by; n = len(b0); b = b0.copy(); cur = by(b)
    while cur > ref:
        best = None
        for h in range(n):
            i = MENU.index(int(b[h]))
            if i == 0: continue
            r = (c[h, i - 1] - c[h, i]) / (hb(MENU[i]) - hb(MENU[i - 1]))
            if best is None or r < best[0]: best = (r, h, i - 1)
        if best is None: raise RuntimeError('infeasible')
        cur -= hb(MENU[best[2] + 1]) - hb(MENU[best[2]]); b[best[1]] = MENU[best[2]]
    while True:
        best = None
        for h in range(n):
            i = MENU.index(int(b[h]))
            if i == len(MENU) - 1: continue
            s = hb(MENU[i + 1]) - hb(MENU[i])
            if cur + s > ref: continue
            r = (c[h, i] - c[h, i + 1]) / s
            if best is None or r > best[0]: best = (r, h, i + 1)
        if best is None or best[0] <= 0: break
        cur += hb(MENU[best[2]]) - hb(MENU[best[2] - 1]); b[best[1]] = MENU[best[2]]
    assert cur == by(b)
    return b


def plans():
    c = A.c69_iso(); HX = A.HX.copy()
    DPF = np.array([MENU[i] for i in A.dp(c, A.CAP)])
    DPR = np.array([MENU[i] for i in A.dp(c, A.CAP - SC_UNITS)])
    HXG = greedy(c, HX, A.BUDGET - SC_TOTAL)
    return c, dict(HX=HX, DPF=DPF, DPR=DPR, HXG=HXG)


def summary(c, P):
    ar = np.arange(A.n); cost = lambda b: float(c[ar, [MENU.index(int(x)) for x in b]].sum())
    H7 = np.load(f'{HERE}/bits_H7.npy').astype(int)
    side = dict(HX=0, DPF=0, DPR=SC_TOTAL, HXG=SC_TOTAL)
    out = dict(price='p69 (E-0128 costs69.npz, clipped isotonic); the only per-head width price on record; DP(p69) ~ H7 (E-0187)',
               dp='alloc187.dp (exact multiple-choice knapsack, 256-B units)', budget=A.BUDGET, FIX=A.FIX, sidecar_head=SC_HEAD,
               sidecar_total=SC_TOTAL, sidecar_units=SC_UNITS, plans={})
    for k, b in P.items():
        wb = A.by(b); tot = wb + side[k]
        mv = b != P['HX']
        out['plans'][k] = dict(width_ledger=wb, sidecar=side[k], total_ledger=tot, slack=A.BUDGET - tot, p69_cost_e6=cost(b) * 1e6,
                               hist={w: int((b == w).sum()) for w in MENU}, heads_vs_HX=int(mv.sum()), heads_vs_H7=int((b != H7).sum()),
                               up_vs_HX=int((b > P['HX']).sum()), down_vs_HX=int((b < P['HX']).sum()),
                               layer_mean_bits=[round(float(b[j * 32:(j + 1) * 32].mean()), 3) for j in range(24)],
                               moves_vs_HX={f'{a}->{z}': int(((P['HX'] == a) & (b == z)).sum()) for a in MENU for z in MENU if a != z and ((P['HX'] == a) & (b == z)).any()})
        assert tot <= A.BUDGET, (k, tot)
    d = P['DPF'] != P['DPR']
    out['DPF_vs_DPR'] = dict(heads=int(d.sum()), down=int((P['DPR'] < P['DPF']).sum()), up=int((P['DPR'] > P['DPF']).sum()))
    return out


if __name__ == '__main__':
    c, P = plans(); out = summary(c, P)
    np.savez(sys.argv[1].replace('.json', '') + '_bits.npz', **P)
    json.dump(out, open(sys.argv[1], 'w'), indent=1)
    print(json.dumps({k: (v if k != 'plans' else {p: {kk: vv for kk, vv in z.items() if kk not in ('layer_mean_bits',)} for p, z in v.items()}) for k, v in out.items()}, indent=1))
