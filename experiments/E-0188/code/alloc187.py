"""E-0187 step 3: plan HXQ = the incumbent allocator re-run under Q9 with a measured width x layout response, at exactly the HX1017 budget.
Incumbent allocator (found: E-0128 code/p73/mkp73hyb.py, = bytes187.py greedy): HX1017 = H7 (DP on the p69 head costs) with layers 10-17 taken from
HG7 (p69 costs rescaled per 8-head group to the p65 group costs), then an equal-byte greedy rebalance on the p69 costs outside layers 10-17.
p69 cost c69[h, w] = MEASURED single-head output damage: JSD of the next-token distribution vs the fp32-state reference over 64 calibration
windows, one head at width w and every other head fp32, W4 weights, fp32 compute, KV off (E-0128 p69; clipped at 0, isotonic in width). Neither
gradient-derived (the gradient plan DB7 is a different, losing plan) nor accuracy-derived per head; the layer 10-17 swap that makes HX1017 was
chosen after accuracy runs (p73: HX1017 55.8 vs H7 37.9 vs HX0 32.5 %), so the plan's layer structure is accuracy-selected.
HXQ cost (frozen): cost[h, w] = omega_h * F_law[h, Q9, w], omega_h = c69_h(w0) / D_CAL[h, HX, w0] (laws187: the incumbent's per-head JSD price
per unit of its own deployed read error), F_law = the WINNING law's Q9 forecast from the calibration table (laws187 --forecast-dir); variant
--price p69ratio: cost = c69[h, w] * F_law[h, Q9, w] / F_law[h, HX, w] (p69's own width response, re-weighted by the measured Q9/HX layout ratio).
Then clip >= 0 and isotonic in width (as the incumbent) and the H7-style multiple-choice knapsack DP, EXACT in bytes (256-B units: every hb(b)
and BUDGET - FIX are multiples of 256), all 768 heads free (no layer list), budget 6,997,856 B on the lib157 ledger (review v4 (1): the earlier
start-from-HX1017 greedy was a no-op at the exact budget: it never tries an equal-byte swap, e.g. p69 head 741 up / 466 down). The SAME DP is run
for every competitor (laws187 allocation test): P69 (c69 itself, the incumbent's price, no Q9 information), POW4, PACE, DECO, SWMP, SEP, EMP.
Q9 needs no extra bytes (the 8 PW slots hold the 8 pending writes), so the width budget is the HX1017 one. HX1017 stays the deployed reference.
Outputs bits_HXQ.npy (layer-major 24 x 32), the moves, predicted cost change; --plan-out writes plans/HXQ.pt (container: torch; HX1017.pt with
the widths replaced, as mkplan187.py). LAW = P69 | POW4 | PACE | DECO | SWMP | SEP | EMP (the laws187 allocation-test winner).
usage: alloc187.py FORECAST_DIR LAW out.json [--price omega|p69ratio] [--plan-out /SSD/actquant_rloop/E-0187/plans/HXQ.pt]"""
import sys, json, argparse, hashlib
import numpy as np
D = 128; n = 768; MENU = [2, 3, 4, 6, 8]

def _jd(o):
    import numpy as _n
    if isinstance(o, _n.generic): return o.item()
    if isinstance(o, _n.ndarray): return o.tolist()
    raise TypeError(type(o))

def hb(b): return b * D * D // 8 + 2 * D + (2 * D * D // 32 if b == 2 else 2 * D)
QPH = 8 * (D + D + 8); FIX = QPH * n + 96; BUDGET = 6997856
by = lambda b: int(sum(hb(int(x)) for x in b) + FIX)
import os as _os
HERE_ = _os.path.dirname(_os.path.abspath(__file__))     # costs69.npz / bits_HX1017.npy: byte copies of E-0128 results/p69, results/p73 (md5 in the log)
HX = np.load(f'{HERE_}/bits_HX1017.npy').astype(int); assert by(HX) == BUDGET


UNIT = 256                                                     # every hb(b) and BUDGET - FIX are multiples of 256 B -> the DP is exact in bytes
UNITS = np.array([hb(b) // UNIT for b in MENU]); assert all(hb(b) % UNIT == 0 for b in MENU) and (BUDGET - FIX) % UNIT == 0
CAP = (BUDGET - FIX) // UNIT


def dp(c, cap=CAP, units=UNITS):
    """multiple-choice knapsack, exact in bytes (H7-style, E-0128 mkjoint12.dp, here in 256-B units so no rounding): minimise sum_h c[h, b_h]
    subject to sum_h hb(b_h) + FIX <= budget. Returns menu indexes [n]. Ties -> the narrower width (first argmin)."""
    n_, nk = c.shape; INF = np.inf; f = np.full(cap + 1, INF); f[0] = 0.0
    ch = np.zeros((n_, cap + 1), dtype=np.int8)
    for h in range(n_):
        cand = np.full((nk, cap + 1), INF)
        for k in range(nk):
            u = int(units[k])
            if u <= cap: cand[k, u:] = f[:cap + 1 - u] + c[h, k]
        ch[h] = np.argmin(cand, 0); f = cand[ch[h], np.arange(cap + 1)]
    x = int(np.argmin(f)); assert np.isfinite(f[x]), 'budget infeasible'
    out = np.zeros(n_, dtype=int)
    for h in range(n_ - 1, -1, -1):
        out[h] = ch[h, x]; x -= int(units[out[h]])
    assert x == 0
    return out


def iso(c):
    """the incumbent's cost hygiene: clip >= 0, non-increasing in width"""
    c = np.nan_to_num(np.maximum(np.asarray(c, float), 0), nan=0.0).copy()
    for k in range(1, c.shape[1]): c[:, k] = np.minimum(c[:, k], c[:, k - 1])
    return c


def c69_iso(path=None):
    return iso(np.load(path or f'{HERE_}/costs69.npz')['mean'])


def price(F, om, L, c69, mode='omega'):
    """HXQ cost for a law forecast F [n, layouts, widths]: omega_h F[h, Q9, w] (default) or c69 F[Q9] / F[HX]; then iso"""
    if mode == 'omega': return iso(om[:, None] * F[:, L.index('Q9'), :])
    return iso(c69 * F[:, L.index('Q9'), :] / np.maximum(F[:, L.index('HX'), :], 1e-30))


def plan(c):
    b = np.array([MENU[i] for i in dp(c)]); assert by(b) <= BUDGET
    return b


def main():
    p = argparse.ArgumentParser(); p.add_argument('fdir'); p.add_argument('law'); p.add_argument('out'); p.add_argument('--price', default='omega', choices=['omega', 'p69ratio'])
    p.add_argument('--plan-out', default=''); a = p.parse_args()
    ax = json.load(open(f'{a.fdir}/axes.json')); L, W = ax['layouts'], ax['widths']; assert W == MENU
    F = np.load(f'{a.fdir}/F_{a.law}.npy') if a.law != 'P69' else None; om = np.load(f'{a.fdir}/omega.npy')
    c69 = c69_iso()
    c = c69 if a.law == 'P69' else price(F, om, L, c69, a.price)
    b = plan(c); i0 = np.array([MENU.index(int(x)) for x in HX]); i1 = np.array([MENU.index(int(x)) for x in b]); ar = np.arange(n)
    mv = np.nonzero(b != HX)[0]
    res = dict(law=a.law, price=a.price, bytes=by(b), budget=BUDGET, slack=BUDGET - by(b), heads_moved=int(mv.size),
               up=int((b > HX).sum()), down=int((b < HX).sum()), cost_HX=float(c[ar, i0].sum()), cost_HXQ=float(c[ar, i1].sum()),
               layer_mean_bits_HX=[float(HX[j * 32:(j + 1) * 32].mean()) for j in range(24)], layer_mean_bits_HXQ=[float(b[j * 32:(j + 1) * 32].mean()) for j in range(24)],
               hist_HX={w: int((HX == w).sum()) for w in MENU}, hist_HXQ={w: int((b == w).sum()) for w in MENU},
               moves=[(int(h // 32), int(h % 32), int(HX[h]), int(b[h])) for h in mv])
    np.save(a.out.replace('.json', '') + '_bits_HXQ.npy', b)
    if a.plan_out:
        import torch, copy
        tm = torch.load('/SSD/actquant_rloop/E-0183/plans/HX1017.pt', map_location='cpu', weights_only=False); ks = sorted(tm['plan'])
        assert (np.concatenate([tm['plan'][k][0].numpy() for k in ks]).astype(int) == HX).all(), 'HX1017.pt widths != ledger input'
        e = copy.deepcopy(tm)
        for l, k in enumerate(ks): e['plan'][k] = (torch.tensor(b[l * 32:(l + 1) * 32], dtype=tm['plan'][k][0].dtype), tm['plan'][k][1])
        torch.save(e, a.plan_out); res['plan_sha256'] = hashlib.sha256(open(a.plan_out, 'rb').read()).hexdigest()
    json.dump(res, open(a.out, 'w'), indent=1, default=_jd); print(json.dumps({k: v for k, v in res.items() if k not in ('moves',)}, indent=1, default=_jd))


if __name__ == '__main__': main()
