"""E-0128 p3 dp128: 2-D multiple-choice knapsack DP over the enc128 variables (numpy only, CPU, seconds).
Groups: 16 KV groups (attention layer l, K / V; width {4,3,2}; 4 heads share it) and 96 state groups (GDN layer j, head group g; width {fp32,16,8,6,4,2}, 8 heads).
Option = (KV B/token, state bytes, cost). Axes: KV axis = width sum S (f2 = 128 S + 512, exact, 33 values); state axis = group bytes / 2048 (exact for every width, 0..24576 bins).
Table T[S, b] = min summed cost with exactly (S, b), back-pointers per group. Groups are disjoint, so T[S, b] = Ckv[S] + Cst[b] (two filled DP tables, product = 2-D table);
the DP front = non-dominated (cost, f2, f3) = product of the two 1-D fronts, then re-checked with the enc128 ledger (true f3, all-fp32 special case).
Costs: --costs v0 : beta * kvcal121 (JSD, summed over the 4 heads of a group) + alpha * calib118 Eq.8 (summed over the 8 heads of a group), beta / alpha = fit121b.json.
       --costs <npz> : v1 file with kv[16,3] (widths 4,3,2) and st[96,6] (widths 32,16,8,6,4,2) = single-unit JSD deltas from A0.
usage: python3 dp128.py --kvcal kvcal.npz --out DIR [--costs v0|file.npz]   (lookup: python3 dp128.py --lookup DIR/front.npz)"""
import argparse, json, os, sys, time
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); import enc128 as E
HERE = os.path.dirname(os.path.abspath(__file__)); RES = os.path.join(HERE, '..', 'results')
U = 2048; GB = np.array([E.HG * E.HB[i] // U for i in range(6)], dtype=np.int64)       # group bytes / 2048 per option (fp32,16,8,6,4,2)
assert (E.HG * E.HB % U == 0).all()
NB = int(GB[0]) * E.NG * E.G


def costs_v0(calib, kvcal, fit):
    c = np.load(calib)['cost']; rank = E.load_rank(calib)                              # c [768,6] cols = widths 2,4,6,8,16,32
    k = np.load(kvcal)['cost']                                                          # [64,3] cols = widths 2,3,4 ; u = (l*4+h)*2+kv
    f = json.load(open(fit)); al, be = f['alpha'], f['beta']
    kv = np.zeros((16, 3))                                                              # option i = E.KVB[i] = 4,3,2 -> kvcal col 2,1,0
    for l in range(E.NL):
        for t in range(2):
            for i in range(3): kv[2 * l + t, i] = sum(k[(l * 4 + h) * 2 + t, 2 - i] for h in range(4))
    st = np.zeros((96, 6)); cc = c.reshape(E.NG, E.NH, 6)
    for j in range(E.NG):
        for g in range(E.G):
            hs = rank[j, g * E.HG:(g + 1) * E.HG]
            for i in range(6): st[4 * j + g, i] = cc[j, hs, 5 - i].sum()                # option i = SWL[i] -> calib col 5-i
    return be * kv, al * st, dict(alpha=al, beta=be, kv_raw=kv, st_raw=st)


def dp_table(cost, wt, nbin):
    """cost [G, K] ; wt [G, K] int bins -> T [nbin+1] (min cost with exactly that many bins; inf if unreachable), back [G, nbin+1] int8 (option chosen by group G-1..0 layout)."""
    G, K = cost.shape; T = np.full(nbin + 1, np.inf); T[0] = 0.0; back = np.full((G, nbin + 1), -1, dtype=np.int8)
    for g in range(G):
        N = np.full(nbin + 1, np.inf); bk = np.full(nbin + 1, -1, dtype=np.int8)
        for o in range(K):
            w = int(wt[g, o]); cand = np.full(nbin + 1, np.inf); cand[w:] = T[:nbin + 1 - w] + cost[g, o]
            m = cand < N; N[m] = cand[m]; bk[m] = o
        T = N; back[g] = bk
    return T, back


def trace(back, wt, b):
    G = back.shape[0]; x = np.zeros(G, dtype=int)
    for g in range(G - 1, -1, -1):
        o = int(back[g, b]); x[g] = o; b -= int(wt[g, o])
    assert b == 0; return x


def front1d(T):
    """strictly improving (as bins grow) points of T, cumulative min over 'at most' semantics: bins ascending, keep if cost < all cheaper-bin costs."""
    idx = []; best = np.inf
    for b in range(len(T)):
        if T[b] < best - 1e-18: idx.append(b); best = T[b]
    return np.array(idx)


def run(ckv, cst, rank, out):
    t0 = time.time(); wkv = np.tile(np.array([4, 3, 2]), (16, 1)); S0 = 32; nS = 32
    Tk, Bk = dp_table(ckv, wkv, 64); Ts, Bs = dp_table(cst, np.tile(GB, (96, 1)), NB)    # Tk indexed by width sum 0..64 (valid 32..64)
    Sv = np.arange(32, 65); fk = [S for S in Sv if np.isfinite(Tk[S])]
    # KV axis: f2 = 128 S + 512 grows with S, cost shrinks with S: front over *ascending bytes* -> keep S if cost < cost of all smaller S
    kvT = np.full(65, np.inf); kvT[32:] = Tk[32:]; ik = front1d(kvT)
    ist = front1d(Ts)
    Sa, Ba = np.meshgrid(ik, ist, indexing='ij'); Sa = Sa.ravel(); Ba = Ba.ravel(); cost = Tk[Sa] + Ts[Ba]; sec_dp = time.time() - t0
    f2 = 128 * Sa + 512
    base = E.f3(np.ones(E.NX, int)) - int(E.HG * E.HB[1]) * 96                          # = queue + scratch + conv (+ 4 NG) : f3 = base + 2048 b  (b > NB-case: all fp32 = FP32 + CONV)
    f3 = base + 2048 * Ba; fp = Ba == NB; f3[fp] = E.FP32 + E.CONV
    # all-fp32 state has no queue -> true f3 is lower for those points: drop points they dominate (same / lower f2, same / lower f3, cost <=)
    keep = np.ones(len(cost), bool)
    for i in np.where(fp)[0]:
        dom = (f2 >= f2[i]) & (f3 >= f3[i]) & (cost >= cost[i]) & ((f2 > f2[i]) | (f3 > f3[i]) | (cost > cost[i])); keep &= ~dom
    sel = np.where(keep)[0]; return dict(S=Sa[sel], b=Ba[sel], f2=f2[sel], f3=f3[sel], cost=cost[sel], n_before=len(cost), sec_dp=sec_dp, sec=time.time() - t0, n_kv_front=len(ik), n_st_front=len(ist), Bk=Bk, Bs=Bs, wkv=wkv)


def X_of(r, i):
    return np.concatenate([trace(r['Bk'], r['wkv'], int(r['S'][i])), trace(r['Bs'], np.tile(GB, (96, 1)), int(r['b'][i]))])


def add_total(L): return E.RING + E.up(L)


def lookup(fr, M_mb, L, B=1):
    cap = M_mb * 1e6 / B; tot = fr['f3'] + E.RING + E.up(L) * fr['f2'] + E.QRING + E.STAGE; ok = np.where(tot <= cap)[0]
    if len(ok) == 0: return None
    i = ok[np.argmin(fr['cost'][ok])]; return i, float(tot[i])


def describe(x):
    kb = [E.KVB[v] for v in x[0:16:2]]; vb = [E.KVB[v] for v in x[1:16:2]]; h = [int(sum(1 for v in x[16:] if v == i)) for i in range(6)]
    return f"K {sum(kb)/8:.2f} / V {sum(vb)/8:.2f}; groups fp32/16/8/6/4/2 = {'/'.join(map(str, h))}"


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--out', required=True); ap.add_argument('--costs', default='v0'); ap.add_argument('--kvcal'); ap.add_argument('--n_plans', type=int, default=40)
    ap.add_argument('--calib', default=os.path.join(RES, 'calib128.npz')); ap.add_argument('--fit', default=os.path.join(HERE, '..', '..', 'E-0121', 'results', 'anchors', 'fit121b.json'))
    ap.add_argument('--res', default=os.path.join(HERE, 'reservation.json'))
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True); E.set_ring(a.res); rank = E.load_rank(a.calib)
    if a.costs == 'v0': ckv, cst, raw = costs_v0(a.calib, a.kvcal, a.fit); meta = dict(costs='v0', alpha=raw['alpha'], beta=raw['beta'])
    else: z = np.load(a.costs); ckv, cst = z['kv'], z['st']; meta = dict(costs=a.costs)
    r = run(ckv, cst, rank, a.out); meta.update({k: r[k] for k in ('n_before', 'sec_dp', 'sec', 'n_kv_front', 'n_st_front')}); meta['n_front'] = len(r['cost'])
    np.savez(os.path.join(a.out, 'front.npz'), S=r['S'], b=r['b'], f2=r['f2'], f3=r['f3'], cost=r['cost'])
    json.dump(meta, open(os.path.join(a.out, 'meta.json'), 'w'), indent=1)
    # plan json per front point, spread over cost (evenly in index of the front sorted by f3 + 8K*f2) + all lookup picks
    sel = set(); o = np.argsort(r['f3'] + 8192 * r['f2']); sel.update(o[np.linspace(0, len(o) - 1, a.n_plans).astype(int)].tolist())
    picks = {}
    for M in (96, 128, 160, 192):
        for L in (4096, 8192, 16384):
            p = lookup(r, M, L)
            if p: sel.add(int(p[0])); picks[f'{M}_{L}'] = int(p[0])
    os.makedirs(os.path.join(a.out, 'plans'), exist_ok=True)
    for i in sorted(sel):
        d = E.plan_json(X_of(r, i), rank); d.update(cost=float(r['cost'][i]), idx=int(i), id=f'fp{i:06d}'); assert d['f2'] == r['f2'][i] and d['f3'] == r['f3'][i]
        json.dump(d, open(os.path.join(a.out, 'plans', f'fp{i:06d}.json'), 'w'))
    json.dump(picks, open(os.path.join(a.out, 'picks.json'), 'w'))
    print(f"{meta['costs']}: DP {r['sec_dp']:.2f}s total {r['sec']:.2f}s; KV front {r['n_kv_front']}, state front {r['n_st_front']}, product {r['n_before']} -> 3-D front {len(r['cost'])}; plans written {len(sel)}")
    print('| M MB | L | pred cost (JSD) | KV MB | state MB | total MB | plan |'); print('|---|---|---|---|---|---|---|')
    for M in (96, 128, 160, 192):
        for L in (4096, 8192, 16384):
            p = lookup(r, M, L)
            if not p: print(f'| {M} | {L} | infeasible | | | | |'); continue
            i, t = p; kv = E.RING + E.up(L) * r['f2'][i]
            print(f"| {M} | {L} | {r['cost'][i]:.3e} | {kv/1e6:.2f} | {r['f3'][i]/1e6:.2f} | {t/1e6:.2f} | {describe(X_of(r, i))} |")
