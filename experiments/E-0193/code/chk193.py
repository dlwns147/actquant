"""chk193.py: value check of the 3 -> 2 bit narrowing (partner p2). At every layer switch: read the stored prefix before (3 bit), quantize it to 2 bit with an INDEPENDENT min-max rule over groups of 128
tokens (K: per channel along tokens; V: per token over groups of 128 of the head's channels), read the arena after, compare. Also the width the attention kernel is told (meta). Usage as brk193."""
import torch, brk193 as B
import engine98f as EF, score98 as S8
p0 = EF.EngineF._pack_rows; R = []


def ind(x, dim):
    x = x.float()
    if dim == 1: nk, n, D = x.shape; x = x.reshape(nk, n // 128, 128, D); d = 2
    else: nk, n, D = x.shape; x = x.reshape(nk, n, D // 128, 128); d = -1
    mx, mn = x.amax(d, keepdim=True), x.amin(d, keepdim=True); s = (mx - mn).clamp_min(1e-6) / 3
    y = ((x - mn) / s).round().clamp(0, 3) * s + mn
    return y.reshape(nk, n, D)


def pack(s, sl):
    W = []
    for r in range(EF.MF):
        if sl.items[r] is None: continue
        n = int(sl.lens[r]); d0 = sl.done.get(r, 0)
        if s._target(n) <= d0: continue
        for a, i in enumerate(s.att):
            st, un, cur = sl.rows[r][i]
            if S8.stage_of(n, un) > cur: Ly = sl.cache.layers[i]; W.append((r, a, i, d0, n, Ly.get(r, 'K', st[cur][0], st[cur][2], d0).clone(), Ly.get(r, 'V', st[cur][1], st[cur][2], d0).clone()))
    p0(s, sl)
    for r, a, i, d0, n, K, V in W:
        st, un, cur = sl.rows[r][i]; Ly = sl.cache.layers[i]; assert st[cur][0] == 2; f = lambda x, y: float((x - y).norm() / y.norm())
        K2 = Ly.get(r, 'K', 2, st[cur][2], d0).float(); V2 = Ly.get(r, 'V', 2, st[cur][2], d0).float(); m = [int(z) for z in sl.meta_h[a, r]]
        R.append((f(K2, ind(K, 1)), f(V2, ind(V, 2)), f(K2, K.float()), f(V2, V.float()))); print(f'[chk193] row {r} layer {i} n {n} stored {d0}: K vs independent {R[-1][0]:.2e} V {R[-1][1]:.2e} | change K {R[-1][2]:.3f} V {R[-1][3]:.3f} | meta {m}', flush=True)


EF.EngineF._pack_rows = pack
if __name__ == '__main__':
    B.BR.main(); print(f'[chk193] {len(R)} switches, worst K {max(x[0] for x in R):.2e} V {max(x[1] for x in R):.2e}', 'PASS' if len(R) == 32 and max(max(x[:2]) for x in R) < 0.02 else 'FAIL', flush=True)
