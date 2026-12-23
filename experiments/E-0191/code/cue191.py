"""cue191.py (E-0191 step 1b): swap only the probability MASS of a token set C inside r. h from h_src; not closing: with chance m = r_mu(C) of plan m_src the token comes from r_cond(. | C), else from r_cond(. | not C), cond = r_src.
m_src = r_src is exactly the h / r law of mix191. Edge: the cond plan keeps no token of the chosen branch -> the m_src plan's own conditional is used; neither has it cannot happen for the branch drawn (m > 0 or 1 - m > 0 there). Flag 8 = token from the cue branch, 16 = that fallback.
Run: E191_CUE=1 br191c.py (br191.py with this mixer). `python3 cue191.py` = CPU test."""
import numpy as np, torch
import mix191 as MX
F_CUE, F_CFALL = 8, 16


def branch(ri, rv, S):
    """r (ids, probs) -> mass of S, probs given S, probs given not S (zeros where empty)"""
    c = torch.isin(ri, S); a, b = rv * c, rv * ~c; m = a.sum(-1); return m, a, b


class CueMixer(MX.Mixer):
    def __init__(s, rows, *a, **k):
        super().__init__(rows, *a, **k); assert len({json_key(x['cue']) for x in rows if x['cue']}) <= 2
        s.ms = torch.tensor(['AB'.index(x['m_src']) for x in rows]); s.U3 = torch.stack([torch.rand(s.cap, 1, generator=torch.Generator().manual_seed(int(x['seed']) + 77), dtype=torch.float64) for x in rows])[..., 0]
        K = sorted({json_key(x['cue']) for x in rows}); s.sets = [torch.tensor(list(q)) for q in K]; s.which = torch.tensor([K.index(json_key(x['cue'])) for x in rows]); s.mrec = np.zeros((len(rows), s.cap), np.float32)

    @torch.no_grad()
    def step(s, lg, live):
        n = len(s.rows); L = lg.float().reshape(n, -1); lv = torch.zeros(n, dtype=torch.bool); lv[live] = True; assert [r for r in range(n) if not s.ended[r]] == list(live), 'live set differs from the mixer'
        at = s.n.clamp_max(s.cap - 1); u = s.U[s.ix, at]; uc = s.U3[s.ix, at]; ur = u[:, 1].to(L.device); lsm = torch.log_softmax(L, -1); ent = -(lsm.exp() * lsm).sum(-1)
        ids, pv, h, ri, rv, empty = MX.split(L, s.TE, s.K, s.TP); m = torch.zeros(n, dtype=torch.float64, device=L.device); ta = torch.zeros_like(m); tb = torch.zeros_like(m); wh = s.which.to(L.device)
        for j, S in enumerate(s.sets):
            q = wh == j
            if q.any(): a_, b_, c_ = branch(ri[q], rv[q], S.to(L.device)); m[q] = a_; ta[q] = torch.where(a_ > 0, MX.draw(ri[q], b_, ur[q]).double(), -1.); tb[q] = torch.where(c_.sum(-1) > 0, MX.draw(ri[q], c_, ur[q]).double(), -1.)
        mine = torch.stack([h, ta, MX.draw(ids, pv, ur).double(), empty.double(), torch.isfinite(ent).double(), tb, m], 1).cpu(); o = s.pair.gather(mine); assert bool(o[:, lv, 4].all()), 'non-finite logits'
        H, R, Q = o[s.hs, s.ix], o[s.rs, s.ix], o[s.ms, s.ix]; stop = ~s.closed & (u[:, 0] < H[:, 0]); cue = uc < Q[:, 6]; mine_, donor = torch.where(cue, R[:, 1], R[:, 5]), torch.where(cue, Q[:, 1], Q[:, 5]); cf = mine_ < 0; rest = torch.where(cf, donor, mine_)
        tk = torch.where(s.closed, R[:, 2], torch.where(stop, float(s.TE), rest)).long(); go = ~s.closed & ~stop; assert bool((tk[lv] >= 0).all()), 'empty branch in both plans'
        S_ = torch.stack([lsm[:, s.TE], h.float(), lsm.gather(1, tk.clamp_min(0).to(L.device)[:, None])[:, 0], ent], 1).cpu().numpy(); f = (stop * MX.F_H + (go & (R[:, 3] > 0)) * MX.F_FALL + s.closed * MX.F_POST + (go & cue) * F_CUE + (go & cf) * F_CFALL).numpy().astype(np.uint8)
        i = np.array(live); k = s.n[lv].numpy(); s.rec[i, k] = S_[i]; s.fl[i, k] = f[i]; s.mrec[i, k] = m.cpu().numpy()[i]; tk = torch.where(lv, tk, -1); s.closed |= lv & (tk == s.TE); s.n += lv; out = tk.tolist()
        for r in live: s.gen[r].append(out[r]); s.ended[r] = out[r] in s.stops or len(s.gen[r]) >= s.rows[r]['n_end']
        s.steps += 1; s.hash.update(tk.numpy().tobytes() + np.array(s.ended).tobytes())
        if s.steps % s.every == 0: s.check()
        return out

    def arrays(s): return dict(super().arrays(), m=np.concatenate([s.mrec[r, :len(g)] for r, g in enumerate(s.gen)]))


def json_key(c): return tuple(int(i) for i in c)


if __name__ == '__main__':
    class P0:                                       # two mixers in one process are impossible; replay: gather returns both plans computed here
        def __init__(p, lgs): p.l = lgs; p.other = None
    torch.manual_seed(0); V, N = 60, 60000; TE = 7; C = [3, 4, 5, 30, 31]; la, lb = torch.randn(1, V) * 2.2, torch.randn(1, V) * 2.2; la[0, 3] = 4.; lb[0, 4] = 4.5; la[0, TE] = 3.; lb[0, TE] = 2.
    def law(l): i, p, h, ri, rv, e = MX.split(l, TE); v = torch.zeros(V, dtype=torch.float64); v[ri[0]] = rv[0]; return float(h[0]), v
    (ha, ra), (hb, rb) = law(la), law(lb); inC = torch.zeros(V, dtype=torch.bool); inC[C] = True
    rows = [dict(seed=r, n_end=1, h_src='A', r_src=c, m_src=m, cue=C) for m, c in (('A', 'A'), ('A', 'B'), ('B', 'A'), ('B', 'B')) for r in range(N)]
    class Fake:
        def gather(p, t): p.calls = getattr(p, 'calls', []) + [t]; return torch.stack([p.first, t]) if hasattr(p, 'first') else torch.stack([t, t])
    f = Fake(); a = CueMixer(rows, f, TE, [59]); a.step(la.expand(4 * N, V).clone(), list(range(4 * N))); f.first = f.calls[0]; b = CueMixer(rows, f, TE, [59]); out = torch.tensor(b.step(lb.expand(4 * N, V).clone(), list(range(4 * N))))
    for j, (rm, rc) in enumerate(((ra, ra), (ra, rb), (rb, ra), (rb, rb))):
        m = rm[inC].sum(); want = torch.where(inC, m * rc / rc[inC].sum(), (1 - m) * rc / rc[~inC].sum()) * (1 - ha); want[TE] += ha; got = torch.bincount(out[j * N:(j + 1) * N], minlength=V) / N
        z = ((got - want).abs() / (want * (1 - want) / N).clamp_min(1e-9).sqrt())[want > 1e-4]; print(j, 'mass %.3f want %.3f' % (got[inC].sum(), want[inC].sum()), 'max z %.2f' % z.max(), 'outside support', float(got[want == 0].sum())); assert z.max() < 4.5 and got[want == 0].sum() == 0
    print('law ok')
