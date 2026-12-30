"""fill300.py (step 300): what the FILL write rule adds to state207.py (patched in place, not edited). A row's rule is meta.wr = 'each' (deployed, default) | 'fill'.
 ring     per layer the bytes the ledger charges for the queue (8 slots, 264 B a slot and value head; kern300.py): fk (once a key head), fv, fvs (FP16), fg (gate), fb (beta BF16); fn (uint8) pending writes a head, the one
          thing held beside them with the kept phase ph (1 + 4 B a head, 3,840 B a row: mk300f.py lowers a fill row's cap by it); push, fc, tb scratch. ae / af = X.at with -1 at the rows of the other rule, kept in step with X.at here
 rows     sync_rows before every step: a slot with another row gets fn = 0 (empty slots after the prompt; the prompt's codes are the join's, as deployed)
 convert  width step of a head of a fill row: the pending writes folded into the decoded matrix in torch (the recurrence of kern300), ONE encode by the deployed conversion's own encoder (state159b.encode, no second
          rounding), at phase TT - 1 as the deployed conversion ('fold' phase, default: kept phase, + 1 if anything was pending); slots empty, count 0. Rows of 'each' go to state207.convert untouched
 mat      decoded matrix at the head's own phase (phases()), for every torch reader of the stores (own_mat, the driver's xl_both)
 probe    (E300_CHK=1) layers 0 and 7: codes and scales of a fill row's head must not move in a step in which it neither folds nor is converted
"""
import os, types, numpy as np, torch

S = None


def on(state, rows):
    """state = the state207 module; rows = every row of the spec (which rules the run has to launch)"""
    global S, PHASE
    S = state; X = S.X; wr = {x['meta'].get('wr', 'each') for x in rows}
    named = {x['meta']['phase'] for x in rows if x['meta'].get('phase')}
    if PHASE is None and named: assert len(named) == 1, ('one phase setting a run', named); PHASE = named.pop()
    assert wr <= {'each', 'fill'}, ('meta.wr', wr)
    X.any_fill, X.any_each, X.types = 'fill' in wr, 'each' in wr, None
    X.probe_n = [0, 0, 0]
    alloc0, convert0, own0, finish0 = S.alloc, S.convert, S.own_mat, S.finish

    def alloc(ss, n):
        alloc0(ss, n); init(n, len(S.W.L), ss.dev)

    def convert(eng, sl, r, g, n, chk=False, tally=None, bad=None):
        if not (X.any_fill and X.fill[r]):
            e = convert0(eng, sl, r, g, n, chk=chk, tally=tally, bad=bad)
        else:
            e = convert_fill(eng, sl, r, g, n, chk, tally, bad)
        if X.any_fill:
            for j in {h // 32 for h in g[0]}: gates(j, r)
        return e

    def own_mat(P, r, j, t, loss=False):
        if not (X.any_fill and X.fill[r]): return own0(P, r, j, t, loss)
        at = X.at[j][r]; o = None
        for k in sorted(set(at.tolist())):
            L, d = P[k]; m = mat(L[j], d[j], r, j, t)
            o = m if o is None else torch.where((at == k)[:, None, None], m, o)
        return o

    def finish(out, p, la, want, path, kwant):
        bad = finish0(out, p, la, want, path, kwant)
        if X.any_fill:
            F = sum(int(f['fc'].sum()) for f in X.F); c = X.probe_n
            np.savez(out + '.s300.npz', rids=list(X.wr_of), wr=[X.wr_of[q] for q in X.wr_of], folds=F, probe=np.array(c), flushed=X.ev)
            print(f'[s300] FILL: rows each / fill {sum(v == "each" for v in X.wr_of.values())} / {sum(v == "fill" for v in X.wr_of.values())}; folds of single heads in the graph {F}; pending writes folded at width steps {X.ev}'
                  + (f'; heads looked at between folds {c[0]}, codes moved {c[1]}; heads that folded and moved {c[2]}' if os.environ.get('E300_CHK') == '1' else ''), flush=True)
            if c[1]: bad.append(('codes moved between folds', c))
        return bad

    S.alloc, S.convert, S.own_mat, S.finish = alloc, convert, own_mat, finish
    X.mat, X.sync_rows, X.wr_of = mat, sync_rows, {}
    if os.environ.get('E300_CHK') == '1' and X.any_fill: S.probe = probe
    print(f'[s300] write rules of this run: {sorted(wr)} (each = the stored matrix rounded at every write; fill = once in 9); dither phase of fill codes: {PHASE or "fold"}', flush=True)


PHASE = os.environ.get('E300_PHASE') or None      # dither phase of fill codes: 'fold' (default) = one step a fold, a stored counter (kern300.py, PH; 4 B a head) | 'write' = write number of the fold, not stored (KL +18 % at 2 bit). Else rows' meta.phase


def ph0():
    assert PHASE in (None, 'write', 'fold'), PHASE
    return -2 if PHASE == 'write' else -1


def phases(j, r, t):
    """phase the codes of the 32 heads of layer j, row r, were written with; t = TT - 1"""
    F = S.X.F[j]; ph = F['ph'][r]
    return torch.where(ph >= 0, ph, t - F['fn'][r].to(torch.int32))


def init(n, nl, dev):
    """ring, counters and gate tables of n slots; also used by test300.py"""
    X = S.X; H = 32
    z = lambda *s, t=torch.float32: torch.zeros(*s, dtype=t, device=dev)
    X.fill = [False] * n; X.rid = [None] * n; X.snap = {}
    if not X.any_fill: return
    tb = z(n, H, 128, 128)      # the fold's target, one for all layers: they run one after another
    HK = H // 2      # a key head a pair of value heads
    X.F = [dict(fk=z(n * 8 * HK * 128, t=torch.bfloat16), fv=z(n, 8, H, 128, t=torch.uint8), fvs=z(n, 8, H, t=torch.float16), fg=z(n, 8, H), fb=z(n, 8, H, t=torch.bfloat16),
                fn=z(n, H, t=torch.uint8), push=z(n, H, t=torch.int32), ph=torch.full((n, H), ph0(), dtype=torch.int32, device=dev), fc=z(n, H, t=torch.int32), tb=tb) for _ in range(nl)]
    held = sum(X.F[0][q].numel() * X.F[0][q].element_size() for q in ('fk', 'fv', 'fvs', 'fg', 'fb'))
    assert held == n * 8 * H * 264, ('the ring does not take the bytes the ledger charges', held / n, 8 * H * 264)
    X.ae = [a.clone() for a in X.at[:nl]]; X.af = [torch.full_like(a, -1) for a in X.at[:nl]]


def gates(j, r):
    X = S.X; a = X.at[j][r]; f = X.fill[r]
    X.ae[j][r] = torch.full_like(a, -1) if f else a
    X.af[j][r] = a if f else torch.full_like(a, -1)


def take(r, rule):
    """slot r holds a new row under rule"""
    X = S.X; X.fill[r] = rule == 'fill'
    if not X.any_fill: return
    for j, f in enumerate(X.F):
        f['fn'][r] = 0; f['ph'][r] = ph0(); gates(j, r)
    for q in [q for q in X.snap if q[0] == r]: del X.snap[q]


def sync_rows(sl):
    X = S.X
    for r, it in enumerate(sl.items):
        if it is None or it['x']['rid'] == X.rid[r]: continue
        X.rid[r] = it['x']['rid']; rule = it['x']['meta'].get('wr', 'each'); X.wr_of[X.rid[r]] = rule; take(r, rule)


def mat(L, d, r, j, t):
    """SW.mat of row r; t = TT - 1. A fill row's heads each at the phase their codes were written with"""
    X = S.X
    if not (X.any_fill and X.fill[r]): return S.SW.mat(L, d, r, j, t)
    ph = phases(j, r, t); o = None
    for p in sorted(set(ph.tolist())):
        m = S.SW.mat(L, d, r, j, int(p))
        o = m if o is None else torch.where((ph == p)[:, None, None], m, o)
    return o


def pending(M, j, r, heads, cnt):
    """M [n, 128, 128] stored matrices of heads (tensor) of row r + their cnt pending writes, oldest first: kern300's recurrence in torch. Between steps only (TT = the next write's count)"""
    X = S.X; F = X.F[j]; tt = int(S.d170.TT[r]); M = M.clone()
    if not int(cnt.max()): return M
    Hk = X.Hk; fk = F['fk'][:F['fn'].shape[0] * 8 * Hk * 128].view(-1, 8, Hk, 128)
    for age in range(int(cnt.max()), 0, -1):
        z = (cnt >= age).nonzero()[:, 0]; hs = heads[z]; p = (tt - age) % 8
        k = fk[r, p, hs // (32 // Hk)].float()
        if X.l2: k = k * (1.0 / torch.sqrt((k * k).sum(-1, keepdim=True) + 1e-6))
        a = torch.exp(F['fg'][r, p, hs])[:, None, None]; bk = F['fb'][r, p, hs].float()[:, None] * k
        v = F['fv'][r, p, hs].contiguous().view(torch.float8_e4m3fn).float() * F['fvs'][r, p, hs].float()[:, None]
        A = M[z]; M[z] = a * (A - bk[:, :, None] * torch.einsum('hk,hkv->hv', k, A)[:, None]) + bk[:, :, None] * v[:, None]
    return M


@torch.no_grad()
def convert_fill(eng, sl, r, g, n, chk=False, tally=None, bad=None):
    """state207.convert for a row of rule FILL; g = (heads, (width, [K a head, all 8])) -> relative squared error of the encodes"""
    X, W, SW, V2, QN = S.X, S.W, S.SW, S.V2, S.QN; raw, idx = S.raw, S.idx
    heads, (w, Kn) = g; assert set(Kn) == {8}, 'rule FILL has 8 slots at every head'
    to = 0 if w == 8 else 2 + X.wid.index(w); ss, st = eng.state_store, sl.state['S']; t = int(S.d170.TT[r]) - 1; by = {}; E = []; last = len(W.L) - 1; P = S.stores(st)
    T = None if to == 0 else X.M[to - 2]; B, D = P[to]; S0 = types.SimpleNamespace(L=B, stub=ss) if T is None else T
    for x in sorted(heads): by.setdefault(x // 32, []).append(x % 32)
    if r not in W.sw: W.sw[r] = dict(t=len(sl.items[r]['_gen']), w0=S.BN.S.writes.get(r, 0), E=None, rid=sl.items[r]['x']['rid'])
    W8 = lambda k, j, h: P[k][0][j].bits[h]
    for j, hs in by.items():
        F = X.F[j]; i = torch.tensor(hs, device=ss.dev); fr = X.at[j][r, i].tolist(); b = D[j]
        assert all(k != 1 and W8(to, j, h) < W8(k, j, h) for k, h in zip(fr, hs)) and (to == 0 or X.use[to - 2][j, hs].all()), ('a head goes down only', r, j, hs, fr, to)
        assert all(int(P[k][1][j]['mode'][r]) == 2 for k in fr) and int(b['mode'][r]) in (-1, 2)
        s = slice(None) if chk else slice(r, r + 1); k0 = r if chk else 0; old = [{q: raw(e[j][q][s]).clone() for q in ('codes', 'aux', *QN)} for _, e in P]
        cnt = F['fn'][r, i].long()
        XA = S.own_mat(P, r, j, t); XA[i] = pending(XA[i], j, r, i, cnt)
        te = [t] * len(hs)      # 'write' phase: one encode at TT - 1, the deployed conversion's, whatever was pending; 'fold': the kept phase, + 1 if anything was pending
        if PHASE != 'write': ph = phases(j, r, t)[i]; te = (ph + (cnt > 0)).tolist(); F['ph'][r, i] = torch.tensor(te, dtype=torch.int32, device=ss.dev)
        for tv in sorted(set(te)):      # one encode a phase
            hw = [h for h, q in zip(hs, te) if q == tv]
            co, au = S.encode(S0, XA, j, int(tv), ss.dev); ci, ai = idx(B[j], hw, ss.dev)
            if chk:
                Z = torch.zeros_like(XA); Z[hw] = XA[hw]; c2, a2 = S.encode(S0, Z, j, int(tv), ss.dev); ok = torch.equal(c2[ci], co[ci]) and torch.equal(raw(a2[ai]), raw(au[ai]))
                tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes', 0, ok); ok or bad.append(('conversion depends on other heads', r, j))
            b['codes'][r, ci] = co[ci]; b['aux'][r, ai] = au[ai]; p = old[to]; v = p['aux'].view(torch.float16); p['codes'][k0, ci] = co[ci]; v[k0, ai] = au[ai]
        T.cs[j][r, hs] = 0; T.st[j][r, hs] = 0      # a step down never goes to the first store
        ok = all(torch.equal(a[q], raw(e[j][q][s])) for a, (_, e) in zip(old, P) for q in a)
        if tally: tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes', 0, ok)
        ok or bad.append(('bytes of other heads moved', r, j, n))
        X.ev += int(cnt.sum()); F['fn'][r, i] = 0
        X.at[j][r, i] = to; b['mode'][r] = 2; X.arr[to, r, j, hs] = n
        for k in set(fr):
            if not bool((X.at[j][r] == k).any()): P[k][1][j]['mode'][r] = -1
        XB = mat(B[j], b, r, j, t); e = ((XB - XA).square().sum((1, 2)) / XA.square().sum((1, 2)).clamp_min(1e-30)).cpu().numpy(); X.err[to, r, j, hs] = e[hs]; E.append(e[hs])
        X.kp += [(r, n, 32 * j + h, w, 8) for h in hs]
    V2.U.pend[r] = S.own_mat(P, r, last, t, True); X.n0 += 1; return np.concatenate(E)


def probe(sl, live):
    """after a step: codes and scales of every head of a fill row, layers 0 and 7, against the step before"""
    X = S.X; st = sl.state['S']; P = S.stores(st)
    for r in live:
        if not X.fill[r] or sl.items[r] is None or sl.items[r]['x']['rid'] != X.rid[r]: continue
        for j in (0, 7):
            at = X.at[j][r].clone(); ff = X.F[j]['fn'][r] == 0; new = {}      # after a step: fn = 0 exactly where the head folded
            for k, (L, e) in enumerate(P):
                new[k] = (S.raw(e[j]['codes'][r]).clone(), S.raw(e[j]['aux'][r]).clone())
            q = X.snap.get((r, j))
            if q is not None:
                at0, old = q; moved = torch.zeros(32, dtype=torch.bool, device=at.device)
                for k, (L, e) in enumerate(P):
                    heads = L[j].heads
                    for z, size, width in ((0, 1, lambda h: (heads[h][1], heads[h][3])), (1, 2, lambda h: (heads[h][2], heads[h][4]))):
                        hid = torch.full((len(new[k][z]),), 32, dtype=torch.long, device=at.device)
                        for h in range(32): o, c = width(h); hid[o * size:(o + c) * size] = h
                        d = torch.zeros(33, device=at.device).index_add_(0, hid, (new[k][z] != old[k][z]).float())[:32]; moved |= (d > 0) & (at == k)
                same = at == at0
                X.probe_n[0] += int((same & ~ff).sum()); X.probe_n[1] += int((same & ~ff & moved).sum()); X.probe_n[2] += int((same & ff & moved).sum())
            X.snap[r, j] = (at, new)
