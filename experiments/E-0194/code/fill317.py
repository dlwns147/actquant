"""fill317.py (step 317 e): what a WRITE PERIOD A STATE HEAD adds to fill300.py (patched in memory, not edited). A fill row's head has slots in {0, 1, 3, 8} (P = slots + 1), in the table 'v': [[width, slots, heads]].
 F['pn'] [rows, 32] uint8 a layer = P, 9 for a new row (kern317.py reads it). The ring keeps its 8 slots; the ledger (joint317.py) charges what the slots of a pair take
 convert   a step of a head of a fill row: fewer bits (slots up or down): the pending writes folded and encoded once, as fill300.convert_fill; the same bits with fewer slots: nothing is encoded, the next write folds what is pending
           (until then the ring holds more entries of that head than its new slots are charged for: at most one write)
 X.kq      of a fill row's head = its slots, as state207.ok reads the ledger's K; ok() of a fill row does not look at the deployed queue (the rule does not use it), it holds P = kq + 1 instead
 OUT.s317.npz: steps [n, 5] (width before, slots before, width, slots, writes pending) of the fill rows
patch()  the module globals of fill300 / kern300 (also test317.py)     on(state, rows)  after fill300.on / exact300.on: patch at the engine's build, ok(), finish()"""
import types, numpy as np, torch
import fill300

SLOTS = (0, 1, 3, 8)
DONE = []
STEPS = []


def patch():
    """the FILL rule with a period a head in place of fill300's / kern300's; once a process"""
    if DONE: return
    import kern300, kern317
    DONE.append((fill300.init, fill300.take, fill300.convert_fill, kern300.launches, kern317.launches))      # test317 goes back and forth
    init0, take0 = fill300.init, fill300.take

    def init(n, nl, dev):
        init0(n, nl, dev)
        X = fill300.S.X
        if X.any_fill:
            for f in X.F: f['pn'] = torch.full((n, 32), 9, dtype=torch.uint8, device=dev)

    def take(r, rule):
        take0(r, rule)
        X = fill300.S.X
        if X.any_fill:
            for f in X.F: f['pn'][r] = 9

    fill300.init, fill300.take, fill300.convert_fill = init, take, convert_fill
    kern300.launches = kern317.launches      # fuse300 calls kern300.launches by name at every launch
    print('[s317] kern317.py in place of kern300.py: a write period a state head (slots 0 / 1 / 3 / 8)', flush=True)


def on(state, rows):
    """state = the state207 module; rows = every row of the spec"""
    X = state.X
    if not X.any_fill: return
    assert fill300.PHASE in (None, 'fold'), ('a period a head has the dither phase \'fold\' only', fill300.PHASE)
    alloc0, ok0, finish0 = state.alloc, state.ok, state.finish

    def alloc(ss, n):
        patch()      # before fill300.init (inside alloc0) and before the graph is captured
        STEPS.clear()
        alloc0(ss, n)

    def ok(sl, r, at):
        if not X.fill[r]: return ok0(sl, r, at)
        at = np.asarray(at)
        if not state._ok(sl, r, at % 16): return False
        for j in range(24):
            k = X.kq[j][r]
            if not (k.cpu().numpy() == at[j] // 16).all() or not torch.equal(X.F[j]['pn'][r].to(torch.int32), k + 1): return False
        return True

    def finish(out, p, la, want, path, kwant):
        bad = finish0(out, p, la, want, path, kwant)
        a = np.array(STEPS, int).reshape(-1, 5)
        same = a[:, 0] == a[:, 2]
        np.savez_compressed(out + '.s317.npz', steps=a)
        print(f'[s317] steps of heads of fill rows {len(a)}: fewer bits {int((~same).sum())} (slots up {int((a[~same, 3] > a[~same, 1]).sum())}), slots only {int(same.sum())} '
              f'(with more writes pending than the new slots {int((a[same, 4] > a[same, 3]).sum())}); steps to 0 / 1 / 3 / 8 slots {[int((a[:, 3] == s).sum()) for s in SLOTS]}', flush=True)
        return bad

    state.alloc, state.ok, state.finish = alloc, ok, finish
    import os, inspect
    if os.environ.get('E317_ALL') == '1' and hasattr(state, 'probe'):      # fill300.probe in every layer, not 0 and 7 only
        t = inspect.getsource(fill300.probe); assert t.count('for j in (0, 7):') == 1
        g = dict(vars(fill300)); exec(t.replace('for j in (0, 7):', 'for j in range(24):'), g); state.probe = g['probe']; print('[s317] fold probe on in all 24 layers', flush=True)


@torch.no_grad()
def convert_fill(eng, sl, r, g, n, chk=False, tally=None, bad=None):
    """state207.convert for a row of rule FILL; g = (heads, (width, [slots a head])) -> relative squared error of the encodes (heads whose codes are not touched: 0)"""
    S = fill300.S; X, W, V2, QN = S.X, S.W, S.V2, S.QN; raw, idx = S.raw, S.idx
    heads, (w, Kn) = g; assert set(Kn) <= set(SLOTS), ('slots of a head', sorted(set(Kn))); Kof = dict(zip(heads, Kn))
    to = 0 if w == 8 else 2 + X.wid.index(w); ss, st = eng.state_store, sl.state['S']; t = int(S.d170.TT[r]) - 1; by = {}; E = []; last = len(W.L) - 1; P = S.stores(st)
    T = None if to == 0 else X.M[to - 2]; B, D = P[to]; S0 = types.SimpleNamespace(L=B, stub=ss) if T is None else T
    for x in sorted(heads): by.setdefault(x // 32, []).append(x % 32)
    if r not in W.sw: W.sw[r] = dict(t=len(sl.items[r]['_gen']), w0=S.BN.S.writes.get(r, 0), E=None, rid=sl.items[r]['x']['rid'])
    W8 = lambda k, j, h: P[k][0][j].bits[h]
    width = lambda k: 8 if k == 0 else X.wid[k - 2]
    for j, hs in by.items():
        F = X.F[j]; i = torch.tensor(hs, device=ss.dev); fr = X.at[j][r, i].tolist(); K0 = X.kq[j][r, i].tolist(); K1 = [Kof[32 * j + h] for h in hs]
        mv = [h for h, k in zip(hs, fr) if k != to]; mfr = [k for k in fr if k != to]
        assert all(k != 1 and W8(to, j, h) < W8(k, j, h) for h, k in zip(mv, mfr)) and (to == 0 or all(X.use[to - 2][j, h] for h in mv)), ('a head goes down only', r, j, hs, fr, to)
        assert all(q < p for k, p, q in zip(fr, K0, K1) if k == to), ('a head that keeps its bits loses slots', r, j, hs, fr, K0, K1)
        assert all(int(P[k][1][j]['mode'][r]) == 2 for k in fr)
        pend = F['fn'][r, i].tolist(); STEPS.extend((width(k), p, w, q, c) for k, p, q, c in zip(fr, K0, K1, pend))
        e_j = np.zeros(len(hs))
        if mv:
            b = D[j]; assert int(b['mode'][r]) in (-1, 2)
            im = torch.tensor(mv, device=ss.dev)
            s = slice(None) if chk else slice(r, r + 1); k0 = r if chk else 0; old = [{q: raw(e[j][q][s]).clone() for q in ('codes', 'aux', *QN)} for _, e in P]
            cnt = F['fn'][r, im].long()
            XA = S.own_mat(P, r, j, t); XA[im] = fill300.pending(XA[im], j, r, im, cnt)
            ph = fill300.phases(j, r, t)[im]; te = (ph + (cnt > 0)).tolist(); F['ph'][r, im] = torch.tensor(te, dtype=torch.int32, device=ss.dev)      # the kept phase, + 1 if anything was pending
            for tv in sorted(set(te)):      # one encode a phase
                hw = [h for h, q in zip(mv, te) if q == tv]
                co, au = S.encode(S0, XA, j, int(tv), ss.dev); ci, ai = idx(B[j], hw, ss.dev)
                if chk:
                    Z = torch.zeros_like(XA); Z[hw] = XA[hw]; c2, a2 = S.encode(S0, Z, j, int(tv), ss.dev); ok = torch.equal(c2[ci], co[ci]) and torch.equal(raw(a2[ai]), raw(au[ai]))
                    tally('state head: codes = those of the whole conversion, whatever the other heads hold, bytes', 0, ok); ok or bad.append(('conversion depends on other heads', r, j))
                b['codes'][r, ci] = co[ci]; b['aux'][r, ai] = au[ai]; p = old[to]; v = p['aux'].view(torch.float16); p['codes'][k0, ci] = co[ci]; v[k0, ai] = au[ai]
            T.cs[j][r, mv] = 0; T.st[j][r, mv] = 0      # a step down never goes to the first store
            ok = all(torch.equal(a[q], raw(e[j][q][s])) for a, (_, e) in zip(old, P) for q in a)
            if tally: tally('state heads left alone at a conversion, and all other rows = before; the other stores not written, bytes', 0, ok)
            ok or bad.append(('bytes of other heads moved', r, j, n))
            X.ev += int(cnt.sum()); F['fn'][r, im] = 0
            X.at[j][r, im] = to; b['mode'][r] = 2; X.arr[to, r, j, mv] = n
            for k in set(mfr):
                if not bool((X.at[j][r] == k).any()): P[k][1][j]['mode'][r] = -1
            XB = fill300.mat(B[j], b, r, j, t); e = ((XB - XA).square().sum((1, 2)) / XA.square().sum((1, 2)).clamp_min(1e-30)).cpu().numpy(); X.err[to, r, j, mv] = e[mv]
            e_j = np.array([e[h] if h in mv else 0. for h in hs])
        X.kq[j][r, i] = torch.tensor(K1, dtype=torch.int32, device=ss.dev); F['pn'][r, i] = torch.tensor([q + 1 for q in K1], dtype=torch.uint8, device=ss.dev)
        E.append(e_j)
        X.kp += [(r, n, 32 * j + h, w, q) for h, q in zip(hs, K1)]
    V2.U.pend[r] = S.own_mat(P, r, last, t, True); X.n0 += 1; return np.concatenate(E)

