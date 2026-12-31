"""xkv339.py (step 339): EXACT-KV rows (meta.xkv) under the free-generation driver, beside coded rows; put in by refill339.py, which calls on() from the driver's install(). Nothing existing is edited: names of the
loaded modules pkv179k / attn179k and the driver's sdpa are wrapped. A batch without an xkv row is left as it is (nothing wrapped).
 store    one BF16 arena a layer and role for all slots, the layout of the engine's own second arena (K [H, D, T2], V [H, T2, D]); an xkv row has NO page in the packed store (pools sized without it)
 join     the prompt's blocks as the engine hands them (BF16, Hadamard basis, sign pattern of KVSIGN as in every arm) are copied; no code function
 block    when a block of 128 closes, K and V of it are copied from the ring; V never leaves the ring as a code (leave() is not told of the row)
 attend   the packed kernel gets done = 0 for the row, the engine's own split kernel (attn126c, width 16 = BF16) writes the same partials from the arena; ring and merge as for every row
 prompt   attention of the prompt in pieces of 128 on the exact k, v (no rotation, no code)
 ledger   charged as the coded 4-bit row it replaces (the spec's cap is never reached): these rows are OVER their real bytes, reference only
CHECKS (they raise or end the run with FAIL), one xkv row at a time, attention layer 0, the next one when its row has left:
   ref = the values as written (prompt: what the join was given; later: the ring, copied right after the step that wrote the token)
   every closed block: arena = ref, bit for bit (the whole prefix)      every step: the V token that left the 128 newest is still ref in the ring (no decoded value put in its place)
   steps 1, 2 and every 499th: attn179k.attend on noisy recent keys against a dense softmax in torch over arena + ring (rel. error < .02)
   all xkv rows, every step: no page and no byte of the packed store
 OUT.x339.npz: rids, counts. The exact-STATE checks are exact300.py's; after() calls its probe (one row, its first 400 steps)"""
import numpy as np, torch

BF = torch.bfloat16
H, D, W = 4, 256, 256      # KV heads a layer, head dimension, ring slots


class X:
    g = None; on = False; arena = None; isx = None; chk = None; step = 0
    n = dict(prompts=0, blocks=0, ring=0, looks=0); err = 0.0


def isex(r):
    return bool(X.g['J'].rows[r]['meta'].get('xkv'))


def bits(a, b):
    return a.shape == b.shape and torch.equal(a.contiguous().view(torch.int16), b.contiguous().view(torch.int16))


def view(l, r, o):
    """arena of layer place l, row r, role o (0 = K, 1 = V): K [H, D, T2], V [H, T2, D]"""
    a = X.arena[l][o][r].view(BF); T = X.g['J'].T2
    return a.view(H, D, T) if o == 0 else a.view(H, T, D)


def put(l, r, o, t0, Y):
    """Y [H, n, D] BF16 -> tokens t0 .. of the arena"""
    assert Y.dtype == BF, ('a value written to the exact arena is not BF16', Y.dtype)
    t = slice(t0, t0 + Y.shape[1])
    if o == 0: view(l, r, 0)[:, :, t] = Y.transpose(1, 2)
    else: view(l, r, 1)[:, t] = Y


def take(l, r, o, a, b):
    """[H, b - a, D] tokens a .. b - 1"""
    return view(l, r, 0)[:, :, a:b].transpose(1, 2) if o == 0 else view(l, r, 1)[:, a:b]


def fail(*what):
    raise AssertionError(('[x339]',) + what)


def after(g, sl):
    """after a whole step (outside the captured graph)"""
    S = g['S158']; live = [r for r, it in enumerate(sl.items) if it is not None]; X.step += 1
    if hasattr(S.X, 'eprobe'):      # exact state: exact300's probe for ONE row (its syncs are too many for all of them; encodes of all exact rows are counted in the graph)
        E = S.X.est
        if E['twin'] < 400:
            q = [r for r in live if S.X.ex.get(r) and (E['twinrow'] is None or S.X.erid[r] == E['twinrow'])]
            q and S.X.eprobe(sl, q[:1])
    c = X.chk
    if c is not None and c['r'] in live and sl.items[c['r']]['x']['rid'] == c['rid'] and (X.step % 499 == 0 or c['looked'] < 2): look(g, sl, c)


@torch.no_grad()
def look(g, sl, c):
    """the decode attention of layer 0 as the engine calls it, on noisy recent keys, against dense torch over the exact values"""
    import attn179k
    J = g['J']; eng = X.eng; i = eng.att[0]; Ly = sl.cache.layers[i]; r = c['r']; N = len(sl.items)
    n = [int(sl.lens[q]) if sl.items[q] is not None else 0 for q in range(N)]
    done = torch.tensor([sl.done.get(q, 0) if n[q] else 0 for q in range(N)], device=eng.dev); lens = torch.tensor(n, device=eng.dev)
    gen = torch.Generator(device=eng.dev).manual_seed(339 + X.step)
    q = torch.stack([Ly.wk[s][:, [(n[s] - 1 - k) % W for k in range(4)]].float().reshape(16, D) for s in range(N)])
    q = q + q.std((1, 2), keepdim=True) * .3 * torch.randn(q.shape, generator=gen, device=eng.dev)
    sc, nsp = J.arg[i]; o = attn179k.attend(g, q, Ly, done, lens, sc, nsp)
    d = int(done[r]); p = torch.arange(d, n[r] + 1, device=eng.dev) % W
    k, v = (torch.cat([take(0, r, z, 0, d).float(), w[r][:, p].float()], 1) for z, w in ((0, Ly.wk), (1, Ly.wv)))
    y = (torch.softmax(q[r].view(H, 4, D) @ k.transpose(1, 2) * sc, -1) @ v).reshape(16, D)
    e = float((o[r].float() - y).norm() / y.norm().clamp_min(1e-30)); c['looked'] += 1; X.n['looks'] += 1; X.err = max(X.err, e)
    if not e < .02: fail('attention of an exact row is not the dense attention over its exact values', c['rid'], n[r], d, e)


def on(g):
    """from the driver's install(); g = the driver's globals"""
    if X.on: return
    flags = [bool(x['meta'].get('xkv')) for x in g['SPEC']['rows']]
    if not any(flags): return
    import pkv179k as PK, attn179k, win179 as W9
    X.g, X.on = g, True
    assert all(len(x['prompt_ids']) >= 128 for x, f in zip(g['SPEC']['rows'], flags) if f), 'an exact-KV row needs a prompt of at least one block'
    make0, cap0, join0, new0, leave0, same0, finish0 = PK.make, PK.capacity, PK.join, PK.new, PK.leave, PK.same, PK.finish
    get0, reset0, split0, sdpa0 = PK.Store.get, PK.Store.reset, attn179k.split, g['sdpa']

    def make(G, eng, rows):
        R = G['RF'].rows
        assert [bool(x['meta'].get('xkv')) for x in R] == flags, 'the rows of the spec are not those of the run'
        PK.capacity = lambda ns, slots: cap0([x * 0 if f else x for x, f in zip(ns, flags)], slots)      # no pages for exact rows
        try: st = make0(G, eng, rows)
        finally: PK.capacity = cap0
        J, MF, AC = G['J'], G['EF'].MF, G['AC']
        X.eng, X.li = eng, st.li
        X.arena = [[torch.zeros(MF, H * D * J.T2 * 2, dtype=torch.uint8, device=eng.dev) for _ in 'KV'] for _ in eng.att]
        X.isx = torch.zeros(MF, dtype=torch.bool, device=eng.dev)
        assert 512 * AC.NWARP == attn179k.SPL, ('parts of the two split kernels differ', AC.NWARP, attn179k.SPL)
        AC.mod()      # compiled before the step is captured
        print(f'[x339] {sum(flags)} of {len(flags)} rows keep the exact KV (BF16); arena {MF} slots x {J.T2} tokens = {len(eng.att) * 2 * MF * H * D * J.T2 * 2 / 2**30:.2f} GiB', flush=True)
        return st

    def join(Ly, i, r, role, T, p, j, chk):
        if not isex(r): return join0(Ly, i, r, role, T, p, j, chk)
        st = g['J'].ov; l = st.li[i]; o = 'KV'.index(role); st.lay[i] = Ly; X.isx[r] = True; n = 128 * (p // 128); rid = g['J'].rows[r]['rid']
        assert T.dtype == BF and T.shape == (H, n, D), ('prompt blocks', T.dtype, tuple(T.shape))
        put(l, r, o, 0, T)
        if o == 1: Ly.wv[PK.ring(r, n // 128 - 1)] = T[:, n - 128:]
        c = X.chk
        if l == 0 and (c is None or g['J'].rows[c['r']]['rid'] != c['rid']) and o == 0:
            X.chk = c = dict(r=r, rid=rid, ref=torch.zeros(2, H, g['J'].T2, D, dtype=BF, device=T.device), have=0, looked=0)
        if l == 0 and c['r'] == r and c['rid'] == rid:
            c['ref'][o, :, :n] = T; c['have'] = n
            if o == 1: X.n['prompts'] += 1

    def watch(s, sl, r, n):
        """the check row after a step: what that step wrote is taken from the ring; the V token that left the window must be untouched"""
        c = X.chk; y = sl.cache.layers[s.att[0]]
        if n > c['have']:
            assert n - c['have'] <= W, ('tokens of the check row were overwritten in the ring before they were copied', n, c['have'])
            p = torch.arange(c['have'], n, device=s.dev) % W
            c['ref'][0, :, c['have']:n] = y.wk[r][:, p]; c['ref'][1, :, c['have']:n] = y.wv[r][:, p]; c['have'] = n
        if n > 128:
            X.n['ring'] += 1
            if not bits(y.wv[r][:, (n - 129) % W], c['ref'][1, :, n - 129]): fail('a V token of an exact row was changed when it left the window', c['rid'], n)

    def leave(s, sl):
        J = g['J']; full = J.led; c = X.chk
        for r, L in full.items():
            if sl.items[r] is None or not isex(r): continue
            L.nc = n = int(sl.lens[r])
            if c is not None and c['r'] == r and sl.items[r]['x']['rid'] == c['rid']: watch(s, sl, r, n)
        J.led = {r: L for r, L in full.items() if not isex(r)}
        try: leave0(s, sl)
        finally: J.led = full
        J.ov.lay = W9.S.lay = sl.cache.layers

    def new(s, sl, r, k, a1, p, L, chk):
        if not isex(r): return new0(s, sl, r, k, a1, p, L, chk)
        assert a1 == k + 1 and L.nc == 128 * a1, (r, k, a1, L.nc)
        ev, L.ev = L.ev, []
        assert not ev, ('a width step of an exact-KV row', r, ev)
        for i in s.att:
            y = sl.cache.layers[i]
            for o, w in enumerate((y.wk, y.wv)): put(X.li[i], r, o, 128 * k, w[r][:, p])
        c = X.chk
        if c is not None and c['r'] == r and sl.items[r]['x']['rid'] == c['rid']:
            n = 128 * a1
            for o in (0, 1):
                if not bits(take(0, r, o, 0, n), c['ref'][o, :, :n]): fail('a closed block of an exact row is not what was written', c['rid'], 'KV'[o], n)
            X.n['blocks'] += 1

    def same(J, r, L):
        if not isex(r): return same0(J, r, L)
        st = J.ov
        if st.by[r] or st.n[:, r].any(): fail('an exact-KV row holds pages of the packed store', J.rows[r]['rid'], int(st.by[r]))

    def get(s, role, i, r, a, b):
        if not isex(r): return get0(s, role, i, r, a, b)
        return take(s.li[i], r, 'KV'.index(role), 128 * a, 128 * max(a, b))

    def reset(s, r):
        reset0(s, r)
        for q in X.arena:
            for a in q: a[r] = 0
        X.isx[r] = False

    def split(st, a, wv, qf, done, MO, LO, OO, sc, nst, nsp):
        """coded rows from the pages (done = 0 for exact ones), exact rows from the arena into the same partials; each kernel returns before writing for a row with done = 0"""
        N = len(done); e = X.isx[:N]
        split0(st, a, wv, qf, done * (~e), MO, LO, OO, sc, nst, nsp)
        J = g['J']; ak, av = X.arena[a]
        g['KN']['split'](qf, ak[:N], av[:N], J.meta2[:N], done * e, MO, LO, OO, sc, nst, nsp)

    def sdpa(prev):
        base = sdpa0(prev)

        def fn(module, q, k, v, mask, scaling=None, **kw):
            CK = g['chunk169'].CK; r = W9.S.pr
            if not CK['on'] or q.shape[2] <= 1 or r is None or not isex(r): return base(module, q, k, v, mask, scaling=scaling, **kw)
            import torch.nn.functional as F
            assert q.shape[0] == 1 and CK['on'] == 128
            T = q.shape[2]; o = []; W9.S.sg += 1
            for s0 in range(0, T, 128):
                e = min(T, s0 + 128); m = torch.arange(e, device=q.device)[None] <= (s0 + torch.arange(e - s0, device=q.device))[:, None]
                o.append(F.scaled_dot_product_attention(q[:, :, s0:e], k[:, :, :e], v[:, :, :e], attn_mask=m, scale=scaling, enable_gqa=True))
            return torch.cat(o, 2).transpose(1, 2).contiguous(), None
        return fn

    def finish(out):
        finish0(out)
        J = g['J']; rids = [x['rid'] for x in J.rows if x['meta'].get('xkv')]
        np.savez(out + '.x339.npz', rids=rids, err=X.err, **X.n)
        print(f'[x339] exact-KV rows {len(rids)}: check rows\' prompts {X.n["prompts"]}, closings at which arena = values written (bit for bit) {X.n["blocks"]}, '
              f'V tokens found untouched after leaving the window {X.n["ring"]}, attention against dense torch {X.n["looks"]} times, largest rel. error {X.err:.2e}; '
              f'torch peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB', flush=True)
        if not all(X.n.values()): J.bad.append(('a check of the exact-KV rows never ran', dict(X.n)))

    PK.make, PK.join, PK.new, PK.leave, PK.same, PK.finish = make, join, new, leave, same, finish
    PK.Store.get, PK.Store.reset, attn179k.split, g['sdpa'] = get, reset, split, sdpa
