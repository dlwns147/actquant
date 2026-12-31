"""test339.py (CPU, container with torch; step 339): what of refill339.py / xkv339.py can be held without a GPU
 1 the driver's text composed as the run does it (pkv store adapted): compiles; differs from refill300.py's text by the five substitutions only
 2 xkv339 on the real packed store (pkv179k.py) with the CPU twins of split / ring / merge: slot 0 exact, slot 1 coded, two layers, a prompt of 2,050 tokens and 300 steps (block closings, the V window, the dense-attention
   look), then slot 0 given to a coded row. The exact row: arena = what was written, no pages; the coded row: pages and rings bit for bit those of the store without xkv339
 3 the prompt attention of an exact row = causal attention on the exact k, v
NOT here: the CUDA kernels, graph capture, the model, exact300.py"""
import os, sys, types, runpy, re, tempfile, importlib
import numpy as np, torch

C = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, C)


def composed(base):
    os.environ['RF_BASE'] = base
    old = sys.argv[:]
    sys.argv = ['x', '--driver', 'joint300']
    G = runpy.run_path(os.path.join(C, 'refill179kq.py'), run_name='lib')
    G['RF'].spec = {}
    s = G['text']('joint300')[0]
    sys.argv = old
    return s


a = composed('refill300.py')
importlib.reload(importlib.import_module('joint300'))
b = composed('refill339.py')
compile(b, 'composed339', 'exec')
import joint300
want = a
subs = (("import fill300;fill300.on(S158,SPEC['rows']);", "import exact300;exact300.on(S158,SPEC['rows']);"),
        ("        if XL.on[r] and g and g[-1]==XL.TE: ", "        if J.ex[r]: XL.on[r]=False;XL.m[r]=0.\n        if XL.on[r] and g and g[-1]==XL.TE: "),
        ("if XL.chk and (", "if XL.chk and not J.ex[r] and ("),
        ("def install(rows):\n", "def install(rows):\n    __import__('xkv339').on(globals())\n"),
        ("J.nst+=1;return xl_step(st,sl,toks,m)", "J.nst+=1;o=xl_step(st,sl,toks,m);__import__('xkv339').after(globals(),sl);return o"))
for x, y in subs:
    assert want.count(x) == 1, x
    want = want.replace(x, y)
assert want == b, 'composed text differs by more than the substitutions'
assert 'import pkv179k as PK' in b and 'sdpa=W9.sdpa\ndef install(rows):' in b
print('[test339] 1: composed text compiles, five substitutions only: PASS', flush=True)

# ---------------------------------------------------------------- 2
BF = torch.bfloat16
import pkv179k as PK, win179 as W9, attn179k


class Q:
    """a stand-in for engine93hq's kernels (triton): min / max code of groups of 128 along the last axis, bit planes, BF16 ends; the shapes pkv179k asks for"""
    @staticmethod
    def qpack(x, w):
        t = x.float().reshape(*x.shape[:-1], -1, 128)
        lo, hi = t.amin(-1), t.amax(-1)
        d = ((hi - lo) / (2 ** w - 1)).clamp_min(1e-10)
        q = ((t - lo[..., None]) / d[..., None]).round().clamp(0, 2 ** w - 1).to(torch.int64)
        bit = ((q[..., None] >> torch.arange(w)) & 1).movedim(-1, -2).reshape(*q.shape[:-1], w * 4, 32)
        c = (bit << torch.arange(32)).sum(-1).to(torch.int32)
        return c.reshape(*x.shape[:-1], -1), hi.to(torch.bfloat16), lo.to(torch.bfloat16)

    @staticmethod
    def qunpack(c, mx, mn, w):
        c = c.reshape(*mx.shape, w * 4)
        bit = ((c[..., None] >> torch.arange(32, dtype=torch.int32)) & 1).reshape(*mx.shape, w, 128)
        q = (bit << torch.arange(w)[:, None]).sum(-2).float()
        lo, hi = mn.float(), mx.float()
        d = ((hi - lo) / (2 ** w - 1)).clamp_min(1e-10)
        return (q * d[..., None] + lo[..., None]).to(torch.bfloat16).reshape(*mx.shape[:-1], -1)

tw = b[b.index('def st_split('):b.index('def st_f0(')]
MF, T2, P0, STEPS, ATT = 2, 4096, 2050, 300, [3, 7, 11, 15, 19, 23, 27, 31]
AC = types.SimpleNamespace(NWARP=4, mod=lambda: None)
EF = types.SimpleNamespace(MF=MF, W=256)
EJ = types.SimpleNamespace(RING_PART=64, KVG=128)
ns = dict(torch=torch, types=types, P=None, get3=None, H=4, D=256, BF=BF, AC=AC, EF=EF)
exec(tw, ns)


class Row:
    def __init__(s, j, nb, M, p=0, pmk=None, kvw=4):
        s.j, s.kvw, s.M, s.b, s.ev, s.nc = j, kvw, M, [kvw] * nb, [], p

    def add(s, k, n):
        s.b += [s.kvw] * k

    def now(s):
        return W9.WIN + W9.held(len(s.b), [s.kvw] * 64)      # state bytes 0 (W9.g below)


class Lay:
    def __init__(s, li):
        s.li, s.nkv = li, 4
        s.wk, s.wv = (torch.zeros(MF, 4, 256, 256, dtype=BF) for _ in 'KV')


def rows(kinds):
    return [dict(rid=f'r{i}{k}', group=f'g{i}', prompt_ids=[0] * P0, n_end=STEPS, meta=dict(j='SPs', kvw=4, M=1 << 40, **({'xkv': True} if k == 'e' else {}))) for i, k in enumerate(kinds)]


def data(seed, n):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(4, n, 256, generator=g) * torch.randn(4, 1, 256, generator=g).mul(.5).exp()).to(BF)


def drive(exact):
    """exact: slot 0 keeps the exact KV (xkv339 on), else both coded"""
    for m in (PK, attn179k):
        importlib.reload(m)
    import xkv339
    importlib.reload(xkv339)
    R = rows('ecc' if exact else 'ccc')      # the third row waits: the pools are sized for any MF rows of the spec
    led = {r: Row('SPs', P0 // 128, 1 << 40, P0, kvw=4) for r in range(MF)}
    J = types.SimpleNamespace(T2=T2, rows=list(R[:MF]), led=led, arg={}, bad=[], f0=lambda *a: None, a2=torch.full((MF,), 128 * (P0 // 128)), pq={},
                              meta2=torch.tensor([[16, 16, T2]] * MF, dtype=torch.int32))
    zero = []
    attn179k.split = lambda st, a, wv, qf, done, MO, *x: zero.append(done.clone())      # the packed kernel is CUDA
    layers = {i: Lay(i) for i in ATT}
    cache = types.SimpleNamespace(layers=layers)
    eng = types.SimpleNamespace(att=ATT, dev=torch.device('cpu'))
    slim = types.SimpleNamespace(ArenaLayer=type('A', (), {'__init__': lambda s, *a: None}))
    g = dict(J=J, SPEC=dict(rows=R), RF=types.SimpleNamespace(rows=R), EF=EF, EJ=EJ, AC=AC, Q=Q, P=slim, Row=Row, TAB=None,
             chunk169=types.SimpleNamespace(CK=dict(on=128)), KN=dict(split=ns['st_split'], ring=ns['st_ring'], merge=ns['st_merge']),
             S158=types.SimpleNamespace(X=types.SimpleNamespace()), sdpa=lambda prev: prev, CHK=False)
    fin = []
    PK.finish = lambda out: fin.append(out)
    xkv339.on(g)
    W9.g = dict(LS=0)
    PK.names(g)
    st = J.ov = PK.make(g, eng, R)
    T = {r: data(10 + r, P0 + STEPS) for r in range(MF)}      # K of token t; V = the same generator, other seed
    U = {r: data(20 + r, P0 + STEPS) for r in range(MF)}
    q = P0 // 128
    for i in ATT:
        for r in range(MF):
            layers[i].wk[r][:, torch.arange(128 * q - 128, P0) % 256] = T[r][:, 128 * q - 128:P0]
            layers[i].wv[r][:, torch.arange(128 * q - 128, P0) % 256] = U[r][:, 128 * q - 128:P0]
            for role, X in (('K', T[r]), ('V', U[r])):
                PK.join(layers[i], i, r, role, X[:, :128 * q].clone(), P0, 'SPs', False)
        J.arg[i] = (1 / 16, 1)
    sl = types.SimpleNamespace(cache=cache, items=[dict(x=R[r]) for r in range(MF)], lens=[P0] * MF, done={r: 128 * q for r in range(MF)})
    for n in range(P0 + 1, P0 + STEPS + 1):
        t = (n - 1) % 256
        for i in ATT:
            for r in range(MF):
                layers[i].wk[r][:, t] = T[r][:, n - 1]
                layers[i].wv[r][:, t] = U[r][:, n - 1]
        sl.lens = [n] * MF
        PK.leave(eng, sl)
        if n % 128 == 0:
            k = n // 128 - 1
            for r, L in J.led.items():
                L.add(1, n)
                PK.new(eng, sl, r, k, k + 1, torch.arange(128 * k, 128 * k + 128) % 256, L, False)
                J.a2[r] = sl.done[r] = 128 * (k + 1)
        for r, L in J.led.items():
            PK.same(J, r, L)
        if exact:
            xkv339.after(g, sl)
    st.audit()
    pages = [st.get(o, i, 1, 0, sl.done[1] // 128).clone() for i in ATT for o in 'KV']
    rings = [w[1].clone() for i in ATT for w in (layers[i].wk, layers[i].wv)]
    return xkv339, g, J, st, eng, sl, layers, T, U, pages, rings, zero, fin


*_, pages0, rings0, _z, _f = drive(False)
xk, g, J, st, eng, sl, layers, T, U, pages, rings, zero, fin = drive(True)
assert all(torch.equal(x, y) for x, y in zip(pages + rings, pages0 + rings0)), 'the coded row is changed by the exact one'
n = sl.done[0]
for i in ATT:
    for o, X in (('K', T[0]), ('V', U[0])):
        assert torch.equal(st.get(o, i, 0, 0, n // 128), X[:, :n]), ('what a reader of the exact row sees', o, i)
assert not st.by[0] and not st.n[:, 0].any() and st.by[1] > 0
assert xk.X.n['looks'] >= 2 and xk.X.n['blocks'] >= 2 and xk.X.n['ring'] == STEPS and xk.X.n['prompts'] == 1, xk.X.n
assert zero and all(int(z[0]) == 0 and int(z[1]) > 0 for z in zero), 'the packed kernel was given an exact row'
out = os.path.join(tempfile.mkdtemp(), 'o')
PK.finish(out)
assert fin == [out] and not J.bad and np.load(out + '.x339.npz')['rids'].tolist() == ['r0e']
looks, err = xk.X.n['looks'], xk.X.err

# the checks fail when they should: a changed arena value, a changed V token in the ring
xk.X.arena[0][1][0].view(BF)[5] += 1
try:
    PK.new(eng, sl, 0, n // 128 - 1, n // 128, torch.arange(n - 128, n) % 256, types.SimpleNamespace(nc=n, ev=[]), False)
    raise SystemExit('a changed arena value was not seen')
except AssertionError as e:
    assert 'closed block' in str(e), e
m = sl.lens[0] + 1
layers[ATT[0]].wv[0][:, (m - 129) % 256] += 1
sl.lens = [m] * MF
try:
    PK.leave(eng, sl)
    raise SystemExit('a changed ring token was not seen')
except AssertionError as e:
    assert 'V token' in str(e), e
# refill: the slot goes to a coded row
for x in st.values():
    x[0][0] = 0
assert not any(a[0].any() for q in xk.X.arena for a in q) and not bool(xk.X.isx[0])
J.rows[0] = rows('ecc')[2]
for i in ATT:
    for role, X in (('K', T[1]), ('V', U[1])):
        PK.join(layers[i], i, 0, role, X[:, :128 * (P0 // 128)].clone(), P0, 'SPs', False)
assert st.by[0] > 0 and not bool(xk.X.isx[0])
print(f'[test339] 2: exact row = written values ({looks} dense looks, largest rel. error {err:.1e}), coded row bit for bit as without xkv339, both failure checks raise, slot refilled: PASS', flush=True)

# ---------------------------------------------------------------- 3
J.rows[0] = rows('ec')[0]
prev_called = []
fn = g['sdpa'](lambda *a, **k: prev_called.append(1))
T3 = 300
gen = torch.Generator().manual_seed(3)
q_, k_, v_ = torch.randn(1, 16, T3, 256, generator=gen), torch.randn(1, 4, T3, 256, generator=gen), torch.randn(1, 4, T3, 256, generator=gen)
W9.S.pr, W9.S.sg = 0, 0
y = fn(None, q_, k_, v_, None, scaling=1 / 16)[0]
mask = torch.arange(T3)[None] <= torch.arange(T3)[:, None]
z = torch.nn.functional.scaled_dot_product_attention(q_, k_, v_, attn_mask=mask, scale=1 / 16, enable_gqa=True).transpose(1, 2)
assert not prev_called and W9.S.sg == 1 and float((y - z).abs().max()) < 1e-5
print('[test339] 3: prompt attention of an exact row = causal attention on the exact values: PASS', flush=True)
print('test339 PASS')
