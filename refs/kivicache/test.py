"""refs/kivicache/test.py: the user's ORIGINAL KV cache (search/model/KIVICache.py, imported and run, not copied) against our KV code. CPU only.

ORIGINAL  KIVIFakeCache.update + lazy_update with quant/kivi_utils/new_pack.fake_quant under model/kv_rotation.enable_kv_rotation(); residual 128, group 128,
          K 'channel', V 'token'. KIVIDynamicCache: window rule only, its Triton packer replaced by an identity recorder (which tokens go in, nothing else).
OURS      E-0194/code: kp355/win179.py (code, join, leave, new, nv, seen, sdpa(..).att), pkv179k.py (Store, join, leave, new), ref179.py (Ref); quantizer = E-0195 drv3.fq
          on engine93hq with groups of 128, taken from their source as the drivers do. The driver round them (arena, rings, ledger row) is made here.
RUN       test.py [bf16|fp32 ...] [4|3|2 ...] [127 .. 839 ...]      no arguments = all 48 cases + controls (about 6 min; see README.md)
TOLERANCE coded values: error to the exact values, ours / original's, within 1 % of 1 (over all coded values of a role, and in every 128 tokens of them);
          ||ours - original|| <= ||original BF16 form - original FP32 form|| on the same coded tokens. Which tokens are coded, coded-once, prompt read: exact."""
import sys, os, types, time, hashlib, importlib.util
sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
HERE = os.path.dirname(os.path.abspath(__file__))
SEARCH = os.path.abspath(os.path.join(HERE, '../../../search'))
EXP = os.path.abspath(os.path.join(HERE, '../../experiments'))
CODE = os.path.join(EXP, 'E-0194/code')
sys.path[:0] = [SEARCH, CODE, os.path.join(EXP, 'E-0093/code')]
import numpy as np
import torch
import torch.nn.functional as F
torch.set_num_threads(4)
BF = torch.bfloat16
D, NH, NDEC = 256, 4, 300
LENGTHS = (127, 128, 129, 255, 256, 257, 300, 839)
ATT = list(range(8))          # our code has 8 attention layers written in; all get the same data, layer 0 is compared, layer 7 must equal it

# ------------------------------------------------------------------ the original
import model.KIVICache as KC
import model.kv_rotation as ROT
ROT.enable_kv_rotation()
assert KC.fake_quant is ROT._rotated_fake_quant, 'rotation is not installed on the cache'


# ------------------------------------------------------------------ ours
def load(name, path):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); sys.modules[name] = m; s.loader.exec_module(m); return m


W9 = load('win179', os.path.join(CODE, 'kp355/win179.py'))      # before pkv179k, which imports 'win179'
import ref179
import pkv179k as PK
import engine93hq as EQ
HP = EQ.HP
EQ.G = 128
_P = os.path.join(EXP, 'E-0080/code/packed80.py')      # HP.p80() reads a container path (/SSD/...); same slices of the repo's copy
_src = open(_P).read()
_ns = dict(torch=torch, os=os, G=128, _EXT=None, __name__='p80', __file__=_P)
exec(compile(_src[_src.index('def ext():'):_src.index('class PackedLinear')] + _src[_src.index('def _sh('):_src.index('class Page:')], _P, 'exec'), _ns)
HP._P80 = _ns
_d = open(os.path.join(EXP, 'E-0195/code/drv3.py')).read()
_f = _d[_d.index('def fq('):_d.index('ST = {}')]
_b = _d[_d.index('PQ = {}; PB = {'):]; _b = _b[:_b.index('#')]
assert hashlib.sha256((_f + _b).encode()).hexdigest()[:16] == '6456ad4932b9a834', 'E-0195/code/drv3.py fq was edited'
_n = dict(torch=torch, Q=EQ); exec(_f + _b, _n); FQ = _n['fq']
Hf = HP.hadamard(D, 'cpu').float()
rot = lambda x: (x.float() @ Hf).to(BF)       # what our engine keeps: the rotated value in BF16
unrot = lambda x: x.float() @ Hf


def data(n, dtype, seed):
    """[1, 4, n, 256] x 2 (K, V): noise + an offset a channel + large channels + single large values"""
    g = torch.Generator().manual_seed(seed); out = []
    for _ in 'KV':
        x = torch.randn(1, NH, n, D, generator=g)
        x = x * torch.exp(.5 * torch.randn(1, NH, 1, D, generator=g)) + 1.5 * torch.randn(1, NH, 1, D, generator=g)
        big = (torch.rand(1, NH, 1, D, generator=g) < .03).float(); x = x * (1 + 7 * big) + 12 * big * torch.randn(1, NH, 1, D, generator=g)
        spike = (torch.rand(1, NH, n, D, generator=g) < .001).float(); x = x + 25 * spike * torch.randn(1, NH, n, D, generator=g)
        out.append(x.to(dtype))
    return out


class Mine:
    """the driver round win179 / pkv179k: one row, a ring of 256 a layer, an arena (packed=False) or pkv179k's page store (packed=True)"""
    def __init__(s, p, w, rK, rV, packed):
        s.p, s.w, s.packed, s.x = p, w, packed, {'meta': {'j': 'SPs', 'kvw': w}, 'prompt_ids': [0] * p, 'group': 'g', 'rid': 'r'}
        T = rK.shape[1]; s.rK, s.rV = rK, rV; q = p // 128
        lay = {i: types.SimpleNamespace(wk=torch.zeros(1, NH, 256, D, dtype=BF), wv=torch.zeros(1, NH, 256, D, dtype=BF)) for i in ATT}
        s.sl = types.SimpleNamespace(cache=types.SimpleNamespace(layers=lay), lens=torch.tensor([p]), items=[0])
        s.eng = types.SimpleNamespace(att=ATT, dev=torch.device('cpu'))
        s.L = types.SimpleNamespace(j='SPs', kvw=w, nc=p, ev=[])
        J = types.SimpleNamespace(rows=[s.x], led={0: s.L}, bad=[], pq={})
        if packed:
            nb = T // 128 + 1; cap = (2 * len(ATT) * NH * nb * 4, 2 * len(ATT) * NH * nb)
            J.ov = PK.Store(ATT, 1, nb, cap, torch.device('cpu'))
            oget, oput, ova = (lambda i, r, role, a, b: J.ov.get(role, i, r, a, b)), None, None
        else:
            ar = {(i, o): torch.zeros(1, NH, T, D, dtype=BF) for i in ATT for o in 'KV'}; s.ar = ar
            oget = lambda i, r, role, a, b: ar[i, role][r][:, 128 * a:128 * b]
            def oput(i, r, role, a, Y): ar[i, role][r][:, 128 * a:128 * a + Y.shape[1]] = Y
            ova = lambda i, role: ar[i, role]
        s.g = dict(J=J, Q=EQ, EF=types.SimpleNamespace(HP=HP), FQ=FQ, CHK=False, oget=oget, oput=oput, ova=ova, T=types.SimpleNamespace(eng=s.eng))
        s.bind()
        ring = slice(128 * q, p)
        for i in ATT:
            lay[i].wk[0][:, torch.arange(128 * q, p) % 256] = rK[:, ring]; lay[i].wv[0][:, torch.arange(128 * q, p) % 256] = rV[:, ring]
        if q:      # q = 0: nothing of the prompt is a whole block
            for i in ATT:
                for role, r in (('K', rK), ('V', rV)):
                    X = r[:, :128 * q].clone()
                    if packed: PK.join(lay[i], i, 0, role, X, p, 'SPs', False)
                    else: W9.join(i, 0, role, X, p, 'SPs', False)

    def bind(s):
        W9.g = s.g; W9.S.eng = s.eng; W9.S.sign = 0
        if s.packed: PK.names(s.g)

    def step(s, n):
        s.bind(); slot = (n - 1) % 256; m = PK if s.packed else W9
        for i in ATT:
            y = s.sl.cache.layers[i]; y.wk[0][:, slot] = s.rK[:, n - 1]; y.wv[0][:, slot] = s.rV[:, n - 1]
        s.sl.lens[0] = n
        m.leave(s.eng, s.sl)
        if n % 128 == 0:
            s.L.nc = n; k = n // 128 - 1
            m.new(s.eng, s.sl, 0, k, k + 1, torch.arange(128 * k, n) % 256, s.L, False)

    def seen(s, n, i=0):
        """K, V [4, n, 256] as stored after n tokens, by win179.seen (arena below 128 (n // 128), ring above)"""
        s.bind(); return W9.seen(s.sl, i, 0, 'K', n).clone(), W9.seen(s.sl, i, 0, 'V', n).clone()


def original(p, w, K, V, residual=128):
    """-> generator of (n, K read [4, n, 256], V read) after the prompt and after every decoded token; also checks what each step itself reads"""
    cfg = KC.KIVICacheConfig(k_bits=[w], v_bits=[w], k_group_size=[128], v_group_size=[128], k_quant_scheme='channel', v_quant_scheme='token', residual_length=residual)
    c = KC.KIVIFakeCache(cfg)
    rk, rv = c.update(K[:, :, :p].clone(), V[:, :, :p].clone(), 0)
    exact_prompt = torch.equal(rk, K[:, :, :p]) and torch.equal(rv, V[:, :, :p])

    def state():
        out = []
        for q, f in ((c.key_states_quant_trans_cache[0], c.key_states_full_cache[0]), (c.value_states_quant_cache[0], c.value_states_full_cache[0])):
            out.append(torch.cat([a for a in (q, f) if a is not None], 2)[0])
        return out
    st = state()
    yield p, st[0], st[1], exact_prompt
    for n in range(p + 1, K.shape[2] + 1):
        rk, rv = c.update(K[:, :, n - 1:n].clone(), V[:, :, n - 1:n].clone(), 0)
        ok = all(torch.equal(r[0, :, :n - 1], a) and torch.equal(r[0, :, n - 1], x[0, :, n - 1]) for r, a, x in ((rk, st[0], K), (rv, st[1], V)))
        c.lazy_update(0); st = state()
        yield n, st[0], st[1], ok


def dynamic_window(p):
    """KIVIDynamicCache (packing path): [(coded K tokens, coded V tokens)] after the prompt and every step"""
    keep = KC.triton_quantize_and_pack_along_last_dim
    KC.triton_quantize_and_pack_along_last_dim = lambda x, g, b: (x, x, x)
    try:
        c = KC.KIVIDynamicCache(KC.KIVICacheConfig(k_bits=[2], v_bits=[2], k_group_size=[128], v_group_size=[128], residual_length=128, packing=True))
        K = V = torch.zeros(1, 1, p + NDEC, 8); out = []
        for n in [p] + list(range(p + 1, p + NDEC + 1)):
            a = 0 if n == p else n - 1
            c.update(K[:, :, a:n].clone(), V[:, :, a:n].clone(), 0)
            if n > p: c.lazy_update(0)
            kq, vq = c.key_states_quant_trans_cache[0], c.value_states_quant_cache[0]
            nk, nv = 0 if kq is None else kq.shape[3], 0 if vq is None else vq.shape[2]
            kf, vf = c.key_states_full_cache[0], c.value_states_full_cache[0]
            assert nk + (0 if kf is None else kf.shape[2]) == n and nv + vf.shape[2] == n
            out.append((nk, nv))
        return out
    finally:
        KC.triton_quantize_and_pack_along_last_dim = keep


def ranges(t):
    t = sorted(set(t)); out = []; i = 0
    while i < len(t):
        j = i
        while j + 1 < len(t) and t[j + 1] == t[j] + 1: j += 1
        out.append(str(t[i]) if i == j else f'{t[i]}-{t[j]}'); i = j + 1
    return ','.join(out)


def prompt_read(mine, p, dtype):
    """our prompt attention (win179.sdpa(..).att, pieces of 128) against exact causal attention = what the original's prefill hands to attention"""
    mine.bind(); K, V = data(p, dtype, 7000 + p); q = data(p, dtype, 9000 + p)[0]
    fn = W9.sdpa(None)
    o = fn.att(0, 0, q, K, V, D ** -.5)[0].transpose(1, 2)
    ref = F.scaled_dot_product_attention(q, K, V, is_causal=True)
    rel = float((o.float() - ref.float()).norm() / ref.float().norm())
    return rel


def case(dtype, w, p, dyn, bad):
    name = f'{str(dtype)[6:]:8s} w={w} prompt={p:3d}'
    seed = 1000 * p + 10 * w + (dtype == BF)
    T = p + NDEC
    K, V = data(T, dtype, seed)
    rK, rV = rot(K[0]), rot(V[0])
    A = Mine(p, w, rK, rV, False)
    P = Mine(p, w, rK, rV, True)
    R = {o: ref179.Ref(None, A.x, 0, 0, o, r[:, :p]) for o, r in (('K', rK), ('V', rV))}
    X, XR = (K[0], V[0]), (rK, rV)
    first = [dict(), dict()]; fails = []; prev = None; final = None
    fresh = [None, None]
    def miss(what, role, n, tok):
        fails.append(f'{name}: {what}: role {role}, at {n} cached tokens, tokens {ranges(tok)}')
    k_n = 0
    for n, Ku, Vu, stepok in original(p, w, K, V):
        if n > p:
            A.step(n); P.step(n)
            R['K'].step(rK[:, n - 1]); R['V'].step(rV[:, n - 1])
        if not stepok: fails.append(f'{name}: original: the step at {n} did not read state + its own exact token (or the prompt not exact)')
        U = (Ku, Vu); a = A.seen(n); pk = P.seen(n)
        rule = (128 * (n // 128), W9.nv(n))
        if dyn[n - p] != rule: fails.append(f'{name}: KIVIDynamicCache codes {dyn[n - p]} (K, V) tokens at {n}, rule {rule}')
        for o, role in enumerate('KV'):
            cu = ~(U[o] == X[o][:, :n]).all(-1)                 # [4, n] coded?
            ca = ~(a[o] == XR[o][:, :n]).all(-1)
            cp = ~(pk[o] == XR[o][:, :n]).all(-1)
            rv, cr = R[role].get()
            want = torch.arange(n) < rule[o]
            for who, c in (('original coded set differs from the rule', cu), ('win179 (arena) coded set differs from the original', ca), ('pkv179k coded set differs from the original', cp), ('ref179 coded mask differs from the original', cr)):
                ref = want[None].expand(NH, n) if c is cu else cu
                if not torch.equal(c, ref): miss(who, role, n, (c != ref).any(0).nonzero().flatten().tolist())
            for who, y in (('ref179 values differ from win179', rv), ('pkv179k values differ from win179', pk[o])):
                if not torch.equal(y, a[o]): miss(who, role, n, (y != a[o]).any(-1).any(0).nonzero().flatten().tolist())
            if prev is not None:                                  # (d) what was coded is never changed again
                m = prev[0][o]
                for who, y, z in (('original recoded', U[o], prev[1][o]), ('win179 recoded', a[o], prev[2][o])):
                    d = (y[:, :m] != z[:, :m]).any(-1).any(0)
                    if d.any(): miss(who, role, n, d.nonzero().flatten().tolist())
        prev = (rule, U, a); final = (n, U, a)
        if n % 128 == 0 or n == T:
            y7 = A.seen(n, 7)
            if not all(torch.equal(y7[o], a[o]) for o in (0, 1)): fails.append(f'{name}: win179 layer 7 differs from layer 0 at {n}')
    n, U, a = final; vals = []
    for o, role in enumerate('KV'):
        m = prev[0][o]; ex = X[o][:, :m].float(); u = U[o][:, :m].float(); ours = unrot(a[o][:, :m])
        once = W9.code(XR[o][:, :m], role, w)                     # our values = ONE coding of the exact values
        if not torch.equal(once, a[o][:, :m]): miss('win179 value is not one coding of the exact value', role, n, (once != a[o][:, :m]).any(-1).any(0).nonzero().flatten().tolist())
        sch = 'channel' if role == 'K' else 'token'; x1 = X[o][:, :m].unsqueeze(0)
        other = FP if dtype == BF else BF
        f1 = KC.fake_quant(x1.clone(), 128, w, sch)[0].float(); f2 = KC.fake_quant(x1.to(other), 128, w, sch)[0].float()
        nrm = ex.norm(); err = lambda y, s=slice(None): float((y[:, s] - ex[:, s]).norm() / ex[:, s].norm())
        ratio = err(ours) / err(u); diff = float((ours - u).norm() / nrm); floor = float((f1 - f2).norm() / nrm)
        blocks = [err(ours, slice(s, s + 128)) / err(u, slice(s, s + 128)) for s in range(0, m, 128)]
        worst = max(blocks, key=lambda z: abs(z - 1))
        ex_rot = float((unrot(a[o][:, m:]) - X[o][:, m:n].float()).norm() / X[o][:, m:n].float().norm())
        if abs(ratio - 1) > .01 or abs(worst - 1) > .01: fails.append(f'{name}: {role} error to exact ours/original {ratio:.4f} (worst 128 tokens {worst:.4f}), tokens 0-{m - 1}')
        if diff > floor: fails.append(f'{name}: {role} ||ours - original|| {diff:.5f} > original BF16 vs FP32 {floor:.5f}, tokens 0-{m - 1}')
        vals.append(f'{role} err {err(u):.4f} ratio {ratio:.4f}/{worst:.4f} diff {diff:.5f}<={floor:.5f} exact-kept {ex_rot:.5f}')
    pr = prompt_read(A, p, dtype)
    if pr > (1e-6 if dtype == FP else 6e-3): fails.append(f'{name}: the prompt does not read exact K, V: {pr:.2e}')
    bad += fails
    print(f'{name} | coded at end K {prev[0][0]} V {prev[0][1]} of {T} | {vals[0]} | {vals[1]} | prompt read {pr:.1e} | {"ok" if not fails else f"{len(fails)} MISMATCHES"}', flush=True)


FP = torch.float32


def control(bad):
    """the original with a window of 256 against ours (128): the comparison of coded sets must fail"""
    p, w = 300, 2
    K, V = data(p + NDEC, BF, 5)
    A = Mine(p, w, rot(K[0]), rot(V[0]), False); hit = {'K': 0, 'V': 0}; first = {}
    for n, Ku, Vu, _ in original(p, w, K, V, residual=256):
        if n > p: A.step(n)
        a = A.seen(n)
        for o, (role, U, X) in enumerate((('K', Ku, K[0]), ('V', Vu, V[0]))):
            d = ((~(U == X[:, :n]).all(-1)) != (~(a[o] == rot(X[:, :n])).all(-1))).any(0).nonzero().flatten().tolist()
            if d: hit[role] += 1; first.setdefault(role, (n, ranges(d)))
    ok = hit['K'] > 0 and hit['V'] > 0
    print(f'control window 256: coded sets differ at {hit} of {NDEC + 1} states, first (length, tokens) {first} -> {"FAIL as required" if ok else "NOT DETECTED"}')
    if not ok: bad.append('control: a window of 256 was not detected')
    # prompt-read check: it must see a prompt that reads coded K
    mine = Mine(p, w, rot(K[0]), rot(V[0]), False); mine.bind()
    k, v = data(p, FP, 3); q = data(p, FP, 4)[0]
    a = F.scaled_dot_product_attention(q, k, v, is_causal=True); k2 = k.clone(); k2[:, :, :256] = KC.fake_quant(k[:, :, :256].contiguous(), 128, 4, 'channel')
    r = float((F.scaled_dot_product_attention(q, k2, v, is_causal=True) - a).norm() / a.norm())
    print(f'control prompt read on 4-bit K below 256: {r:.1e} against the bar 1e-6 -> {"FAIL as required" if r > 1e-6 else "NOT DETECTED"}')
    if not r > 1e-6: bad.append('control: a coded prompt read was not detected')


def main():
    t = time.time(); args = sys.argv[1:]
    dts = [d for n, d in (('bf16', BF), ('fp32', FP)) if n in args] or [BF, FP]
    ws = [w for w in (4, 3, 2) if str(w) in args] or [4, 3, 2]
    md5 = lambda f: hashlib.md5(open(f, 'rb').read()).hexdigest()
    for f in ('model/KIVICache.py', 'quant/kivi_utils/new_pack.py', 'model/kv_rotation.py'): print('original', f, md5(os.path.join(SEARCH, f)))
    for f in (W9.__file__, PK.__file__, ref179.__file__, _P): print('ours    ', os.path.relpath(f, EXP), md5(f))
    print('stubbed modules: none (KIVIDynamicCache packer replaced by an identity recorder for the window rule)')
    print('columns: err = original\'s relative error on coded values; ratio = ours/original (all / worst 128 tokens); diff = ||ours-original|| <= original BF16 vs FP32; exact-kept = our exact window against the true values')
    ps = [p for p in LENGTHS if str(p) in args] or list(LENGTHS)
    bad = []; dyn = {p: dynamic_window(p) for p in ps}
    with torch.no_grad():
        for dt in dts:
            for w in ws:
                for p in ps: case(dt, w, p, dyn[p], bad)
        control(bad)
    # ledger: held() bytes a block = what pkv179k's store really holds
    for w in (4, 3, 2):
        K, V = data(839, BF, 1); P = Mine(839, w, rot(K[0]), rot(V[0]), True); have, want = int(P.g['J'].ov.by[0]), W9.held(839 // 128, [w] * (2 * NH * len(ATT)))
        print(f'ledger w={w}: held() {want} B, packed store {have} B (8 layers, 6 blocks) {"ok" if have == want else "DIFFER"}')
        if have != want: bad.append(f'ledger w={w}: held {want} != store {have}')
    for m in bad: print('MISMATCH', m)
    print(f'{len(bad)} mismatches, {time.time() - t:.0f} s, cases run: dtypes {[str(d)[6:] for d in dts]} widths {ws} prompts {ps}')
    print('refs/kivicache', 'PASS' if not bad else 'FAIL')
    sys.exit(bool(bad))


if __name__ == '__main__':
    main()
