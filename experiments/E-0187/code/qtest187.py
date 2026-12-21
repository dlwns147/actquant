"""E-0187 qtest187: deterministic kernel tests of the packed Q9 commit path (review v3 blocker), gdn187k._sts7 after the 12-22 fix.
Runs on the GPU (the launch the coordinator makes) or on CPU under TRITON_INTERPRET=1 (build-time check; small synthetic layers only).
Kernel under test: gdn187k.step7(noq=1, carved queue storage = the pending buffer, quad dither DM 1, deployed per-class switches when E126_AUTO
is set), driven exactly as the engine does: dyn=1 (per-row pending count ph [MF] int32; commit iff ph == 8), after each call ph / TT advance
(commit rows: TT += 1, ph := 0; others ph += 1).
Reference = hook187 Q semantics in float64: checkpoint dec (2-bit: quad phase TT - 1) -> per write st = a S + k ((v - k.(a S)) beta) with the
EXACT v; read o = st^T q; non-commit: S = st + beta k (v8 - v)^T (v8 = hook187.fp8_rows(v, float16), the kernel's own fp8 cast); commit: the
matrix handed to the encoder must be st (incl. this write's beta k v^T); next cycle starts from dec(stored codes, phase of the commit).
Tests (all thresholds frozen here):
  (a) zero initial state, 9 writes, only the 9th value nonzero, every width: pre-encode matrix X == beta9 k9 v9^T (max rel 1e-4) and the stored
      commit decodes to it within the codec (rel < 0.75; the pre-fix kernel gives 0, rel 1.0);
  (b) random initial checkpoint + 2 cycles (18 writes), rows with different phases (row 1 starts with 5 random pending tuples), all widths:
      per step X rel <= 1e-4 (per row-head max), read o rel <= 1e-2 (bf16 output), stored tuple bytes (k bf16, g, beta, fp8 v, fp16 scale) ==
      reference bitwise, CHK 0 run == CHK 1 run bitwise (codes, aux, o, carved buffers), dyn run == static-argument run bitwise;
  (c) p = 1: step7(noq 0, npend 0, enc 1) == deployed gdn126s.step bitwise (codes, aux, queue, o, scratch) on every layer given.
Optional --orig FILE: run (a) on another gdn187k (e.g. the pre-fix copy, static arguments, separate zero queue) to show the failure it detects.
usage: qtest187.py OUT.json [--layers synth|synth,hx0,hx12,hx23|all] [--orig path/to/gdn187k_orig.py]"""
import os, sys, json, argparse, importlib.util, time
import torch
ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--layers', default=None); ap.add_argument('--orig', default=None)
A = ap.parse_args()
dev = 'cuda' if torch.cuda.is_available() else 'cpu'
os.environ.setdefault('E93_MF', '4')
if dev == 'cpu':      # CPU build check: Triton interpreter shim (numpy 2.4 refuses int() of a 1-element 1-d array, which the interpreter uses for range bounds)
    import triton.runtime.interpreter as _TI
    _p0 = _TI._patch_lang_tensor

    def _p(tensor, scope):
        _p0(tensor, scope)
        scope.set_attr(tensor, '__index__', lambda self: int(self.handle.data.reshape(-1)[0]))
    _TI._patch_lang_tensor = _p
    import triton as _tr, triton.language as tl, gdn98x as _g98x  # noqa: F401 (tl must be visible to the jit shim)

    class _LD:        # libdevice.rint is not implemented by the interpreter: fp32 magic-number round-half-even (exact for |y| < 2^22; codes are clamped to qmax)
        @staticmethod
        @_tr.jit
        def rint(y):
            return (y + 12582912.0) - 12582912.0
    _g98x.libdevice = _LD
import gdn187k as G7, gdn126s as GS, gdn126 as G0
import hook185 as H5, hook187 as HK7
K = V = 128; M = 8; S = 8; DM = 1
PER = None
if os.environ.get('E126_AUTO'):
    f, k_ = os.environ['E126_AUTO'].rsplit(':', 1); PER = GS.per_from(json.load(open(f))[k_])
LAYERS = A.layers or ('synth' if dev == 'cpu' else 'synth,all')
PLAN = '/SSD/actquant_rloop/E-0183/plans/HX1017.pt'
res = dict(dev=dev, gpu=torch.cuda.get_device_name() if dev == 'cuda' else 'cpu-interpreter', per=str(PER), layers=LAYERS, tests={}, fail=[])


def layers():
    out = []
    for name in LAYERS.split(','):
        if name == 'synth':
            g = torch.Generator().manual_seed(11)
            bits = [2, 3, 4, 6, 8, 8, 6, 4, 3, 2]; w = torch.rand(len(bits), K, generator=g) * 0.9 + 0.1
            out.append(('synth', 3, bits, w, 5))
        elif name.startswith('hx') or name == 'all':
            plan = torch.load(PLAN, map_location='cpu', weights_only=False)['plan']
            js = range(24) if name == 'all' else [int(name[2:])]
            for j in js: out.append((f'hx{j}', j, [int(b) for b in torch.as_tensor(plan[j][0]).tolist()], plan[j][1].float(), 16))
    return out


def unpack(p, b):
    if b == 3:
        g = p.reshape(*p.shape[:-1], -1, 3).to(torch.int32); w = g[..., 0] | (g[..., 1] << 8) | (g[..., 2] << 16)
        return torch.stack([(w >> (3 * i)) & 7 for i in range(8)], -1).reshape(*p.shape[:-1], -1)
    g = p.reshape(*p.shape[:-1], -1, b // 2).to(torch.int32); w = g[..., 0]
    for i in range(1, b // 2): w = w | (g[..., i] << 8 * i)
    return torch.stack([(w >> (b * i)) & ((1 << b) - 1) for i in range(4)], -1).reshape(*p.shape[:-1], -1)


def dec_ref(L, d, r, te, ly):
    """stored state of row r as the kernel decodes it (2-bit: quad phase te), float64 [H, K, V]"""
    out = torch.zeros(L.H, K, V, dtype=torch.float64)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        code = unpack(d['codes'][r, co:co + nb].cpu().reshape(K, -1), b).double(); aux = d['aux'][r].cpu().double()
        if b == 2:
            nr = K * V // 32
            s = aux[ao:ao + nr].reshape(K, -1).repeat_interleave(32, -1) * aux[ao + nr:ao + na][None, :]
            dd = H5.quad_dither(torch.tensor([te]), H5.psi_of(ly, h, 'cpu'))[0].double()
            out[h] = s * (code * 2 - 3 - 2 * dd).clamp(-3, 3)
        else:
            out[h] = (aux[ao:ao + K][:, None] * aux[ao + K:ao + na][None, :]) * (code - (2 ** (b - 1) - 1))
    return out


def mk_state(L, n, zero, g):
    d = dict(codes=torch.randint(0, 256, (n, L.NB), dtype=torch.uint8, generator=g), aux=(torch.rand(n, L.NA, generator=g) * 0.05 + 0.01).half(),
             qp=torch.zeros(n, M, L.H, K, dtype=torch.uint8), qps=torch.zeros(n, M, L.H), qv=torch.zeros(n, M, L.H, V, dtype=torch.uint8), qvs=torch.zeros(n, M, L.H))
    if zero: d['codes'].zero_(); d['aux'].zero_()
    return {k: v.to(dev) for k, v in d.items()}


def mk_write(n, H, Hk, g, vzero=False):
    w = dict(qc=torch.randn(n * Hk, K, generator=g).bfloat16(), kc=torch.randn(n * Hk, K, generator=g).bfloat16(), vc=torch.randn(n * H, V, generator=g).bfloat16(),
             gc=-torch.rand(n * H, generator=g) * 0.1, bc=(torch.rand(n * H, generator=g) * 0.9 + 0.05).bfloat16())
    if vzero: w['vc'].zero_()
    return {k: v.to(dev) for k, v in w.items()}


def l2n(x): return x * (1.0 / torch.sqrt((x * x).sum(-1, keepdim=True) + 1e-6))


def wvals(wr, n, H, Hk):
    REP = H // Hk
    q = (l2n(wr['qc'].view(n, Hk, K).float()) * K ** -0.5).repeat_interleave(REP, 1).double().cpu()
    k = l2n(wr['kc'].view(n, Hk, K).float()).repeat_interleave(REP, 1).double().cpu()
    return q, k, wr['gc'].view(n, H).float().exp().double().cpu(), wr['bc'].view(n, H).float().double().cpu(), wr['vc'].view(n, H, V).float().double().cpu()


def call(mod, L, d, wr, X, n, H, Hk, TT, ph=None, static=None, chk=True, pend=None):
    o = torch.empty(n * H, V, dtype=torch.bfloat16, device=dev)
    kw = dict(dm=DM, tt=TT, sb=TT, ly=L._ly)
    if static is None:
        mod.step7(wr['qc'], wr['kc'], wr['vc'], wr['gc'], wr['bc'], o, L, d, X, L.xcls, 1, n, H, Hk, K, V, M, None, 0, 0, 0, noq=1, per=PER, chk=chk, qsh=0, dyn=1, ph=ph, **kw)
    else:
        np_, enc = static
        mod.step7(wr['qc'], wr['kc'], wr['vc'], wr['gc'], wr['bc'], o, L, d, X, L.xcls, 1, n, H, Hk, K, V, M, pend, np_, min(np_, S - 1), enc, noq=1, per=PER, chk=chk, qsh=0, **kw)
    return o


def advance(ph, TT):
    com = ph == S; TT.add_(com.to(torch.int32)); ph.copy_(torch.where(com, torch.zeros_like(ph), ph + 1))


def rel(a, b): return float((a - b).norm() / b.norm().clamp_min(1e-30))


def headrel(a, b):      # [H, K, V] -> max over heads
    return float(((a - b).pow(2).sum((-2, -1)) / b.pow(2).sum((-2, -1)).clamp_min(1e-60)).sqrt().max())


def check(name, cond, info):
    if not cond: res['fail'].append(dict(test=name, **info)); print('FAIL', name, info, flush=True)


# ------------------------------------------------------------------ (a) zero state, only the 9th value nonzero
def test_a(name, ly, bits, w, Hk, mod=G7, orig=False):
    g = torch.Generator().manual_seed(100 + ly); L = G0.Lay(bits, w, dev); L._ly = ly; H = L.H; n = 2
    d = mk_state(L, n, True, g); X = torch.zeros(n, H, K, V, device=dev); TT = torch.full((n,), 40, dtype=torch.int32, device=dev); ph = torch.zeros(n, dtype=torch.int32, device=dev)
    pend = None
    if orig:     # pre-fix kernel: non-carved pending buffers + a zero queue (as kbench187's Q9 timing)
        pend = dict(pk=torch.zeros(n, S, Hk, K, dtype=torch.bfloat16, device=dev), pg=torch.zeros(n, S, H, device=dev), pb=torch.zeros(n, S, H, dtype=torch.bfloat16, device=dev),
                    prc=torch.zeros(n, S, H, K, dtype=torch.uint8, device=dev), prs=torch.zeros(n, S, H, device=dev), pvc=torch.zeros(n, S, H, V, dtype=torch.uint8, device=dev),
                    pvs=torch.zeros(n, S, H, dtype=torch.float16, device=dev))
    for i in range(9):
        wr = mk_write(n, H, Hk, g, vzero=(i < 8))
        if orig:
            te = TT.clone()
            o = mod.step7(wr['qc'], wr['kc'], wr['vc'], wr['gc'], wr['bc'], torch.empty(n * H, V, dtype=torch.bfloat16, device=dev), L, d, X, L.xcls, 1, n, H, Hk, K, V, M, pend, i, min(i, S - 1), int(i == 8),
                          noq=1, per=PER, chk=True, qsh=0, dm=DM, tt=TT, sb=TT, ly=ly)
            if i == 8: TT.add_(1)
        else:
            te = TT.clone(); o = call(mod, L, d, wr, X, n, H, Hk, TT, ph); advance(ph, TT)
    q, k, a, be, v = wvals(wr, n, H, Hk)
    out = {}
    for r in range(n):
        exact = be[r][:, None, None] * k[r][:, :, None] * v[r][:, None, :]
        xr = headrel(X[r].cpu().double(), exact); dr = headrel(dec_ref(L, d, r, int(te[r]), ly), exact)
        orl = rel(o.view(n, H, V)[r].cpu().double(), torch.einsum('hk,hkv->hv', q[r], exact))
        per_w = {}
        dq = dec_ref(L, d, r, int(te[r]), ly)
        for h, b in enumerate(bits):
            e = rel(dq[h], exact[h]); per_w[b] = max(per_w.get(b, 0.0), e)
        out[r] = dict(X_rel_max=xr, commit_dec_rel_max=dr, o_rel=orl, commit_dec_rel_by_width=per_w)
        if not orig:
            check(f'a/{name}/r{r}/X', xr <= 1e-4, dict(X_rel=xr))
            check(f'a/{name}/r{r}/commit', dr < 0.75, dict(dec_rel=dr))
            check(f'a/{name}/r{r}/o', orl <= 1e-2, dict(o_rel=orl))
    return out


# ------------------------------------------------------------------ (b) random checkpoint, 2 cycles, per-row phases
def test_b(name, ly, bits, w, Hk):
    g = torch.Generator().manual_seed(200 + ly); L = G0.Lay(bits, w, dev); L._ly = ly; H = L.H; n = 2
    d = mk_state(L, n, False, g); TT0 = torch.tensor([30, 77], dtype=torch.int32, device=dev); ph0 = torch.tensor([0, 5], dtype=torch.int32, device=dev)
    # row 1: 5 pending tuples already in the carved slots (random k / g / beta, fp8 values with fp16 scales as the kernel writes them)
    pend0 = []
    for s_ in range(5):
        wr = mk_write(n, H, Hk, g); c8, s8 = HK7.fp8_rows(wr['vc'].view(n, H, V)[1].float(), torch.float16)
        cv = G7.carve(d)
        cv['pk'][1, s_].view(-1).copy_(wr['kc'].view(n, Hk, K)[1].reshape(-1)); cv['pg'][1, s_].copy_(wr['gc'].view(n, H)[1])
        cv['pvc'][1, s_].copy_(c8.view(torch.uint8).to(dev)); d['qvs'][1, s_].view(torch.int16).view(H, 2)[:, 0].view(torch.float16).copy_(s8.half())
        d['qvs'][1, s_].view(torch.int16).view(H, 2)[:, 1].view(torch.bfloat16).copy_(wr['bc'].view(n, H)[1])
        pend0.append(wvals(wr, n, H, Hk))
        pend0[-1] = (pend0[-1][1][1], pend0[-1][2][1], pend0[-1][3][1], (c8.float() * s8.float()[:, None]).double().cpu())
    runs = {}
    for tag in ('dyn_chk1', 'dyn_chk0', 'static_chk1'):
        runs[tag] = dict(d={k_: v_.clone() for k_, v_ in d.items()}, X=torch.zeros(n, H, K, V, device=dev), TT=TT0.clone(), ph=ph0.clone(), o=[])
    # reference start: dec(checkpoint, phase TT - 1) + row 1's pending replay
    Sr = []
    for r in range(n):
        x = dec_ref(L, d, r, int(TT0[r]) - 1, ly)
        if r == 1:
            for (k_, a_, b_, v8) in pend0:
                x = a_[:, None, None] * (x - b_[:, None, None] * k_[:, :, None] * torch.einsum('hk,hkv->hv', k_, x)[:, None, :]) + (b_[:, None] * k_)[:, :, None] * v8[:, None, :]
        Sr.append(x)
    stats = dict(X_rel=[], o_rel=[], tuple_bytes_differ=0, chk01_differ=0, static_dyn_differ=0, commits=[], codec_rel_by_width={})
    for step in range(18):
        wr = mk_write(n, H, Hk, g)
        ph_before = runs['dyn_chk1']['ph'].clone(); te = runs['dyn_chk1']['TT'].clone()
        for tag, R in runs.items():
            if tag.startswith('dyn'):
                o = call(G7, L, R['d'], wr, R['X'], n, H, Hk, R['TT'], R['ph'], chk=tag.endswith('1')); advance(R['ph'], R['TT'])
            else:      # static arguments, one launch per row (the two rows have different phases)
                o = torch.empty(n * H, V, dtype=torch.bfloat16, device=dev)
                for r in range(n):
                    npr = int(R['ph'][r]); dr_ = {k_: v_[r:r + 1] for k_, v_ in R['d'].items()}
                    wr1 = dict(qc=wr['qc'].view(n, Hk, K)[r], kc=wr['kc'].view(n, Hk, K)[r], vc=wr['vc'].view(n, H, V)[r], gc=wr['gc'].view(n, H)[r], bc=wr['bc'].view(n, H)[r])
                    o1 = call(G7, L, dr_, wr1, R['X'][r:r + 1], 1, H, Hk, R['TT'][r:r + 1], static=(npr, int(npr == S)), pend=G7.carve(dr_))
                    o.view(n, H, V)[r] = o1.view(H, V)
                advance(R['ph'], R['TT'])
            R['o'].append(o)
        q, k, a, be, v = wvals(wr, n, H, Hk)
        D1 = runs['dyn_chk1']
        for r in range(n):
            x = Sr[r]; ar, br, kr, vr, qr = a[r][:, None, None], be[r], k[r], v[r], q[r]
            st = ar * x; kv = torch.einsum('hk,hkv->hv', kr, st); st = st + kr[:, :, None] * ((vr - kv) * br[:, None])[:, None, :]
            o_ref = torch.einsum('hk,hkv->hv', qr, st)
            xr = headrel(D1['X'][r].cpu().double(), st); orl = rel(D1['o'][-1].view(n, H, V)[r].cpu().double(), o_ref)
            stats['X_rel'].append(xr); stats['o_rel'].append(orl)
            check(f'b/{name}/s{step}/r{r}/X', xr <= 1e-4, dict(X_rel=xr, ph=int(ph_before[r])))
            check(f'b/{name}/s{step}/r{r}/o', orl <= 1e-2, dict(o_rel=orl, ph=int(ph_before[r])))
            if int(ph_before[r]) == S:      # commit: next checkpoint = the stored codes at the commit phase
                dq = dec_ref(L, D1['d'], r, int(te[r]), ly); Sr[r] = dq
                stats['commits'].append(dict(step=step, row=r, te=int(te[r]), X_rel=xr, dec_rel_max=headrel(dq, st)))
                for h, b in enumerate(bits):
                    stats['codec_rel_by_width'].setdefault(str(b), []).append(rel(dq[h], st[h]))
            else:
                c8, s8 = HK7.fp8_rows(wr['vc'].view(n, H, V)[r].float(), torch.float16)
                v8 = (c8.float() * s8.float()[:, None]).double().cpu()
                Sr[r] = st + (br[:, None] * kr)[:, :, None] * (v8 - vr)[:, None, :]
                sl = int(ph_before[r]); cv = G7.carve(D1['d'])
                dif = int((cv['pvc'][r, sl] != c8.view(torch.uint8)).sum()) + int((cv['pvs'][r, sl].view(H, 2)[:, 0] != s8.half()).sum())
                dif += int((cv['pg'][r, sl] != wr['gc'].view(n, H)[r]).sum()) + int((cv['pb'][((r * S + sl) * H) * 2:((r * S + sl) * H) * 2 + 2 * H:2] != wr['bc'].view(n, H)[r]).sum())
                dif += int((cv['pk'][r, sl].reshape(-1)[:Hk * K] != wr['kc'].view(n, Hk, K)[r].reshape(-1)).sum())
                stats['tuple_bytes_differ'] += dif
                check(f'b/{name}/s{step}/r{r}/tuple', dif == 0, dict(differ=dif))
        def bdiff(A_, B_):
            n_ = sum(int((A_['d'][k_].contiguous().view(torch.uint8) != B_['d'][k_].contiguous().view(torch.uint8)).sum()) for k_ in A_['d'])
            return n_ + int((A_['o'][-1] != B_['o'][-1]).sum())
        c01 = bdiff(runs['dyn_chk1'], runs['dyn_chk0']); sd = bdiff(runs['dyn_chk1'], runs['static_chk1'])
        stats['chk01_differ'] += c01; stats['static_dyn_differ'] += sd
        check(f'b/{name}/s{step}/chk01', c01 == 0, dict(differ=c01)); check(f'b/{name}/s{step}/static_dyn', sd == 0, dict(differ=sd))
    stats['X_rel_max'] = max(stats['X_rel']); stats['o_rel_max'] = max(stats['o_rel'])
    stats['codec_rel_by_width'] = {b: max(x) for b, x in stats['codec_rel_by_width'].items()}
    del stats['X_rel'], stats['o_rel']
    return stats


# ------------------------------------------------------------------ (c) p = 1 bitwise vs the deployed kernel
def test_c(name, ly, bits, w, Hk):
    g = torch.Generator().manual_seed(300 + ly); L = G0.Lay(bits, w, dev); H = L.H; n = 3
    d = mk_state(L, n, False, g)
    d['qp'] = torch.randint(0, 120, d['qp'].shape, dtype=torch.uint8, generator=g).to(dev); d['qv'] = torch.randint(0, 120, d['qv'].shape, dtype=torch.uint8, generator=g).to(dev)
    d['qps'] = (torch.rand(d['qps'].shape, generator=g) * 0.01).to(dev); d['qvs'] = (torch.rand(d['qvs'].shape, generator=g) * 0.01).to(dev)
    wr = mk_write(n, H, Hk, g); TT = torch.full((n,), 300, dtype=torch.int32, device=dev)
    out = {}
    for chk in (True, False):
        d1 = {k_: v_.clone() for k_, v_ in d.items()}; d2 = {k_: v_.clone() for k_, v_ in d.items()}
        X1 = torch.zeros(n, H, K, V, device=dev); X2 = X1.clone(); o1 = torch.empty(n * H, V, dtype=torch.bfloat16, device=dev); o2 = o1.clone()
        kw = dict(dm=DM, tt=TT, sb=TT, ly=ly)
        GS.step(wr['qc'], wr['kc'], wr['vc'], wr['gc'], wr['bc'], o1, L, d1, X1, L.xcls, 1, n, H, Hk, K, V, M, NW=4, per=PER, chk=chk, **kw)
        pb = dict(pk=torch.zeros(n, 3, Hk, K, dtype=torch.bfloat16, device=dev), pg=torch.zeros(n, 3, H, device=dev), pb=torch.zeros(n, 3, H, dtype=torch.bfloat16, device=dev),
                  prc=torch.zeros(n, 3, H, K, dtype=torch.uint8, device=dev), prs=torch.zeros(n, 3, H, device=dev), pvc=torch.zeros(n, 3, H, V, dtype=torch.uint8, device=dev), pvs=torch.zeros(n, 3, H, device=dev))
        G7.step7(wr['qc'], wr['kc'], wr['vc'], wr['gc'], wr['bc'], o2, L, d2, X2, L.xcls, 1, n, H, Hk, K, V, M, pb, 0, 0, 1, per=PER, chk=chk, **kw)
        dif = sum(int((d1[k_].contiguous().view(torch.uint8) != d2[k_].contiguous().view(torch.uint8)).sum()) for k_ in d1) + int((o1 != o2).sum())
        if chk: dif += int((X1 != X2).sum())
        out[f'chk{int(chk)}'] = dif
        check(f'c/{name}/chk{int(chk)}', dif == 0, dict(differ=dif))
    return out


t0 = time.time()
for (name, ly, bits, w, Hk) in layers():
    tA = time.time(); ra = test_a(name, ly, bits, w, Hk)
    tB = time.time(); rb = test_b(name, ly, bits, w, Hk)
    tC = time.time(); rc = test_c(name, ly, bits, w, Hk)
    res['tests'][name] = dict(bits_hist={b: bits.count(b) for b in sorted(set(bits))}, a=ra, b=rb, c=rc, sec=dict(a=tC - tA, b=tC - tB, total=time.time() - tA))
    print(name, json.dumps(dict(a={r: {k_: v_ for k_, v_ in x.items() if k_ != 'commit_dec_rel_by_width'} for r, x in ra.items()}, b={k_: v_ for k_, v_ in rb.items() if k_ != 'commits'}, c=rc)), flush=True)
if A.orig:
    spec = importlib.util.spec_from_file_location('gdn187k_orig', A.orig); OM = importlib.util.module_from_spec(spec); spec.loader.exec_module(OM)
    name, ly, bits, w, Hk = layers()[0]
    res['orig_a'] = test_a(name, ly, bits, w, Hk, mod=OM, orig=True)
    print('orig (a)', json.dumps(res['orig_a']), flush=True)
res['wall_s'] = time.time() - t0; res['PASS'] = not res['fail']; res['n_fail'] = len(res['fail']); res['fail'] = res['fail'][:50]
json.dump(res, open(A.out, 'w'), indent=1, default=str)
print('PASS' if res['PASS'] else f"FAIL ({res['n_fail']})", flush=True)
