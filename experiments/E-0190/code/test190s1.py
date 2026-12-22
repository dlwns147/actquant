"""E-0190 stage 1 tests of the engine kernel codeq/gdn190r.py. usage: test190s1.py cpu | compile | gpu [--table T.npz] [--rec REC.pt] [--basis basis_all.npz]
cpu      the kernel SOURCES (deployed gdn126s and gdn190r) executed program by program on the CPU (trishim190), so no GPU is needed
compile  the real Triton compiler, no GPU: gdn190r at every width + the deployed 2-bit kernel with CHK = 1, for the RTX PRO 6000 (sm_120) and the L40S (sm_89)
gpu      the same checks with the compiled kernels at 48 rows and the HX1017 plan, plus the time per step (to be launched on a GPU by hand)
Checks, on one layer over several consecutive steps (mode 1 = HX, 2 = RSR-W, 3 = FLIP, 0 = fp32 row):
 K1 mode-1 rows: codes, aux, queue, output == the deployed launch (CHK = 0, no RSR kernel), every byte      K2 RSR / FLIP rows: aux, queue and output of the same step == deployed; codes differ
 K3 lam = 0: every byte of every row == deployed      K4 codes == replay190.candidates + replay190.rsr (verbatim, on the CPU) for the same om, stored rf, c and phase
 K5 the same with the codec's own fit (replay187d.CodecD) instead of the stored factors: equal wherever rf and c are equal      K6 array sizes unchanged, no write outside the coded words
 R1 real records: om and decoded state of RSR-W and FLIP from replay190.run_chunk (closed loop, own trajectory) -> encode + RSR kernel gives the same decoded state"""
import os, sys, json, time, types, argparse
import numpy as np, torch
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', 'codeq')]
import calw190 as CW, replay190 as R9, fit190all as FA, replay187 as RP, replay187d as RD, packed98 as P, gdn126 as G
K = V = 128; M = 8; NAMES = ('codes', 'aux', 'qp', 'qps', 'qv', 'qvs'); fails = []
def check(c, m): print(('ok   ' if c else 'FAIL ') + m, flush=True); (None if c else fails.append(m))
def raw(t): return t.contiguous().reshape(t.shape[0], -1).contiguous().view(torch.uint8)
CPU = torch.device('cpu')


class StoredFit:
    """replay187d.CodecD.q with given row / column factors instead of the fit (same rounding and decode expressions)"""
    def __init__(s, cod, rf, c, z0): s.D, s.rf, s.c, s.z = cod.D, rf, c, z0
    def q(s, x, bits, w, t, psi):
        rf, c, z = s.rf, s.c, s.z.clone(); dec = (rf * c) * z; i2 = (bits == 2).nonzero()[:, 0]
        if i2.numel(): z[i2], dec[i2] = s.D.enc_mode(1, x[i2], (rf * c)[i2], RP.quad(t[i2], psi[i2]))
        return dec, z, rf, c


def unpack(L, d, r, h):
    """signed levels z and factors rf [K, V], c [1, V] of one (row, head) as stored (CPU)"""
    b, co, ao, nb, na = L.heads[h]; z = P.unpack_codes(d['codes'][r:r + 1, co:co + nb].cpu().reshape(1, K, -1), b).float()[0]; ax = d['aux'][r, ao:ao + na].cpu().float(); nr = K * V // 32 if b == 2 else K
    return (z * 2 - 3 if b == 2 else z - (2 ** (b - 1) - 1)), ax[:nr].view(K, -1).repeat_interleave(32 if b == 2 else V, 1), ax[nr:][None]


def make_layer(bits, m, dev, seed):
    g = torch.Generator().manual_seed(seed); H = len(bits); L = G.Lay(torch.tensor(bits), torch.rand(H, K, generator=g) + 0.5, dev); rn = lambda *s: torch.randn(*s, generator=g)
    codes = torch.zeros(m, L.NB, dtype=torch.uint8); aux = torch.zeros(m, L.NA, dtype=torch.float16)
    for h, (b, co, ao, nb, na) in enumerate(L.heads):
        nl = 4 if b == 2 else 2 ** b - 1; o = (nl / 2 + rn(m, K, V) * nl / 6).floor().clamp(0, nl - 1); codes[:, co:co + nb] = P.pack_codes(o, b).reshape(m, -1)
        nr = K * V // 32 if b == 2 else K; aux[:, ao:ao + nr] = (0.1 + 0.2 * torch.rand(m, nr, generator=g)).half(); aux[:, ao + nr:ao + na] = ((0.1 + 0.2 * torch.rand(m, V, generator=g)) * (1 if b == 2 else 4 / nl)).half()
    f8 = lambda x: ((x / (x.abs().amax(-1, keepdim=True) / 448)).to(torch.float8_e4m3fn).view(torch.uint8), x.abs().amax(-1) / 448); (cp, sp), (cv, sv) = f8(rn(m, M, H, K) * 0.05), f8(rn(m, M, H, V) * 0.5)
    return L, {n: t.to(dev) for n, t in dict(codes=codes, aux=aux, qp=cp, qps=sp, qv=cv, qvs=sv).items()}


def inputs(m, H, Hk, dev, seed):
    g = torch.Generator().manual_seed(seed); rn = lambda *s: torch.randn(*s, generator=g)
    return tuple(t.contiguous().to(dev) for t in (rn(m * Hk, K).bfloat16(), rn(m * Hk, K).bfloat16(), (rn(m * H, V) * 0.5).bfloat16(), torch.log(0.95 + 0.049 * torch.rand(m * H, generator=g)), (0.1 + 0.8 * torch.rand(m * H, generator=g)).bfloat16()))


def deployed(GS, L, d, X, inp, Hk, tt, ly, mode=None, chk=False):
    """the S-plan launch of the engine (env187: auto_max switches with E168_QUOT, E163_RC0; quad)"""
    os.environ.update(E163_RC0='1', E168_QUOT='1'); per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); assert all(z['fd'] == 0 and z['dx'] == 0 and z.get('rc', 0) == 0 for z in per.values())
    m = d['codes'].shape[0]; o = torch.zeros(m * L.H, V, dtype=torch.bfloat16, device=X.device)
    GS.step(*inp, o, L, d, X, L.xcls, True, m, L.H, Hk, K, V, M, NW=4, per=per, mode=mode, msel=-1 if mode is None else 1, chk=chk, dm=1, tt=tt, sb=tt, ly=ly); return o


def compare_replay(L, d, X, z_hx, tt, ut, rows, ly, lam, cod, fit=False):
    """K4 / K5 for the given (row, kind): (codes compared, codes that differ, heads, heads with other factors, differing codes in heads with equal factors, changed share by width)"""
    n = df = dq = nh = nf = 0; sh = {}
    for r, kd in rows:
        x = X.view(-1, L.H, K, V)[r].cpu(); bits = torch.tensor(L.bits); t = torch.full((L.H,), int(tt[r])); psi = cod.psi([(ly, h) for h in range(L.H)], CPU); zs, rf, c = (torch.stack(q) for q in zip(*(unpack(L, d, r, h) for h in range(L.H))))
        cd = cod if fit else StoredFit(cod, rf, c, z_hx[r]); w = L.w.cpu(); dec, alt, ok, _ = R9.candidates(cd, x, bits, w, t, psi); fl = R9.rsr(dec - x, alt - x, ok, ut[kd].cpu()[..., :8], torch.full((L.H,), float(lam)))
        _, z0, rf2, c2 = cd.q(x, bits, w, t, psi); qm, u = RD.levels(bits); up = torch.where(((dec - x) < 0) == (rf2 * c2 > 0), 1.0, -1.0); zr = torch.where(fl, z0 + u * up, z0); e = zr != zs
        eq = ((rf2 == rf).flatten(1).all(1) & (c2.expand_as(rf) == c.expand_as(rf)).flatten(1).all(1)); n += e.numel(); df += int(e.sum()); dq += int(e[eq].sum()); nh += L.H; nf += int((~eq).sum())
        for h, b in enumerate(L.bits): sh.setdefault(b, []).append(float((zs[h] != z_hx[r][h]).float().mean()))
    return n, df, nh, nf, dq, {b: round(float(np.mean(v)), 4) for b, v in sorted(sh.items())}


def kernel_checks(GS, G9, bits, modes, dev, UTs, layers, steps, Hk, crows):
    """crows: rows (mode >= 2) whose codes are compared with replay190 (CPU, slow)"""
    cod = RD.CodecD(CPU); m = len(modes); H = len(bits[layers[0]]); mode = torch.tensor(modes, dtype=torch.int32, device=dev); r1 = mode == 1; r2 = mode >= 2; tot = np.zeros(5, int); fit = np.zeros(5, int); bad = {k: 0 for k in ('K1', 'K2', 'K3', 'K6')}; chg = []; shares = []
    for ly in layers:
        ut = UTs[:, ly].contiguous().to(dev); L, d = make_layer(bits[ly], m, dev, 10 + ly); tt = torch.arange(m, dtype=torch.int32, device=dev) * 7 + 37; X = torch.zeros(m, H, K, V, device=dev); st = torch.zeros(m, H, 3, device=dev); sizes = {n: (d[n].shape, d[n].dtype) for n in NAMES}
        for s in range(steps):
            inp = inputs(m, H, Hk, dev, 1000 * ly + s); ref = {n: t.clone() for n, t in d.items()}; d0 = {n: t.clone() for n, t in d.items()}; X0 = torch.zeros_like(X); o = deployed(GS, L, ref, X0, inp, Hk, tt, ly)
            run = lambda dd, lam: (deployed(GS, L, dd, X, inp, Hk, tt, ly, mode.clamp(max=1), True), G9.step(L, dd, X, mode, tt, ut, st, lam, ly, 1))[0]
            oz = run(d0, 0.0); lv = mode > 0; bad['K3'] += sum(int((raw(d0[n])[lv] != raw(ref[n])[lv]).sum()) for n in NAMES) + int((oz.view(m, -1)[lv] != o.view(m, -1)[lv]).sum()); assert float(st[..., 0].abs().max()) == 0; st.zero_()
            on = run(d, 32.0); bad['K1'] += sum(int((raw(d[n])[r1] != raw(ref[n])[r1]).sum()) for n in NAMES) + int((on.view(m, -1)[r1] != o.view(m, -1)[r1]).sum())
            bad['K2'] += sum(int((raw(d[n])[r2] != raw(ref[n])[r2]).sum()) for n in NAMES[1:]) + int((on.view(m, -1)[r2] != o.view(m, -1)[r2]).sum()); chg.append(float((d['codes'][r2] != ref['codes'][r2]).float().mean())); bad['K6'] += sum((d[n].shape, d[n].dtype) != sizes[n] for n in NAMES)
            z_hx = {r: torch.stack([unpack(L, ref, r, h)[0] for h in range(H)]) for r in crows}; rw = [(r, modes[r] - 2) for r in crows]; a = compare_replay(L, d, X, z_hx, tt, ut, rw, ly, 32.0, cod); b = compare_replay(L, d, X, z_hx, tt, ut, rw, ly, 32.0, cod, True); tot += a[:5]; fit += b[:5]; shares.append(a[5])
            zf = torch.stack([(unpack(L, d, r, h)[0] != z_hx[r][h]).float().mean() for r in crows for h in range(H)]).view(len(crows), H); bad['K6'] += int((zf - st[crows][..., 0].cpu()).abs().max() > 1e-6); st.zero_(); tt += 1
    check(bad['K1'] == 0, f'K1 HX rows beside RSR rows == deployed launch: {bad["K1"]} bytes differ'); check(bad['K2'] == 0 and min(chg) > 0, f'K2 RSR / FLIP rows: aux, queue, output == deployed, {bad["K2"]} bytes differ; {min(chg):.3f} to {max(chg):.3f} of their code bytes change')
    check(bad['K3'] == 0, f'K3 lam = 0 == deployed codes, aux, queue, output in every row: {bad["K3"]} bytes differ'); check(tot[1] == 0, f'K4 codes == replay190 rule (stored factors): {tot[1]} of {tot[0]} differ, {tot[2]} heads; share changed by width {shares[0]}')
    check(fit[4] == 0, f'K5 codes == replay190 with its own fit: {fit[4]} differ in heads with equal rf, c; {fit[3]} of {fit[2]} heads have another rf or c (reduction order), {fit[1]} codes differ there'); check(bad['K6'] == 0, 'K6 array sizes and types unchanged; the kernel\'s own count of changed codes is right')


def record_check(GS, G9, enc, dev, rec, basis, heads, Ts, lam=32.0):
    """R1: replay190's own closed-loop states on recorded inputs. One pseudo-layer per head (layer index and head index of the plan, so the phase is right)"""
    R = torch.load(rec, map_location='cpu', weights_only=False); z = np.load(basis); B = {k: z[k] for k in z.files if k[:2] in ('U_', 'ev')}; pos = {tuple(x): i for i, x in enumerate(z['heads'].tolist())}; cod = RD.CodecD(dev); n = df = nf = dq = dr = 0; w = {}
    UT = FA.table(B, [tuple(x) for x in z['heads'].tolist()], R['NL'], R['H'])
    for T_ in Ts:
        db = {}; Rt = dict(R, T=T_, inputs={k: v[:T_] for k, v in R['inputs'].items()}); _, arms = R9.run_chunk(Rt, heads, cod, dev, {'all': B}, [pos[h] for h in heads], (lam,), track=(), dbg=db); na = len(arms); ix = [[a[0] for a in arms].index(x) for x in ('RSR-W', 'FLIP')]; tt0 = R['init'][0]['TT0']
        for i, (j, h) in enumerate(heads):
            b = int(R['layers'][j]['bits'][h]); om = torch.stack([db['om'][i * na + x] for x in ix]).float(); On = torch.stack([db['O'][i * na + x] for x in ix]).float().cpu(); wt = R['layers'][j]['w'][h]
            z_, rf, c, dec = enc(GS, G9, om, b, wt, j, h, tt0 + T_ - 1, UT[:, j, h], lam, dev); t2 = torch.full((2,), tt0 + T_ - 1, device=dev); _, _, rf2, c2 = cod.q(om, torch.full((2,), b, device=dev), wt[None].repeat(2, 1).to(dev), t2, cod.psi([(j, h)] * 2, dev))
            bt, wt2, ps = torch.full((2,), b, device=dev), wt[None].repeat(2, 1).to(dev), cod.psi([(j, h)] * 2, dev); d0, alt, ok, _ = R9.candidates(cod, om, bt, wt2, t2, ps)      # the rule itself is evaluated on the CPU:
            fl = R9.rsr((d0 - om).cpu(), (alt - om).cpu(), ok.cpu(), UT[:, j, h, :, :8], torch.full((2,), lam)); Oc = torch.where(fl, alt.cpu(), d0.cpu()); dr += int((Oc != On).sum()); On = Oc      # torch sums in another order on the GPU
            e = dec != On; eq = ((rf == rf2.cpu()).flatten(1).all(1)) & ((c == c2.cpu()).flatten(1).all(1)); n += e.numel(); df += int(e.sum()); nf += int((~eq).sum()); dq += int(e[eq].sum()); w[b] = w.get(b, 0) + 2
    check(dq == 0, f'R1 decoded state after the write == replay190 RSR-W / FLIP on {R["rid"]} (writes {[t - 1 for t in Ts]}, heads x arms x writes by width {dict(sorted(w.items()))}): {dq} of {n} values differ where rf, c agree; {nf} of {sum(w.values())} encodes have another rf or c, {df} values differ there')
    check(dr <= (0 if dev.type == 'cpu' else 1e-3 * n), f'R1 the reference evaluated on the CPU == the state replay190 itself carried on {dev}: {dr} of {n} values differ (on a GPU: rounding ties of its own sum order, limit 0.1 %)')


def enc_one(GS, G9, om, b, wt, j, h, te, ut, lam, dev):
    """encode the given pre-encode states om [2, K, V] with the deployed kernel (a step with a = 1, beta = 0, empty queue whose stored state is om cannot be posed, so the deployed _enc itself is
    launched on om) and then the RSR kernel; returns (levels, rf, c, decoded state)"""
    H = 32; L1 = G.Lay(torch.tensor([b] * H), torch.ones(H, K), dev); hl = torch.tensor([h], dtype=torch.int32, device=dev); L = types.SimpleNamespace(H=H, NB=L1.NB, NA=L1.NA, meta=L1.meta, heads=L1.heads, xcls=[(b, hl)], bits=L1.bits)
    d = dict(codes=torch.zeros(2, L.NB, dtype=torch.uint8, device=dev), aux=torch.zeros(2, L.NA, dtype=torch.float16, device=dev)); X = torch.zeros(2, H, K, V, device=dev); X[:, h] = om; tt = torch.full((2,), te, dtype=torch.int32, device=dev)
    enc_launch(GS)[(2,)](X, d['codes'], d['codes'].view(torch.int32), d['aux'], L.meta, wt.to(dev).float().contiguous(), tt, h, j, L.NB, L.NA, H=H, K=K, V=V, BC=b, num_warps=4, enable_fp_fusion=False)
    UTl = torch.zeros(2, H, K, 9, device=dev); UTl[:, h] = ut.to(dev); G9.step(L, d, X, torch.tensor([2, 3], dtype=torch.int32, device=dev), tt, UTl, torch.zeros(2, H, 3, device=dev), lam, j, 1)
    z, rf, c = (torch.stack(q) for q in zip(*(unpack(L, d, r, h) for r in (0, 1)))); sp = rf * c
    if b == 2: import dithlib170 as D; dec = D.dec_mode(1, sp, z, RP.quad(torch.tensor([te, te]), D.psi32(D.keys(j, torch.tensor([h]), K, V, CPU)).repeat(2, 1, 1)))
    else: dec = sp * z
    return z, rf, c, dec


ENC_SRC = '''
import triton
import triton.language as tl
from gdn98k import _half
from gdn126s import _enc


@triton.jit
def _enc_only(X, CODES, C32, AUX, META, W, TT, h, LY, NB, NA, H: tl.constexpr, K: tl.constexpr, V: tl.constexpr, BC: tl.constexpr):
    """test launcher: the deployed fit and encode (gdn126s, RC = 0) on a given pre-encode state"""
    r = tl.program_id(0); kk = tl.arange(0, K)
    abase = r.to(tl.int64) * NA + tl.load(META + h * 4 + 2); cbase = r.to(tl.int64) * NB + tl.load(META + h * 4 + 1); xb = (r * H + h).to(tl.int64) * K * V
    te = tl.load(TT + r).to(tl.uint32); kbase = ((LY * 64 + h) * 128 + r * 0).to(tl.uint32); w = tl.load(W + kk); rs = tl.zeros([K], tl.float32)
    for cb in range(0, V // 32):
        cc_ = cb * 32 + tl.arange(0, 32)
        rs = rs + tl.sum(tl.abs(tl.load(X + xb + kk[:, None] * V + cc_[None, :])), 1)
    rfv = _half(tl.math.sqrt_rn(tl.div_rn(tl.maximum(rs * (1.0 / V), 1e-20), w)))
    for cb in range(0, V // 32):
        cc_ = cb * 32 + tl.arange(0, 32)
        x = tl.load(X + xb + kk[:, None] * V + cc_[None, :])
        _enc(x, w, rfv, CODES, C32, AUX, cbase, abase, kk, cc_, cb, K, V, 32, BC, 0, 0, 0 if BC == 2 else 1, 0, 1 if BC == 2 else 0, te, te, kbase)
'''
_EL = {}


def enc_launch(GS):
    """_enc_only against the given gdn126s module (stand-in or compiled)"""
    if id(GS) not in _EL:
        import tempfile, importlib.util
        f = os.path.join(tempfile.mkdtemp(), 'enc_only190.py'); open(f, 'w').write(ENC_SRC); keep = {}
        if getattr(GS, '_shim', None): keep = {n: sys.modules.get(n) for n in GS._shim}; sys.modules.update(GS._shim)
        try: sp = importlib.util.spec_from_file_location('enc_only190', f); mod = importlib.util.module_from_spec(sp); sp.loader.exec_module(mod)
        finally:
            for n, v in keep.items(): sys.modules.pop(n, None) if v is None else sys.modules.__setitem__(n, v)
        _EL[id(GS)] = mod._enc_only
    return _EL[id(GS)]


def tables(path, NL, H):
    if path: return torch.tensor(np.load(path)['UT'])
    U = torch.stack([R9.rand_basis([(j, h) for j in range(NL) for h in range(H)], 8, s) for s in (1, 2)]).view(2, NL, H, K, 8); U = U * torch.linspace(1.6, 0.4, 8).sqrt(); return torch.cat([U, (U * U).sum(-1, keepdim=True)], -1)


def pick(rec, n):
    """n heads of every width, spread over the layers, + head (18, 4)"""
    R = torch.load(rec, map_location='cpu', weights_only=False); by = {}
    for j in range(R['NL']):
        for h in range(R['H']): by.setdefault(int(R['layers'][j]['bits'][h]), []).append((j, h))
    return sorted({x for v in by.values() for x in v[::max(1, len(v) // n)][:n]} | {(18, 4)})


def main():
    p = argparse.ArgumentParser(); p.add_argument('part', choices=['cpu', 'compile', 'gpu']); p.add_argument('--table', default=''); p.add_argument('--rec', default=''); p.add_argument('--basis', default=''); p.add_argument('--n', type=int, default=6); a = p.parse_args(); torch.manual_seed(0)
    if a.part == 'cpu':
        import trishim190 as TS
        ms = TS.load_mods(); fk = TS.fake(); ms.gdn126s._shim = dict(fk, gdn98k=ms.gdn98k, gdn126s=ms.gdn126s); UT = tables(a.table, 24, 32); b8 = {3: [2, 3, 4, 6, 8, 2, 3, 2], 18: [8, 2, 2, 4, 6, 3, 2, 4]}
        U8 = UT[:, :, :8]; kernel_checks(ms.gdn126s, ms.gdn190r, b8, [1, 2, 3, 0], CPU, U8, [3, 18], 2, 4, [1, 2])
        if a.rec: record_check(ms.gdn126s, ms.gdn190r, enc_one, CPU, a.rec, a.basis, pick(a.rec, a.n), (1, 12))
    elif a.part == 'compile': compile_all()
    else: gpu(a)
    print('ALL PASS' if not fails else f'{len(fails)} FAILED: {fails}'); sys.exit(1 if fails else 0)


def compile_all():
    import gdn126s as GS, gdn190r as G9
    from triton.runtime.driver import driver
    from triton.backends.compiler import GPUTarget
    for cap in (120, 89):
        dev = cap; driver.set_active(types.SimpleNamespace(get_current_device=lambda dev=dev: dev, get_current_stream=lambda d: 0, get_current_target=lambda cap=cap: GPUTarget('cuda', cap, 32), get_device_capability=lambda d=0, cap=cap: (cap // 10, cap % 10)))
        L, d = make_layer([2, 3, 4, 6, 8, 2, 2, 3], 2, CPU, 1); H = 8; m = 2; X = torch.zeros(m, H, K, V); mode = torch.tensor([1, 2], dtype=torch.int32); tt = mode.clone()
        for g, args, kw in G9.launches(L, d, X, mode, tt, torch.zeros(2, H, K, 9), torch.zeros(m, H, 3), 32.0, 3, 1):
            t = time.time(); k = G9._rsr.warmup(*args, grid=g, **kw); asm = k.asm; check('ptx' in asm and len(asm['ptx']) > 0 and 'cubin' in asm, f'C1 sm_{cap} gdn190r BC {kw["BC"]}: compiled in {time.time() - t:.1f} s; fma in the source kernel {asm["ptx"].count("fma.rn.f32")} (8 written), ptx lines {asm["ptx"].count(chr(10))}, shared memory {k.metadata.shared} B')
        o = torch.zeros(m * H, V, dtype=torch.bfloat16); inp = inputs(m, H, 4, CPU, 1); os.environ.update(E163_RC0='1', E168_QUOT='1'); per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max'])
        for b in (2, 3, 4, 6, 8): enc_launch(GS).warmup(X, d['codes'], d['codes'].view(torch.int32), d['aux'], L.meta, L.w[0].contiguous(), tt, 0, 3, L.NB, L.NA, grid=(2,), H=H, K=K, V=V, BC=b, num_warps=4, enable_fp_fusion=False)
        check(True, f'C3 sm_{cap} test launcher of the deployed encoder compiles at every width')
        rec = []; real = GS._sts; GS._sts = types.SimpleNamespace(); fk = type('F', (), {'__getitem__': lambda s, g: (lambda *a_, **k_: rec.append((g, a_, k_)))})(); GS._sts = fk
        try: GS.step(*inp, o, L, d, X, L.xcls, True, m, H, 4, K, V, M, NW=4, per=per, mode=mode, msel=1, chk=True, dm=1, tt=tt, sb=tt, ly=3)
        finally: GS._sts = real
        for g, a_, k_ in rec: t = time.time(); k = real.warmup(*a_, grid=g, **k_); check('cubin' in k.asm, f'C2 sm_{cap} deployed kernel with CHK = 1, BC {k_["BC"]}: compiled in {time.time() - t:.1f} s')


def gpu(a):
    import gdn126s as GS, gdn190r as G9
    dev = torch.device('cuda'); print(torch.cuda.get_device_name()); PL = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; ks = sorted(PL); bits = {j: [int(b) for b in PL[k][0]] for j, k in enumerate(ks)}; H = len(bits[0]); UT = tables(a.table, len(ks), H)
    kernel_checks(GS, G9, bits, ([1, 2, 3, 0] * 12), dev, UT, [0, 11, 18], 3, 16, [1, 2, 45, 46])
    if a.rec: record_check(GS, G9, enc_one, dev, a.rec, a.basis, pick(a.rec, 3 * a.n), (1, 12, 100))
    m = 48; Ls = [make_layer(bits[j], m, dev, j) for j in range(len(ks))]; X = torch.zeros(m, H, K, V, device=dev); tt = torch.full((m,), 50, dtype=torch.int32, device=dev); st = torch.zeros(m, H, 3, device=dev); inp = inputs(m, H, 16, dev, 5); uts = [UT[:, j].contiguous().to(dev) for j in range(len(ks))]
    for nm, md in (('all 48 rows RSR', 2), ('no RSR row', 1)):
        mode = torch.full((m,), md, dtype=torch.int32, device=dev); m1 = mode.clamp(max=1); t = [0.0, 0.0]
        for rep in range(12):
            for q in (0, 1):
                torch.cuda.synchronize(); t0 = time.time()
                for j, (L, d) in enumerate(Ls):
                    deployed_fast(GS, L, d, X, inp, tt, j, m1) if q == 0 else G9.step(L, d, X, mode, tt, uts[j], st, 32.0, j, 1)
                torch.cuda.synchronize(); t[q] += (time.time() - t0) * (rep >= 2)
        print(f'     time per decode step, 24 layers, {nm}: deployed state kernels {t[0] * 100:.2f} ms, RSR kernels {t[1] * 100:.2f} ms', flush=True)
        if md == 2: check(t[1] * 100 < 60, f'T1 RSR adds {t[1] * 100:.1f} ms per step at 48 rows (limit 60 ms: 11 batches x ~10,300 steps stay under 3 GPU-h with the 28 ms deployed step)')


_PER = {}


def deployed_fast(GS, L, d, X, inp, tt, j, mode):
    if not _PER: _PER.update(GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']))
    m = mode.shape[0]; o = torch.empty(m * L.H, V, dtype=torch.bfloat16, device=X.device); GS.step(*inp, o, L, d, X, L.xcls, True, m, L.H, 16, K, V, M, NW=4, per=_PER, mode=mode, msel=1, chk=True, dm=1, tt=tt, sb=tt, ly=j)


if __name__ == '__main__': main()
