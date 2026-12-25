"""mix79.py (step 79) = mix70.py with a REAL-VALUED per-head scale s of the residual (npz s [24, 32], > 0, not 2; 1 = the codec bit for bit). mix70.py (step 70) = mix68.py with the live residual added back in the freed (row, layer) pairs (mode 0, 'stopq@layers'):  X' = law(X) + s R,  R = codec(X) - law(X).
X is the triple (M, P, V) in FP32: matrix and the 8 queued writes as factors, as the deployed state is stored. E194_S = 0 | 1 | rand (+-1, one draw per row, layer, head and write; E194_SEED).
HOW THE CODEC IS APPLIED TO AN FP32 M0. Only the first stage of the write reads the stored state. It is copied as mix70k._sts70 with FP32 inputs for M0 and the queue; it writes T, scales and first codes where the
deployed launch does. Everything after it is the deployed kernel itself, started on the free rows: cmp191k._comp (X', nearest codes, guard) with M0 = the slab, gdn190r._rsr, and the decode cmp191k._m0 with
the phase of this write (TT + 1 - 1). Then mix70k._mix70 makes the new slab. At s = 1 the slab IS the decode of the stored codes and PF, VF ARE the decoded FP8 queue, the numbers the deployed path decodes next.
QUEUE. The residual is taken factor by factor (p and v), so at s = -1 a new item has the mirrored errors dp, dv; its product differs from law - R of the product by 2 dp dv' (second order, size in test).
PER HEAD. E194_SMAP = npz with 's' [24, 32], 0 law | 1 real codec | 2 random sign; replaces E194_S inside the freed layers (E194_S = 0 / 1 / rand is the constant map, the same code). Every kernel program is one
(row, head), so heads of one layer do not touch each other's scales, codes, guard, RSR or queue.
ENTRY (E194_ENTRY = auto). split: M0 and queue are taken over as stored (needed for s = 1); merge: matrix := M0 + queue, queue := 0 as in lin191 / mix68 (needed for s = 0). auto, by head: merge for 0, split for 1 and 2.
E194_SHADOW = 1 (check, small batches): on the inputs of this very run, (a) the FP32 state of mix68 runs beside and supplies the output of the s = 0 heads (all heads 0: tokens must equal mix68's bit for bit), largest
relative state difference reported; (b) the deployed kernels run beside on stored codes and the values that differ in the s = 1 heads are counted (matrix, queue, output; 0 = the codec, bit for bit).
Output OUT.res.npz: st [row, layer, head, mix70k.NAMES] and qe (sum over writes of the queue residual energy), beside OUT.cmp.npz, OUT.rsr.npz (which here count the codec runs of the free layers too).
usage: mix70.py --spec S --out O | test [writes] | compile | ktest [writes] (GPU, synthetic layers: bytes against the deployed kernels, time)"""
import os, sys, json, time, types, zlib
import numpy as np, torch
MODE_S = os.environ.get('E194_S', '0'); assert MODE_S in ('0', '1', 'rand'); SEED = int(os.environ.get('E194_SEED', '0')); ENTRY = os.environ.get('E194_ENTRY', 'auto'); SHADOW = os.environ.get('E194_SHADOW') == '1'; SMAP = os.environ.get('E194_SMAP', '')
assert ENTRY in ('auto', 'split', 'merge') and not (SHADOW and ENTRY != 'auto'); M_ = 8
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(D0, *x) for x in (('..', '..', 'E-0191', 'code'), ('..', '..', 'E-0190', 'code'), ('..', '..', 'E-0190', 'codeq'))]


def smap():
    """[24, 32] int64: 0 law | 1 codec | 2 random sign"""
    if not SMAP: return torch.full((24, 32), ('0', '1', 'rand').index(MODE_S))
    z = np.asarray(np.load(SMAP)['s'], np.float32); assert z.shape == (24, 32) and (z > 0).all() and (z < 30).all() and not (z == 2).any(), (SMAP, z.shape); return torch.tensor(z)
def signs(key, t, ly, sm):
    """s [m, H] fp32 for the write with encode count t [m]; key [m] int64 < 2^32 = seed and row id; sm [H] or [m, H] = 0 | 1 | 2"""
    import dithlib170 as D; H = sm.shape[-1]; dev = key.device
    u = D.H(D.H(key[:, None] ^ D.H(torch.arange(H, device=dev) + 64 * ly + 0x51A70000)[None]) ^ D.H(t.long()[:, None] + 0x7A000000)); return torch.where(sm == 2, ((u >> 31) & 1).float() * 2 - 1, sm.float())
def row_keys(names, seed): return torch.tensor([zlib.crc32(f'{seed}|{n}'.encode()) for n in names], dtype=torch.long)


def new_buf(m, H, dev, slab):
    import mix70k as K7; z = lambda *s: torch.zeros(*s, device=dev); return dict(M=slab, P=z(m, M_, H, 128), V=z(m, M_, H, 128), s=z(m, H), EX=z(m, H, 256), QE=z(m, H), ST=z(m, H, K7.NS), RP=z(m, H, K7.NR))


def free_write(K7, K9, G9, L, d, b, inp, o, SS, Y, mode, me, tt, ly, per, co, cs, kap, tau, la, ut, st, lam, l2, Hk, codec=None):
    """one write of one layer. mode 0 rows: free; me = mode with 0 -> 2. codec() = the deployed launches of the other rows (m0 -> Y, state step -> SS)"""
    q, k, v, g, be = inp
    fm = (mode == 0).int() * 2
    if codec: codec(); K9.comp(L, d, SS, Y, k, g, be, co, cs, mode, tt, kap, tau, ly, 1, l2, Hk)
    for gr, a, kw in K7.sts70_launches(L, d, b, q, k, v, g, be, o, SS, mode, tt, ly, per, l2, Hk): K7._sts70[gr](*a, **kw)
    K9.comp(L, d, SS, b['M'], k, g, be, co, cs, fm, tt, kap, tau, ly, 1, l2, Hk)
    G9.step(L, d, SS, me, tt, ut, st, lam, ly, 1)
    K9.m0(L, d, Y, fm, tt + 1, ly, 1)
    gr, a, kw = K7.mix70_launch(L, b, Y, k, g, be, la, mode, l2, Hk); K7._mix70[gr](*a, **kw)


def take(d, r, dec):
    """entry 'split': (M0, P, V) of row r as the deployed kernel decodes them; dec [H, K, V] = K9.m0 of the row"""
    f8 = lambda c, s: c[r].view(torch.float8_e4m3fn).float() * d[s][r][..., None]; return dec, f8(d['qp'], 'qps'), f8(d['qv'], 'qvs')


# ---------------------------------------------------------------- tests
CPU = torch.device('cpu')


def part(n, stop, _c={}):
    """cmp191 / lin191 up to a line: their formulas without their driver part, which patches the reference fit used here"""
    if n not in _c: f = next(q for q in (os.path.join(x, n + '.py') for x in sys.path) if os.path.exists(q)); src = open(f).read(); m = types.ModuleType(n + '_part'); m.__file__ = f; exec(compile(src[:src.index(stop)], f, 'exec'), m.__dict__); _c[n] = m
    return _c[n]
refs = lambda: (part('cmp191', '# ---------------------------------------------------------------- driver'), part('lin191', 'if len(sys.argv) > 1'))


class Stored:
    """the reference codec with the scales the kernel stored (used only in heads where its own fit gives another half-precision scale: another summation order)"""
    def __init__(s, cod, rf, c): s.D, s.rf, s.c = cod.D, rf, c
    def q(s, x, bits, w, t, psi):
        import replay187 as RP, replay187d as RD; two = (bits == 2)[:, None, None]; qm = RD.levels(bits)[0]; return None, torch.where(two, s.D.z_sub(x, s.rf * s.c, RP.quad(t, psi) * two), torch.round(x / s.rf / s.c).maximum(-qm).minimum(qm)), s.rf, s.c


def ref_write(M, P, V, k, v, g, be, bits, w, t, psi, U, h, abc, s, kap, tau, cod):
    """plain torch, all matrices explicit: [n heads]; -> (M', P', V', T, first scales, R, second-order queue term). M, P [n, 8, K], V [n, 8, V]"""
    CP = refs()[0]; import replay190 as R9, replay187 as RP, replay187d as RD; x = lambda z: z[:, None, None]; f8 = RP.fp8_rows
    A = CP.erase(M, k, g, be); HP = x(g) * (P - x(be) * k[:, None] * (k[:, None] * P).sum(-1, keepdim=True)); HR = f8(HP); E = HP[:, 0, :, None] * V[:, 0, None]
    lawM = A + E + x(abc[:, 0]) * M + x(abc[:, 1]) * (A - M) + x(abc[:, 2]) * E
    T = A + HR[:, 0, :, None] * V[:, 0, None]; _, z0, rf, c = cod.q(T, bits, w, t, psi); ph = RP.quad(t, psi) * x(bits == 2)
    X, z, dec, _ = CP.comp_ref(T, CP.correction(T, M, k, g, be, h), z0, rf, c, bits, ph, kap, tau)
    qm, u = RD.levels(bits); sp = rf * c; e0 = dec - X; za = z + u * torch.where((e0 < 0) == (sp > 0), 1., -1.); ok = (za.abs() <= qm) & (sp != 0) & (e0 != 0); alt = torch.where(x(bits == 2), cod.D.dec_mode(1, sp, za, ph), sp * za)
    codM = torch.where(R9.rsr(e0, alt - X, ok, U, torch.full((len(M),), 32.)), alt, dec); bk = be[:, None] * k; ph_, vh = f8(bk), f8(v); mix = lambda l, c_: torch.where(x(s) == 1, c_, l + x(s) * (c_ - l))
    lP = torch.cat([HP[:, 1:], bk[:, None]], 1); lV = torch.cat([V[:, 1:], v[:, None]], 1); so = 2 * (ph_ - bk).norm(dim=1) * (vh - v).norm(dim=1) / (bk.norm(dim=1) * v.norm(dim=1))
    return mix(lawM, codM), mix(lP, torch.cat([HR[:, 1:], ph_[:, None]], 1)), mix(lV, torch.cat([V[:, 1:], vh[:, None]], 1)), T, (rf, c), codM - lawM, so


def closed(mods, dev, bits, m, Hk, ly, N, ref=True, rr=(0, 1, 2, 3), KAP=.5, TAU=.05):
    """rows 0 mod 4: s = 0 (merge entry), 1 mod 4: s = 1, 2 mod 4: rand, 3 mod 4: mixed by head 0 1 2 0 1 2 ..; every row starts from the same kind of stored state. Beside them: D = the deployed kernels on the stored state, F = lin191.law on S"""
    import test190s1 as TS, replay187 as RP, replay187d as RD; LN = refs()[1]
    GS, G9, K9, K7 = mods; H = len(bits); L, d = TS.make_layer(bits, m, dev, 10 + ly); tt = torch.arange(m, dtype=torch.int32, device=dev) * 7 + 37; gn = torch.Generator().manual_seed(ly); rd = lambda *s: torch.rand(*s, generator=gn)
    co = torch.stack([.004 * rd(H), rd(H), rd(H)], 1).to(dev).contiguous(); la = torch.stack([-.004 * rd(H), -.5 * rd(H), -.5 * rd(H)], 1).to(dev).contiguous(); ut = TS.tables(None, ly + 1, H)[:, ly].contiguous().to(dev)
    os.environ.update(E163_RC0='1', E168_QUOT='1'); per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max']); z = lambda *s: torch.zeros(*s, device=dev); Y, YD, SS, SD = (z(m, H, 128, 128) for _ in range(4))
    dD = {n: t.clone() for n, t in d.items()}; two = torch.full((m,), 2, dtype=torch.int32, device=dev); mode = two * 0; K9.m0(L, d, Y, two, tt, ly, 1); b = new_buf(m, H, dev, Y.clone())
    for r in range(m): b['M'][r], b['P'][r], b['V'][r] = take(d, r, Y[r].clone())
    kind = torch.arange(m, device=dev)[:, None] % 4; kind = torch.where(kind == 3, torch.arange(H, device=dev) % 3, kind.expand(m, H)); mg = kind == 0; c = kind == 1; S0 = b['M'] + torch.einsum('mjhk,mjhv->mhkv', b['P'], b['V']); b['M'][mg] = S0[mg]; b['P'].transpose(1, 2)[mg] = 0; b['V'].transpose(1, 2)[mg] = 0
    F = S0.reshape(m * H, 128, 128).clone(); FP, FV = z(m * H, 8, 128), z(m * H, 8, 128); key = row_keys([f'r{r}' for r in range(m)], 3).to(dev); cs, cD = z(m, H, 5), z(m, H, 5); st, sD = z(m, H, 3), z(m, H, 3)
    B = dict(codes=0, aux=0, qp=0, qv=0, M=0, o=0); law = 0.; mm = pq = 0.; nd = nn = nf = nh = 0; hs = torch.tensor(bits); cod = RD.CodecD(CPU); psi = cod.psi([(ly, h) for h in range(H)], CPU); so = []; tm = [0., 0.]; sg = []; Rp = {}; lg = []; sync = lambda: torch.cuda.synchronize() if dev.type == 'cuda' else None
    for i in range(N):
        inp = TS.inputs(m, H, Hk, dev, 1000 * ly + i); s = signs(key, tt, ly, kind); b['s'].copy_(s); sg.append(s[2::4].cpu())
        old = {n: b[n].clone() for n in 'MPV'} if ref else None; o, oD, oF = (torch.zeros(m * H, 128, dtype=torch.bfloat16, device=dev) for _ in range(3))
        sync(); t0 = time.time(); free_write(K7, K9, G9, L, d, b, inp, o, SS, Y, mode, two, tt, ly, per, co, cs, KAP, TAU, la, ut, st, 32., True, Hk); sync(); t1 = time.time()
        K9.m0(L, dD, YD, two, tt, ly, 1); GS.step(*inp, oD, L, dD, SD, L.xcls, True, m, H, Hk, 128, 128, 8, NW=4, per=per, mode=two.clamp(max=1), msel=1, chk=True, dm=1, tt=tt, sb=tt, ly=ly); K9.comp(L, dD, SD, YD, inp[1], inp[3], inp[4], co, cD, two, tt, KAP, TAU, ly, 1, True, Hk); G9.step(L, dD, SD, two, tt, ut, sD, 32., ly, 1); sync(); tm[0] += (t1 - t0) * (i > 2); tm[1] += (time.time() - t1) * (i > 2)
        # s = 1: every stored byte, the output and the FP32 state against the deployed path
        K9.m0(L, dD, YD, two, tt + 1, ly, 1); B['M'] += int((b['M'] != YD)[c].sum()); B['o'] += int((o != oD).view(m, H, -1)[c].sum())
        for h, (_, co_, ao, nb, na) in enumerate(L.heads): B['codes'] += int((d['codes'] != dD['codes'])[c[:, h], co_:co_ + nb].sum()); B['aux'] += int((d['aux'] != dD['aux'])[c[:, h], ao:ao + na].sum())
        for r in range(m): _, p_, v_ = take(dD, r, None); B['qp'] += int((b['P'][r] != p_)[:, c[r]].sum()); B['qv'] += int((b['V'][r] != v_)[:, c[r]].sum())
        # s = 0: the law of lin191 on the total state
        k = RP.l2n(inp[1].view(m, Hk, 128).float()).repeat_interleave(H // Hk, 1).reshape(m * H, 128); g, be, v = inp[3].float().exp(), inp[4].float(), inp[2].float(); Sb = F.clone(); kF = (k[:, None] @ F); F = g[:, None, None] * (F - be[:, None, None] * k[:, :, None] * kF) + be[:, None, None] * k[:, :, None] * v[:, None]
        LN.law(Sb, F, FP, FV, k, g, be, v, *(la[:, x].repeat(m) for x in range(3)), torch.ones(m * H, device=dev)); S = b['M'] + torch.einsum('mjhk,mjhv->mhkv', b['P'], b['V']); Fv = F.view_as(S); law = max(law, float(((S - Fv)[mg].abs().amax((-1, -2)) / Fv[mg].abs().amax((-1, -2))).max()))
        if ref:                      # every row, started from the kernel's own state before the write
            for r in rr:
                x = lambda t: t.view(m, H, -1)[r].cpu(); R1 = lambda cd: ref_write(old['M'][r].cpu(), old['P'][r].transpose(0, 1).cpu(), old['V'][r].transpose(0, 1).cpu(), x(k), x(v), x(g)[:, 0], x(be)[:, 0], hs, L.w.cpu(), torch.full((H,), int(tt[r])), psi, ut[0].cpu()[..., :8], co.cpu(), la.cpu(), s[r].cpu(), KAP, TAU, cd)
                Mr, Pr, Vr, Tr, (rf, c_), Rr, so_ = R1(cod); zs, rk, ck = (torch.stack(q) for q in zip(*(TS.unpack(L, d, r, h) for h in range(H)))); eq = (rk == rf).flatten(1).all(1) & (ck.expand_as(rk) == c_.expand_as(rk)).flatten(1).all(1); nh += H; nf += int((~eq).sum())
                if not bool(eq.all()): Mr, Pr, Vr, Tr, _, Rr, so_ = R1(Stored(cod, rk, ck))
                top = Mr.abs().amax((1, 2), keepdim=True); e = (b['M'][r].cpu() - Mr).abs() / top; bad = e > 1e-5; nd += int(bad.sum()); nn += e.numel(); mm = max(mm, float(e[~bad].max()))
                for n, y in (('P', Pr), ('V', Vr)): y = y.transpose(0, 1); pq = max(pq, float(((b[n][r].cpu() - y).abs().amax(-1) / y.abs().amax(-1).clamp_min(1e-30)).max()))
                so.append(so_); lg.append((r, i, Rr.flatten(1).norm(dim=1), old['M'][r].cpu().flatten(1).norm(dim=1)))
        tt += 1
    out = dict(B=B, n1=int(c.sum()), n0=int(mg.sum()), law=law, M=mm, PV=pq, differ=nd, of=nn, refit=nf, heads=nh, second=float(torch.stack(so).mean()) if so else None, sign=torch.stack(sg), st=b['ST'].cpu(), qe=b['QE'].cpu(), guard=float((cs[..., 1] / cs[..., 0]).mean()), ms=[1000 * x / max(N - 3, 1) for x in tm], growth=[round(float((S.flatten(2).norm(dim=2) / Fv.flatten(2).norm(dim=2))[kind == i].max()), 3) for i in range(3)])
    if ref:                          # the kernel's own statistics against the reference residual
        a = {r: sum(x[2] / x[3] for x in lg if x[0] == r) / N for r in rr}; out['stat'] = max(float((b['ST'][r, :, 3].cpu() / N / a[r] - 1).abs().max()) for r in rr)
    return out


def report(o, N, need_bits=True):
    B, s = o['B'], o['sign'].double(); n = s.numel(); ac = lambda a, b: float((a * b).mean()); same = torch.equal
    print(f"  {o['n1']} (row, head) pairs with s = 1 against the deployed kernels, {N} writes: values that differ {B}")
    print(f"  {o['n0']} pairs with s = 0 against lin191.law on the total state: largest difference {o['law']:.1e} of the head's largest element")
    print(f"  signs: {n} draws, mean {float(s.mean()):+.4f}, product with the next write {ac(s[1:], s[:-1]):+.4f}, next head {ac(s[..., 1:], s[..., :-1]):+.4f}, next row {ac(s[:, 1:], s[:, :-1]) if s.shape[1] > 1 else 0:+.4f} (1 / sqrt(n) = {n ** -.5:.4f}); guard share {o['guard']:.4f}; largest |state| / |law state| at the end, s = 0 / 1 / rand {o['growth']} (made-up constants)")
    if o['of']: print(f"  every write against the plain torch reference, rows 0 / 1 / rand / mixed: M' equal within {o['M']:.1e} of the head's largest element in all but {o['differ']} of {o['of']} elements; P', V' within {o['PV']:.1e}; own fit gave another scale in {o['refit']} of {o['heads']} head-writes; |R| / |M0| of the kernel against the reference: {o['stat']:.1e} relative; at s = -1 the new queue item misses law - R by {o['second']:.1e} of its size")
    assert o['law'] < 1e-4 and abs(float(s.mean())) < 5 * n ** -.5 and abs(ac(s[1:], s[:-1])) < 5 * n ** -.5 and set(s.unique().tolist()) == {-1., 1.}
    if o['of']: assert o['PV'] < 2e-6 and o['differ'] <= (1e-4 if need_bits else 1e-2) * o['of'] and o['stat'] < 1e-4
    if need_bits: assert not any(B.values()), 'not bit-equal'


def _more(fk):
    """trishim190 has no transpose (contiguous: torch sums in memory order)"""
    import trishim190 as TR; fk['triton.language'].trans = lambda x: TR.T(x.t.transpose(-1, -2).contiguous(), x.d); return fk


def test(N=64):
    import trishim190 as TR; fk0 = TR.fake; TR.fake = lambda: _more(fk0()); m = TR.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k', 'mix70k')); t = time.time()
    for ly, bits in ((3, [2, 3, 4, 6, 8, 2, 3, 2]), (18, [2, 4])): print(f'[test] layer {ly}, widths {bits}, rows 0 / 1 / rand / mixed', flush=True); report(closed((m.gdn126s, m.gdn190r, m.cmp191k, m.mix70k), CPU, bits, 4, 2, ly, N if ly == 3 else 2 * N), N if ly == 3 else 2 * N); print(f'  {time.time() - t:.0f} s', flush=True)


def ktest(N=400):
    import gdn126s as GS, cmp191k as K9, gdn190r as G9, mix70k as K7; dev = torch.device('cuda'); PL = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; ks = sorted(PL); print(torch.cuda.get_device_name()); eq = True; bt = lambda ly: [int(b) for b in PL[ks[ly]][0]]
    for ly in (0, 11, 18):
        print(f'[ktest] layer {ly}', flush=True); report(closed((GS, G9, K9, K7), dev, bt(ly), 4, 16, ly, 8), 8, False); o = closed((GS, G9, K9, K7), dev, bt(ly), 12, 16, ly, N, False); report(o, N, False); eq &= not any(o['B'].values())
    o = closed((GS, G9, K9, K7), dev, bt(11), 96, 16, 11, 12, False); print(f"[ktest] 96 rows, one layer, one write: free path {o['ms'][0]:.2f} ms, deployed path {o['ms'][1]:.2f} ms"); print(f"[ktest] s = 1 BIT-EQUAL to the deployed kernels: {eq and not any(o['B'].values())}")


def reductions(k):
    """[(axis, operand type with its layout)] of every reduction of a compiled kernel, aliases resolved: equal lists = the same summation order"""
    import re; t = k.asm['ttgir']; al = dict(re.findall(r'^(#\w+) = (.*)$', t, re.M)); out = []
    for x in re.finditer(r'"tt\.reduce"\(.*?\n(.*?)\}\) : \((.*?)\) ->', t, re.S): ty = x.group(2); out.append(re.sub(r'#\w+', lambda q: al.get(q.group(0), q.group(0)), ty))
    ax = re.findall(r'"tt\.reduce"\(.*?<\{axis = (\d+)', t); return list(zip(ax, out)), t


def compile_all():
    import collections, gdn126s as GS, cmp191k as K9, mix70k as K7, test190s1 as TS; from triton.runtime.driver import driver; from triton.backends.compiler import GPUTarget; bad = 0
    os.environ.update(E163_RC0='1', E168_QUOT='1'); per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max'])
    for cap in (120, 89):
        driver.set_active(types.SimpleNamespace(get_current_device=lambda c=cap: c, get_current_stream=lambda d: 0, get_current_target=lambda c=cap: GPUTarget('cuda', c, 32), get_device_capability=lambda d=0, c=cap: (c // 10, c % 10)))
        m, H = 2, 8; L, d = TS.make_layer([2, 3, 4, 6, 8, 2, 2, 3], m, CPU, 1); X = torch.zeros(m, H, 128, 128); b = new_buf(m, H, CPU, X.clone()); mode = torch.tensor([0, 1], dtype=torch.int32); tt = mode + 5; inp = TS.inputs(m, H, 4, CPU, 1); o = torch.zeros(m * H, 128, dtype=torch.bfloat16)
        rec = {}; real = GS._sts; GS._sts = type('F', (), {'__getitem__': lambda s, g: (lambda *a, **k: rec.__setitem__(k['BC'], (g, a, k)))})()
        try: GS.step(*inp, o, L, d, X, L.xcls, True, m, H, 4, 128, 128, 8, NW=4, per=per, mode=mode, msel=1, chk=True, dm=1, tt=tt, sb=tt, ly=3)
        finally: GS._sts = real
        for g, a, kw in K7.sts70_launches(L, d, b, *inp, o, X, mode, tt, 3, per, True, 4):
            k = K7._sts70.warmup(*a, grid=g, **kw); g0, a0, k0 = rec[kw['BC']]; r0, _ = reductions(real.warmup(*a0, grid=g0, **k0)); r1, _ = reductions(k); assert 'cubin' in k.asm and r0 and r1; c0, c1 = collections.Counter(r0), collections.Counter(r1); miss = list((c0 - c1).elements()); extra = list((c1 - c0).elements()); bad += len(miss)
            print(f"[compile] sm_{cap} _sts70 BC {kw['BC']}: shared {k.metadata.shared} B; reductions deployed {len(r0)}, here {len(r1)}; deployed ones without a twin of the same axis and layout: {len(miss)}, extra here {len(extra)}", flush=True)
            for n, l in (('deployed', miss), ('here', extra)): [print('     ', n, x) for x in l if os.environ.get('E194_V')]
        g, a, kw = K7.mix70_launch(L, b, X.clone(), inp[1], inp[3], inp[4], torch.zeros(H, 3), mode, True, 4); k = K7._mix70.warmup(*a, grid=g, **kw); assert 'cubin' in k.asm; print(f'[compile] sm_{cap} _mix70: shared {k.metadata.shared} B', flush=True)
    print(f'[compile] ALL COMPILE; reductions of the deployed kernel without a twin: {bad}')


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('test', 'compile', 'ktest'):
    a = sys.argv[1:]; sys.argv = sys.argv[:1]
    if a[0] == 'compile': compile_all()
    else: (test if a[0] == 'test' else ktest)(*map(int, a[1:])); print(f'[{a[0]}] ALL PASS')
    sys.exit()

# ---------------------------------------------------------------- driver
import cmp191 as CP, lin191 as LN, mix70k as K7
BN = CP.BN; K9, d170, ls126 = CP.K9, CP.d170, CP.ls126; assert LN.BN is BN; FREE = {}; LA = {}; SH = {}; TW = {}; KEY = []; DIFF = []; SM = smap(); SG = {}; QN = ('qp', 'qps', 'qv', 'qvs')


def bufs(j, d):
    """FP32 queue, statistics and sign buffers of a layer; the matrix is the existing slab d['f32']"""
    m, H = d['f32'].shape[:2]; dev = d['f32'].device
    if j not in FREE:
        assert len(KEY[0]) == m, (len(KEY[0]), m); KEY[0] = KEY[0].to(dev); FREE[j] = new_buf(m, H, dev, d['f32']); SG[j] = SM[j, :H].to(dev); LA[j] = torch.tensor(np.stack([LN.CO[x][j] for x in 'abc'], -1), device=dev).contiguous()
        if SHADOW:
            SH[j] = dict(d, f32=torch.zeros_like(d['f32'])); TW[j] = dict({n: d[n].clone() for n in ('codes', 'aux') + QN}, cs=torch.zeros(m, H, 5, device=dev), st=torch.zeros(m, H, 3, device=dev)); LN.ORD[j] = j
            DIFF or DIFF.extend((torch.zeros(24, device=dev), torch.zeros(24, 5, dtype=torch.long, device=dev)))
    return FREE[j]


def shadow(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER, b, Y):
    """see E194_SHADOW; Y and SS are free scratch here"""
    fr = (d['mode'] == 0)[:, None]; z, one = fr & (SG[j] == 0), fr & (SG[j] == 1); tw = TW[j]; fm = (d['mode'] == 0).int(); o1 = torch.zeros_like(o); ov = lambda x: x.view(m, Hh, DV)
    K9.m0(L, tw, Y, fm * 2, d170.TT, j, 1); GS.step(qc, kc, vc, gc, bc, o1, L, tw, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=fm, msel=1, chk=True, **d170.kw(j)); K9.comp(L, tw, SS, Y, kc, gc, bc, CP.CS[j][0], tw['cs'], fm * 2, d170.TT, CP.KAP, CP.TAU, j, 1, l2, Hk)
    BN.G9.step(L, tw, SS, fm * 2, d170.TT, BN.S.ut[j], tw['st'], BN.LAM, j, 1); K9.m0(L, tw, Y, fm * 2, d170.TT + 1, j, 1); f8 = lambda c, q: tw[c].view(torch.float8_e4m3fn).float() * tw[q][..., None]; n = lambda x: (x.flatten(2).sum(-1) * one).sum()
    DIFF[1][j] += torch.stack([n(b['M'] != Y.view_as(b['M'])), n((b['P'] != f8('qp', 'qps')).transpose(1, 2)), n((b['V'] != f8('qv', 'qvs')).transpose(1, 2)), n(ov(o) != ov(o1)), one.sum()])
    def law32(GS, s, j, qc, kc, vc, gc, bc, o, L, d, *a): L32, d32 = ls126.lay32(L, d, m); GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=d['mode'], msel=0, qsh=0)
    o0 = o.clone(); LN.s0 = law32; LN.step_lin(GS, s, j, qc, kc, vc, gc, bc, o0, L, SH[j], SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER); F = SH[j]['f32']; o.copy_(torch.where(z[..., None], ov(o0), ov(o)).view_as(o))
    df = (b['M'] + torch.einsum('mjhk,mjhv->mhkv', b['P'], b['V']) - F).abs().amax((-1, -2)) / F.abs().amax((-1, -2)).clamp_min(1e-30); DIFF[0][j] = torch.maximum(DIFF[0][j], (df * z).max())


def step70(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    mode = d['mode']; b = bufs(j, d); assert d['f32'] is b['M'] and SS.shape == (m, L.H, 128, 128)
    if 'Y' not in CP.BUF: CP.BUF['Y'] = torch.zeros_like(SS)
    if j not in CP.CS: CP.CS[j] = (torch.tensor(CP.CO[j], device=SS.device).contiguous(), torch.zeros(m, L.H, 5, device=SS.device))
    Y = CP.BUF['Y']; b['s'].copy_(signs(KEY[0], d170.TT, j, SG[j])); me = torch.where(mode == 0, 2, mode).contiguous()
    def codec():
        K9.m0(L, d, Y, mode, d170.TT, j, d170.DM)
        GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode.clamp(max=1), msel=1, chk=True, **d170.kw(j, d))
    free_write(K7, K9, BN.G9, L, d, b, (qc, kc, vc, gc, bc), o, SS, Y, mode, me, d170.TT, j, PER, *CP.CS[j], CP.KAP, CP.TAU, LA[j], BN.S.ut[j], BN.S.st[j], BN.LAM, l2, Hk, codec)
    if SHADOW: shadow(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER, b, Y)
    d170.after(j)


_a0 = BN._apply
def apply70(eng, sl, todo, rid2row, hook):
    stA = sl.state['S']; new = []
    for r, ac in todo:
        assert len(ac) == 1 and ac[0].split('@')[0] == 'stopq', ('mix70 rows take rsr and stopq@layers only', ac)
        for j in BN.BR.B._sel(ac[0], stA)[1]:
            d = stA[j]; md = d['mode'] * 0; assert int(d['mode'][r]) == 2, ('a freed layer must be in the rsr state', r, j); md[r] = 2; Yt = torch.zeros_like(d['f32']); K9.m0(eng.state_store.lay[j], d, Yt, md, d170.TT, j, d170.DM); new.append((r, j, *take(d, r, Yt[r].clone()))); bufs(j, d); [TW[j][n][r].copy_(d[n][r]) for n in ('codes', 'aux') + QN if SHADOW]; del Yt
    _a0(eng, sl, todo, rid2row, hook)                       # slab := M0 + queue, stored queue := 0, mode 0
    for r, j, M0, P, V in new:
        b = bufs(j, stA[j]); e = (M0 + torch.einsum('jhk,jhv->hkv', P, V) - b['M'][r]).abs().max() / b['M'][r].abs().max(); assert float(e) < 1e-5, ('entry: M0 + queue is not the state stopq stored', float(e))
        if SHADOW: SH[j]['f32'][r].copy_(b['M'][r])
        sp = (SG[j] != 0) if ENTRY == 'auto' else torch.full_like(SG[j], ENTRY == 'split', dtype=torch.bool)      # by head
        b['M'][r].copy_(torch.where(sp[:, None, None], M0, b['M'][r])); b['P'][r].copy_(P * sp[None, :, None]); b['V'][r].copy_(V * sp[None, :, None]); b['RP'][r] = 0
    print(f'[mix70] entry {ENTRY}: {len(new)} (row, layer) pairs freed, s = {SMAP or MODE_S}', flush=True)


i0 = BN.install; BN.EI.build = LN.build      # as mix68: prints the head norms of the slab (here the matrix without the queue) at steps 200, 1000, ..
def install(): i0(); assert ls126.step_ls is CP.step_cmp; ls126.step_ls = step70; BN._apply = apply70


def main():
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; out = arg('--out'); assert all(['rsr'] in [a for _, a in x.get('sched', [])] for x in rows), 'every row needs rsr'; KEY.append(row_keys([x['rid'] for x in rows], SEED))
    BN.install = install; BN.main(); CP.finish(out); st = torch.stack([FREE[j]['ST'] for j in range(24)], 1).cpu().numpy(); qe = torch.stack([FREE[j]['QE'] for j in range(24)], 1).cpu().numpy()
    np.savez(out + '.res.npz', st=st, qe=qe, names=np.array(K7.NAMES), rids=np.array([x['rid'] for x in rows]), s=MODE_S, smap=SM.numpy(), smap_file=SMAP, seed=SEED, entry=ENTRY, law=LN.PLAN, comp=CP.NAME); w = st[..., 0]; f = w > 0; n = {x: i for i, x in enumerate(K7.NAMES)}; q = lambda x: np.percentile(x, (5, 50, 95)).round(4).tolist() if f.any() else None; pr = np.maximum(st[..., n['lag1_pairs']], 1)
    print(f"[mix70] s {SMAP or MODE_S} (heads law / codec / rand of all 24 layers: {[int((SM == i).sum()) for i in range(3)]}) seed {SEED} entry {ENTRY} law {LN.PLAN}: freed head-writes {w.sum():.0f}, mean s {st[..., n['sum_s']].sum() / max(w.sum(), 1):+.4f}; percentiles 5 50 95 over row-heads: |R| / |M0| {q((st[..., 3] / np.maximum(w, 1))[f])}, cos(R, M0) {q((st[..., 5] / np.maximum(w, 1))[f])}, cos(R, R before) {q((st[..., 8] / pr)[f])}", flush=True)
    if SHADOW: t = DIFF[1].sum(0).tolist(); print(f'[mix70] shadow: s = 0 heads, largest relative difference to the state of mix68 {float(DIFF[0].max()):.2e}; s = 1 heads, values that differ from the deployed kernels on the same inputs: matrix {t[0]}, queue {t[1]} + {t[2]}, output {t[3]}, in {t[4]} head-writes', flush=True)


if __name__ == '__main__': main()
