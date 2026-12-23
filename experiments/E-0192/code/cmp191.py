"""cmp191.py: step 17c. The deployed write (HX plan + quad + RSR + FP8 queue) with its linear law COMPENSATED by a pre-distorted encoder target; zero extra stored bytes (3 constants per head).
Law of one write (step 10b), target T = M0 + D + E, D = A - M0, A = g (M0 - beta k k'M0), E = write leaving the queue:  M' = (1 + a) M0 + (1 + b) D + (1 + c) E + noise.
Command X' = T + ah M0 + bh D + ch E.  Read as gains on what CHANGES (X' - M0 = ah M0 + (1 + bh) D + (1 + ch) E; the M0-shaped change ah M0 is of the kind of D, whose first part is
(g - 1) M0, so it passes with 1 + b, not with 1 + a):  M' = [1 + a + (1 + b) ah] M0 + (1 + b)(1 + bh) D + (1 + c)(1 + ch) E.  M' = T needs
  ah = -a / (1 + b),   1 + bh = 1 / (1 + b),   1 + ch = 1 / (1 + c)            (mkcmp.py; clips, and the measured second pass --iter, are described there)
ROUTE. X alone is not enough: gdn190r._rsr offers each code only the ONE level on the other side of X (gdn190r.py line 77 'zn = z + du * ...') and takes a nearer level only through
lam D |u|^2, with the plain gain set to 0 by max(D, 0) (line 87). So codes are first re-chosen as the nearest levels to X' (deployed rounding rule, phase TT, the scales of the deployed fit to T),
then RSR runs around X'. The deployed launch still does scales, queue and output. M0 is decoded before the launch (phase TT - 1). Kernels: cmp191k.py; widths 2, 3, 4, 6, 8, rows of mode >= 2.
BOUNDS. |X' - T| <= KAP (0.5) grid steps per element, so one write is never more than about one step (plus RSR's one level) off T; and a head whose new matrix has <dec, T> > (1 + TAU) |T|^2
does the plain deployed write instead (TAU 0.05). This is only an EMERGENCY brake: in the CPU replay 0.005 fired on 8-28 % of the writes of 2-4 bit heads and 0.02 on up to 9 %, one-sidedly (the noise of one
write moves <dec, T> by a few %), which biases the law; with no brake the state stayed within 1.5 x exact over 1,028 writes. Both are counted (OUT.cmp.npz).
Constants: E191_CMP = NAME -> out/coef/NAME_cmp.npz or experiments/E-0191/calls/coef/NAME_cmp.npz: ah, bh, ch [24, 32], kap, tau, plan. All zero = br190.py bit for bit.
usage: cmp191.py --spec S --out O          free or forced run, as br190.py
       cmp191.py test                      CPU: algebra on toy codecs, kernel source against the torch reference
       cmp191.py compile                   CPU: real Triton compiler, no GPU
       cmp191.py ktest                     GPU: compiled kernels against the torch reference, time per step
       cmp191.py replay REC.pt [n] [it]    CPU: real recorded inputs, reference codec + RSR: law before / after, n heads per width, it passes of the constants"""
import os, sys, json, time, types
import numpy as np, torch
D0 = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [D0, os.path.join(D0, '..', '..', 'E-0190', 'code'), os.path.join(D0, '..', '..', 'E-0190', 'codeq')]
K = V = 128; CPU = torch.device('cpu'); KAP, TAU = 0.5, 0.05
if len(sys.argv) > 1 and sys.argv[1] == 'replay': KAP, TAU = float(os.environ.get('E191_KAP', KAP)), float(os.environ.get('E191_TAU', TAU))


def coef_path(n):
    for f in (f'/SSD/actquant_rloop/E-0191/out/coef/{n}_cmp.npz', os.path.join(D0, '..', '..', 'E-0191', 'calls', 'coef', f'{n}_cmp.npz')):
        if os.path.exists(f): return f
    raise FileNotFoundError(n)


# ---------------------------------------------------------------- torch reference
def erase(M0, k, g, be): return g[:, None, None] * (M0 - be[:, None, None] * k[:, :, None] * torch.einsum('nk,nkv->nv', k, M0)[:, None])
def correction(T, M0, k, g, be, h): A = erase(M0, k, g, be); G0 = g[:, None, None] * M0; return h[:, 0, None, None] * M0 + h[:, 1, None, None] * (G0 - M0) + h[:, 2, None, None] * (A - G0)


def comp_ref(T, corr, z0, rf, c, bits, d, kap=KAP, tau=TAU):
    """[n, K, V]: -> (X', levels, decoded, guard hit [n]); d = quad phase of the encode at width 2 (else 0)"""
    import replay187d as RD, dithlib170 as D
    sp = rf * c; qm, u = RD.levels(bits); two = (bits == 2)[:, None, None]; cap = u * kap * sp.abs(); X = T + corr.maximum(-cap).minimum(cap)
    z = torch.where(two, D.z_sub(X, sp, d), torch.round(X / rf / c).maximum(-qm).minimum(qm)); z = torch.where(X == T, z0, z); dec = lambda z_: torch.where(two, D.dec_mode(1, sp, z_, d), sp * z_)
    hit = (dec(z) * T).sum((1, 2)) > (1 + tau) * (T * T).sum((1, 2)); h = hit[:, None, None]; X = torch.where(h, T, X); z = torch.where(h, z0, z); return X, z, dec(z), hit


def fitlaw(G):
    """least squares of em on (M0, D, E) from gram [.., 4, 4] -> a, b, c"""
    A = G[..., :3, :3].double(); y = G[..., :3, 3].double(); s = A.diagonal(dim1=-2, dim2=-1).clamp_min(1e-300).sqrt(); return torch.linalg.lstsq(A / s[..., None] / s[..., None, :], (y / s)[..., None], driver='gelsd').solution[..., 0] / s
def gram(*L): F = torch.stack([x.flatten(1) for x in L], 1).double(); return F @ F.transpose(1, 2)


# ---------------------------------------------------------------- tests
def test_toy():
    """toy codecs with a known law, queue and all matrices explicit: (1) linear: loses |a| of M0, passes 1 + b of the M0-shaped change and 1 + c of the exiting write; (2) the same with
    coefficients that differ from write to write (mean a, b, c): the mean law must be 0"""
    import mkcmp; torch.manual_seed(0); n, k_, v_, W = 12, 24, 20, 400; dt = torch.float64; rn = lambda *s: torch.randn(*s, dtype=dt); rd = lambda *s: torch.rand(*s, dtype=dt); a = -.05 * rd(n); b = -.7 * rd(n); c = -.7 * rd(n); H = {}
    hc = torch.tensor(np.stack(mkcmp.command(a.numpy(), b.numpy(), c.numpy()), -1))
    for jit in (0., .3):
        for nm, h in (('deployed', torch.zeros(n, 3, dtype=dt)), ('compensated', hc)):
            torch.manual_seed(1); M = rn(n, k_, v_); S = M.clone(); q = []; G = torch.zeros(n, 4, 4, dtype=dt); g = .85 + .14 * rd(n); mx = 0.
            for i in range(W):
                k = rn(n, k_); k = k / k.norm(dim=1, keepdim=True); v = rn(n, v_); be = rd(n); hou = lambda Y: erase(Y, k, g, be); A = hou(M); q = [hou(x) for x in q]; E = q.pop(0) if len(q) == 8 else torch.zeros_like(M); q.append(be[:, None, None] * k[:, :, None] * v[:, None]); T = A + E; D = A - M
                X = T + correction(T, M, k, g, be, h); jt = lambda z: (z * (1 + jit * (2 * rd(n) - 1)))[:, None, None]; Ed = E / E.flatten(1).norm(dim=1).clamp_min(1e-300)[:, None, None]; dX = X - M
                # the toy codec knows only its input X, the stored M0 and the direction of E: the change is split into its part along E (given D) and the rest
                g2 = gram(D, E, M, dX); s = torch.linalg.lstsq(g2[:, :3, :3] + 1e-13 * torch.eye(3, dtype=dt) * g2.diagonal(dim1=1, dim2=2).amax(1)[:, None, None], g2[:, :3, 3:], driver='gelsd').solution[..., 0]; pe = s[:, 1, None, None] * E
                Mn = M + jt(a) * M + (1 + jt(b)) * (dX - pe) + (1 + jt(c)) * pe + 1e-3 * M.flatten(1).norm(dim=1)[:, None, None] / (k_ * v_) ** .5 * rn(n, k_, v_)
                if i >= 16: G += gram(M, D, E, Mn - T)
                S = hou(S) + be[:, None, None] * k[:, :, None] * v[:, None]; M = Mn; mx = max(mx, float((M + sum(q)).norm() / S.norm()))
            L = fitlaw(G); H[nm, jit] = L; err = (S - M - sum(q)).flatten(1).norm(dim=1) / S.flatten(1).norm(dim=1)
            print(f'[test] toy, coefficients vary by +-{jit:.0%}, {nm}: largest |a| |b| |c| measured {[round(float(x), 5) for x in L.abs().amax(0)]}; against the toy\'s own law {float((L - (torch.stack([a, b, c], 1) if nm == "deployed" else 0)).abs().max()):.4f}; state error against exact, median {float(err.median()):.4f}; largest |state| / |exact| {mx:.3f}')
        lim = .003 if jit == 0 else .06; assert float(H['compensated', jit].abs().max()) < lim and float((H['deployed', jit] - torch.stack([a, b, c], 1)).abs().max()) < lim


def kernel_checks(K9, GS, G9, dev, bits, m, Hk, layers, steps, rows, tables=None):
    """zero constants: every byte = without comp; real ones: X', codes, guard = the torch reference on the kernel's own T, scales and M0"""
    import test190s1 as TS, replay187 as RP, dithlib170 as D; H = len(bits); UT = TS.tables(None, max(layers) + 1, H) if tables is None else tables; mode = torch.tensor(([1, 2, 3, 0] * m)[:m], dtype=torch.int32, device=dev); Nz = Nx = nz = nhit = ndf = nel = 0; mxr = 0.; chg = []; nstep = 0
    for ly in layers:
        L, d = TS.make_layer(bits, m, dev, 10 + ly); tt = torch.arange(m, dtype=torch.int32, device=dev) * 7 + 37; X = torch.zeros(m, H, K, V, device=dev); Y = torch.zeros_like(X); ut = UT[:, ly].contiguous().to(dev); st = torch.zeros(m, H, 3, device=dev); cs = torch.zeros(m, H, 5, device=dev)
        g = torch.Generator().manual_seed(ly); co = torch.stack([.004 * torch.rand(H, generator=g), 2 * torch.rand(H, generator=g), 2 * torch.rand(H, generator=g)], 1); co[::3, 0] = 0.3; ze = torch.zeros(H, 3)
        def run(dd, c_, rsr=True, TX=None):
            K9.m0(L, dd, Y, mode, tt, ly, 1); o = TS.deployed(GS, L, dd, X, inp, Hk, tt, ly, mode.clamp(max=1), True)
            if TX is not None: TX.update(T=X.clone(), d={n: t.clone() for n, t in dd.items()})
            if c_ is not None: K9.comp(L, dd, X, Y, inp[1], inp[3], inp[4], c_.to(dev).contiguous(), cs, mode, tt, KAP, TAU, ly, 1, True, Hk)
            if TX is not None: TX.update(X=X.clone(), dc={n: t.clone() for n, t in dd.items()})
            if rsr: G9.step(L, dd, X, mode, tt, ut, st, 32., ly, 1)
            return o
        for s in range(steps):
            inp = TS.inputs(m, H, Hk, dev, 1000 * ly + s); cp = lambda: {n: t.clone() for n, t in d.items()}; d0, d1, dn = cp(), cp(), d; dp = cp(); run(d0, None); run(d1, ze); Nz += sum(int((TS.raw(d0[n]) != TS.raw(d1[n])).sum()) for n in d0); cs.zero_(); R = {}; run(dn, co, TX=R); nstep += 1
            Nx += sum(int((TS.raw(R['dc'][n]) != TS.raw(R['d'][n])).sum()) for n in TS.NAMES[1:]) + int((TS.raw(R['dc']['codes'])[mode < 2] != TS.raw(R['d']['codes'])[mode < 2]).sum()) + int((R['X'][mode < 2] != R['T'][mode < 2]).sum())
            for r in rows:
                b = torch.tensor(bits); un = lambda dd: (torch.stack(q) for q in zip(*(TS.unpack(L, dd, r, h) for h in range(H)))); zp, rp, cc = un(dp); z0, rf, c = un(R['d']); z1, *_ = un(R['dc']); key = D.psi32(D.keys(ly, torch.arange(H), K, V, CPU)); ph = lambda t: RP.quad(torch.full((H,), t), key); two = (b == 2)[:, None, None]
                M0 = torch.where(two, D.dec_mode(1, rp * cc, zp, ph(int(tt[r]) - 1)), rp * cc * zp); ym = Y.view(m, H, K, V)[r].cpu(); nz += int((M0 != ym).sum()); T = R['T'].view(m, H, K, V)[r].cpu(); k = RP.l2n(inp[1].view(m, Hk, K)[r].cpu().float()).repeat_interleave(H // Hk, 0)
                xr, zr, _, hit = comp_ref(T, correction(T, M0, k, inp[3].view(m, H)[r].cpu().float().exp(), inp[4].view(m, H)[r].cpu().float(), co), z0, rf, c, b, ph(int(tt[r]))); xk = R['X'].view(m, H, K, V)[r].cpu(); mxr = max(mxr, float(((xr - xk).abs().amax((1, 2)) / T.abs().amax((1, 2))).max())); ndf += int((zr != z1).sum()); nel += zr.numel(); chg.append(float((z1 != z0).float().mean())); nhit += int(hit.sum()); assert torch.equal(hit, cs[r, :, 1].cpu() > 0), ('guard', r)
            tt += 1
    print(f'[test] kernels, {nstep} layer steps: zero constants + RSR == without: {Nz} bytes differ; aux, queue, rows of mode < 2 touched: {Nx} bytes; M0 scratch != torch decode: {nz} values; X\' against reference {mxr:.1e} of max |T|; codes that differ {ndf} of {nel}; codes changed by comp {np.mean(chg):.3f}; guard hits {nhit} of {nstep * len(rows) * H}')
    assert Nz == 0 and Nx == 0 and nz == 0 and mxr < 2e-6 and ndf <= 1e-4 * nel and nhit > 0 and np.mean(chg) > 0


def test_kernels():
    import trishim190 as TS; m = TS.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k')); kernel_checks(m.cmp191k, m.gdn126s, m.gdn190r, CPU, [2, 3, 4, 6, 8, 2, 3, 2], 4, 4, [3, 18], 2, [1, 2])


def compile_all():
    import cmp191k as K9, test190s1 as TS; from triton.runtime.driver import driver; from triton.backends.compiler import GPUTarget
    driver.set_active(types.SimpleNamespace(get_current_device=lambda: 120, get_current_stream=lambda d: 0, get_current_target=lambda: GPUTarget('cuda', 120, 32), get_device_capability=lambda d=0: (12, 0)))
    m, H = 2, 8; L, d = TS.make_layer([2, 3, 4, 6, 8, 2, 2, 3], m, CPU, 1); X = torch.zeros(m, H, K, V); mode = torch.tensor([1, 2], dtype=torch.int32); inp = TS.inputs(m, H, 4, CPU, 1)
    for fn, la in ((K9._m0, K9.m0_launches(L, d, X, mode, mode.clone(), 3, 1)), (K9._comp, K9.comp_launches(L, d, X, X.clone(), inp[1], inp[3], inp[4], torch.zeros(H, 3), torch.zeros(m, H, 5), mode, mode.clone(), KAP, TAU, 3, 1, True, 4))):
        for g, a, kw in la: t = time.time(); k = fn.warmup(*a, grid=g, **kw); assert 'cubin' in k.asm; print(f'[compile] sm_120 {fn.__name__ if hasattr(fn, "__name__") else fn} BC {kw["BC"]}: {time.time() - t:.1f} s, shared memory {k.metadata.shared} B', flush=True)


def ktest():
    import cmp191k as K9, gdn126s as GS, gdn190r as G9, test190s1 as TS; dev = torch.device('cuda'); PL = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; ks = sorted(PL); bits = [[int(b) for b in PL[k][0]] for k in ks]
    for ly in (0, 11, 18): kernel_checks(K9, GS, G9, dev, bits[ly], 48, 16, [ly], 3, [1, 2, 45, 46])
    m, H = 200, 32; X = torch.zeros(m, H, K, V, device=dev); Y = torch.zeros_like(X); mode = torch.full((m,), 2, dtype=torch.int32, device=dev); tt = mode.clone() + 50; inp = TS.inputs(m, H, 16, dev, 5); co = torch.full((H, 3), .1, device=dev); cs = torch.zeros(m, H, 5, device=dev); T_ = []
    for ly in range(24):
        L, d = TS.make_layer(bits[ly], m, dev, ly)
        for rep in range(4):
            torch.cuda.synchronize(); t = time.time(); K9.m0(L, d, Y, mode, tt, ly, 1); K9.comp(L, d, X, Y, inp[1], inp[3], inp[4], co, cs, mode, tt, KAP, TAU, ly, 1, True, 16); torch.cuda.synchronize(); T_ += [time.time() - t] * (rep == 3)
    print(f'[ktest] extra time per decode step, 24 layers, 200 rows: {1000 * sum(T_):.1f} ms; extra scratch {Y.numel() * 4 / 2 ** 20:.0f} MiB once')


# ---------------------------------------------------------------- real inputs, reference codec
def replay(rec, n=3, passes=3, wrap=1):
    """closed loop on recorded q, k, v, gates of one history (its own HX plan). Every arm has its own matrix; one queue. Law from every write >= 16"""
    import mkcmp, replay190 as R9, replay187 as RP, replay187d as RD, calw190 as CW; torch.set_grad_enabled(False); R = torch.load(rec, map_location='cpu', weights_only=False, mmap=True); by = {}; Hk, H = R['Hk'], R['H']
    for j in range(R['NL']):
        for h in range(H): by.setdefault(int(R['layers'][j]['bits'][h]), []).append((j, h))
    hs = [x for b in sorted(by) if b < 8 for x in by[b][len(by[b]) // (2 * n)::max(1, len(by[b]) // n)][:n]]; nh = len(hs); UT = torch.tensor(np.load('/SSD/actquant_rloop/E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]); U = torch.stack([UT[j, h, :, :8] for j, h in hs])
    I = RP.prep(R['inputs'], hs, Hk, H, CPU, R['layers'][0]['l2']); bits = torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in hs]); w = torch.stack([R['layers'][j]['w'][h] for j, h in hs]); cod = RD.CodecD(CPU); psi = cod.psi(hs, CPU); deq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; T0 = R['init'][0]['TT0']
    def run(h, on=True):
        O = torch.stack([R['init'][j]['O0'][x] for j, x in hs]).float(); P = torch.stack([deq(R['init'][j]['qp'][:, x], R['init'][j]['qps'][:, x]) for j, x in hs]); Q = torch.stack([deq(R['init'][j]['qv'][:, x], R['init'][j]['qvs'][:, x]) for j, x in hs]); S = O + torch.einsum('nmk,nmv->nkv', P, Q)
        G = torch.zeros(nh, 4, 4, dtype=torch.float64); s = {x: torch.zeros(nh, dtype=torch.float64) for x in ('hit', 'cap', 'cc', 'pp', 'pr', 'gr')}; ex = torch.zeros(nh, dtype=torch.float64); N = R['T'] * wrap; gg = []
        for i in range(N):
            q, k, v, g, be = (I[z][i % R['T']] for z in ('q', 'k', 'v', 'a', 'b')); S, _ = RP.gdn(S, k, v, g, be); bk = be[:, None] * k; Rv = RP.fp8_rows(g[:, None, None] * (P - bk[:, None] * (k[:, None] * P).sum(-1, keepdim=True))); A = erase(O, k, g, be); T = A + Rv[:, 0, :, None] * Q[:, 0, None]; t = torch.full((nh,), T0 + i)
            dec, z0, rf, c = cod.q(T, bits, w, t, psi); ph = RP.quad(t, psi) * (bits == 2)[:, None, None]; X, z = T, z0; d0 = dec
            if on:
                C = correction(T, O, k, g, be, h); X, z, dec, hit = comp_ref(T, C, z0, rf, c, bits, ph); X, dec = X.float(), dec.float(); s['hit'] += hit; s['cap'] += (C.abs() > RD.levels(bits)[1] * KAP * (rf * c).abs()).double().mean((1, 2)); y = X - T; s['cc'] += (y * y).sum((1, 2)); s['pp'] += ((dec - d0) * y).sum((1, 2))
            qm, u = RD.levels(bits); sp = rf * c; e0 = dec - X; za = z + u * torch.where((e0 < 0) == (sp > 0), 1., -1.); ok = (za.abs() <= qm) & (sp != 0) & (e0 != 0); alt = torch.where((bits == 2)[:, None, None], cod.D.dec_mode(1, sp, za, ph), sp * za); fl = R9.rsr(e0, alt - X, ok, U, torch.full((nh,), 32.)); On = torch.where(fl, alt, dec)
            if on: s['pr'] += ((On - d0) * (X - T)).sum((1, 2))
            if i >= 16: G += gram(O, A - O, T - A, On - T)
            P = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Q = torch.cat([Q[:, 1:], RP.fp8_rows(v)[:, None]], 1); O = On; e = (O + torch.einsum('nmk,nmv->nkv', P, Q) - S); ex += e.pow(2).sum((1, 2)) / S.pow(2).sum((1, 2)) / N; s['gr'] = torch.maximum(s['gr'], ((e + S).norm(dim=(1, 2)) / S.norm(dim=(1, 2))).double())
        return fitlaw(G).numpy(), {x: (y / (1 if x == 'gr' else N)).numpy() for x, y in s.items()}, ex.numpy(), G.numpy()
    t0 = time.time(); law0, _, e0, _ = run(torch.zeros(nh, 3), False); lz, _, ez, _ = run(torch.zeros(nh, 3)); assert np.array_equal(law0, lz) and np.array_equal(e0, ez), 'zero constants change the replay'; print(f'[replay] {R["rid"]}: {nh} heads, {R["T"] * wrap} writes, {time.time() - t0:.0f} s for two runs; zero constants give the same states'); hist = [(np.zeros((nh, 3)), law0)]
    print('gate g median by head:', dict(zip([f'{j}.{h}:{int(b)}b' for (j, h), b in zip(hs, bits)], I['a'].median(0).values.numpy().round(4).tolist())))
    for p in range(passes):
        h = np.stack(mkcmp.command(*law0.T, soft=mkcmp.SOFT if os.environ.get('E191_SOFT') == '1' else (0, 0)) if p == 0 else mkcmp.second(hist), -1); law, s, e, G = run(torch.tensor(h, dtype=torch.float32)); hist.append((h, law)); print(f'--- pass {p + 1}')
        for i, (j, x) in enumerate(hs): print(f'{j:2d}.{x:<2d} {int(bits[i])}b  law before {law0[i].round(4)}  constants {h[i].round(3)}  law after {law[i].round(4)}  state error {e0[i]:.4f} -> {e[i]:.4f}  through: codec {s["pp"][i] / max(s["cc"][i], 1e-300):.2f}, + RSR {s["pr"][i] / max(s["cc"][i], 1e-300):.2f}  capped {s["cap"][i]:.3f}  guard {s["hit"][i]:.3f}  max |state| / |exact| {s["gr"][i]:.3f}')
        for b in sorted(set(bits.tolist())): m = bits.numpy() == b; print(f'  {b} bit: mean |a| |b| |c| {np.abs(law0[m]).mean(0).round(4)} -> {np.abs(law[m]).mean(0).round(4)}; signed after {law[m].mean(0).round(4)}; state error {e0[m].mean():.4f} -> {e[m].mean():.4f}; largest |state| / |exact| {s["gr"][m].max():.3f}, guard {s["hit"][m].mean():.3f}', flush=True)


if __name__ == '__main__' and len(sys.argv) > 1 and sys.argv[1] in ('test', 'compile', 'ktest', 'replay'):
    a = sys.argv[1]
    if a == 'test': test_toy(); test_kernels(); print('[test] ALL PASS')
    elif a == 'compile': compile_all()
    elif a == 'ktest': ktest(); print('[ktest] ALL PASS')
    else: replay(sys.argv[2], *map(int, sys.argv[3:]))
    sys.exit()

# ---------------------------------------------------------------- driver
import br190 as BN, ls126, d170
import cmp191k as K9
NAME = os.environ['E191_CMP']; Z = np.load(coef_path(NAME)); CO = np.stack([Z[x] for x in ('ah', 'bh', 'ch')], -1).astype(np.float32); KAP, TAU = float(Z['kap']), float(Z['tau']); assert CO.shape == (24, 32, 3) and np.isfinite(CO).all()
assert str(Z['plan']) in ('any', os.path.basename(os.environ['E168_PLAN'])[:-3]), ('constants of another plan', str(Z['plan']), os.environ['E168_PLAN'])
BUF = {}; CS = {}; KEEP_T = False      # KEEP_T: the true target T of the current layer is kept in BUF['T'] (brn12_191.py), because the scratch then holds X'


def step_cmp(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    """br190.step_ls_rsr + m0 before the launch and comp between the launch and RSR"""
    mode = d['mode']; H = L.H; assert SS.shape == (m, H, K, V) and m == mode.shape[0] and Hh == H, (SS.shape, m)
    if 'Y' not in BUF: BUF['Y'] = torch.zeros_like(SS)                      # made in the first, eager step; the graph replays use the same memory
    if KEEP_T and 'T' not in BUF: BUF['T'] = torch.zeros_like(SS)
    if j not in CS: CS[j] = (torch.tensor(CO[j], device=SS.device).contiguous(), torch.zeros(m, H, 5, device=SS.device))
    K9.m0(L, d, BUF['Y'], mode, d170.TT, j, d170.DM)
    GS.step(qc, kc, vc, gc, bc, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=mode.clamp(max=1), msel=1, chk=True, **d170.kw(j, d))
    if KEEP_T: BUF['T'].copy_(SS)
    K9.comp(L, d, SS, BUF['Y'], kc, gc, bc, *CS[j], mode, d170.TT, KAP, TAU, j, d170.DM, l2, Hk)
    BN.G9.step(L, d, SS, mode, d170.TT, BN.S.ut[j], BN.S.st[j], BN.LAM, j, d170.DM)
    L32, d32 = ls126.lay32(L, d, m)
    GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
    d170.after(j)


inst0 = BN.install
def install(): inst0(); ls126.step_ls = step_cmp; print(f'[cmp191] constants {NAME}: heads with a correction {int((CO != 0).any(-1).sum())} of 768, kap {KAP}, tau {TAU}', flush=True)
BN.install = install


def finish(out):
    assert sorted(CS) == list(range(24)), 'the patch never ran in some layer'; s = torch.stack([CS[j][1].double().sum(0) for j in range(24)]).cpu().numpy(); np.savez(out + '.cmp.npz', s=s, name=NAME, ah=CO[..., 0], bh=CO[..., 1], ch=CO[..., 2], kap=KAP, tau=TAU); w = np.maximum(s[..., 0], 1); q = lambda x: np.percentile(x, (50, 95, 100)).round(4).tolist()
    print(f'[cmp191] {NAME}: head-writes {s[..., 0].sum():.0f}; percentiles 50 95 100 over heads: guard share {q(s[..., 1] / w)}, codes changed before RSR {q(s[..., 2] / w)}; share of the correction let through by the grid, percentiles 5 50 95 {np.percentile((s[..., 4] / np.maximum(s[..., 3], 1e-300))[s[..., 3] > 0], (5, 50, 95)).round(3).tolist() if (s[..., 3] > 0).any() else None}', flush=True)


if __name__ == '__main__': BN.main(); finish(sys.argv[sys.argv.index('--out') + 1])
