"""E-0190 stage 1 tests of the BDR kernels codeq/gdn190b.py (helpers of test190s1.py). usage: test190s1b.py cpu | compile | gpu [--rec REC.pt]
B1 eps_B = inf: every byte of every row == deployed    B2 eps_B = 0.2: HX rows == deployed; BDR rows: aux, queue, output == deployed, codes differ
B3 codes == replay190.candidates + replay190b.bdr on the same om, factors, phase, s and d, exactly    B4 the kernel's s and d == replay190b's expressions from the state before the write
B5 real record: om, s, d and the decoded result of every call replay190b.run_chunk makes to its own bdr() (closed loop) -> deployed encoder + _post gives the same state    T2 time per step (gpu)"""
import os, sys, time, types, json, argparse
import numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test190s1 as T1, replay190b as RB
from test190s1 import R9, RP, RD, K, V, M, CPU, NAMES, check, raw, unpack, make_layer, inputs, deployed
INF = float('inf'); EPS = 0.2


def decode(L, d, r, tt, ly):
    """stored state of row r as the step with encode count tt decodes it (phase tt - 1), CPU"""
    import dithlib170 as D
    z, rf, c = (torch.stack(q) for q in zip(*(unpack(L, d, r, h) for h in range(L.H)))); o = (rf * c) * z; i = [h for h, b in enumerate(L.bits) if b == 2]
    if i: o[i] = D.dec_mode(1, (rf * c)[i], z[i], RP.quad(torch.full((len(i),), tt - 1), torch.stack([D.psi32(D.keys(ly, torch.tensor([h]), K, V, CPU))[0] for h in i])))
    return o


def ref_sd(L, d, inp, r, tt, ly, Hk):
    """replay190b lines 'Ap', 'roll', 'er', s, d for one row"""
    _, kc, _, gc, bc = (x.cpu() for x in inp); H = L.H; k = RP.l2n(kc.view(-1, Hk, K)[r].float()).repeat_interleave(H // Hk, 0); a = gc.view(-1, H)[r].float().exp(); b = bc.view(-1, H)[r].float(); O = decode(L, d, r, tt, ly)
    P0 = d['qp'][r, 0].cpu().view(torch.float8_e4m3fn).float() * d['qps'][r, 0].cpu()[:, None]; V0 = d['qv'][r, 0].cpu().view(torch.float8_e4m3fn).float() * d['qvs'][r, 0].cpu()[:, None]; bk = b[:, None] * k
    R0 = RP.fp8_rows(a[:, None] * (P0 - bk * (k * P0).sum(-1, keepdim=True))); er = bk[:, :, None] * torch.einsum('nk,nkv->nv', k, O)[:, None, :]; aB = a[:, None, None]; return aB * O, R0[:, :, None] * V0[:, None, :] - aB * er


def rule(L, d, X, z_hx, r, tt, ly, cod, s, dl, eps):
    """levels chosen by replay190.candidates + replay190b.bdr with the stored factors, and the stored levels"""
    bits = torch.tensor(L.bits); zs, rf, c = (torch.stack(q) for q in zip(*(unpack(L, d, r, h) for h in range(L.H)))); cd = T1.StoredFit(cod, rf, c, z_hx); x = X[r].cpu(); t = torch.full((L.H,), tt); psi = cod.psi([(ly, h) for h in range(L.H)], CPU); w = L.w.cpu()
    dec, alt, ok, _ = R9.candidates(cd, x, bits, w, t, psi); _, z0, _, _ = cd.q(x, bits, w, t, psi); u = RD.levels(bits)[1]; fl, _ = RB.bdr(dec, alt, ok, u * (rf * c).abs(), s, dl, eps); up = torch.where(((dec - x) < 0) == (rf * c > 0), 1.0, -1.0); return torch.where(fl, z0 + u * up, z0), zs


def kernel_checks(GS, GB, bits, modes, dev, layers, steps, Hk, crows):
    cod = RD.CodecD(CPU); m = len(modes); H = len(bits[layers[0]]); mode = torch.tensor(modes, dtype=torch.int32, device=dev); r1, r4 = mode == 1, mode == 4; b1 = b2 = b3 = n = b6 = bi = 0; es = ed = 0.0; chg = []; sh = {}
    for ly in layers:
        L, d = make_layer(bits[ly], m, dev, 10 + ly); tt = torch.arange(m, dtype=torch.int32, device=dev) * 7 + 37; X = torch.zeros(m, H, K, V, device=dev); sd = torch.zeros(2, m, H, K, V, device=dev); st = torch.zeros(m, H, 3, device=dev)
        for s_ in range(steps):
            inp = inputs(m, H, Hk, dev, 1000 * ly + s_); cp = lambda: {q: t.clone() for q, t in d.items()}; old, ref, d0 = cp(), cp(), cp(); o = deployed(GS, L, ref, torch.zeros_like(X), inp, Hk, tt, ly).view(m, -1)
            def run(dd, eps): GB.pre(L, dd, inp[1], inp[3], inp[4], sd, mode, tt, ly, 1, True, Hk); o_ = deployed(GS, L, dd, X, inp, Hk, tt, ly, mode.clamp(max=1), True); GB.post(L, dd, X, sd, mode, tt, st, eps, ly, 1); return o_.view(m, -1)
            oz = run(d0, INF); lv = mode > 0; b1 += sum(int((raw(d0[q])[lv] != raw(ref[q])[lv]).sum()) for q in NAMES) + int((oz[lv] != o[lv]).sum()); assert float(st[..., 0].abs().max()) == 0; st.zero_()
            on = run(d, EPS); b2 += sum(int((raw(d[q])[r1] != raw(ref[q])[r1]).sum()) for q in NAMES) + sum(int((raw(d[q])[r4] != raw(ref[q])[r4]).sum()) for q in NAMES[1:]) + int((on[lv] != o[lv]).sum()); chg.append(float((d['codes'][r4] != ref['codes'][r4]).float().mean()))
            for r in crows:
                z_hx = torch.stack([unpack(L, ref, r, h)[0] for h in range(H)]); t = int(tt[r]); S, D = sd[0, r].cpu(), sd[1, r].cpu(); zr, zs = rule(L, d, X, z_hx, r, t, ly, cod, S, D, EPS); n += zs.numel(); b3 += int((zr != zs).sum()); f = (zs != z_hx).float().mean((1, 2)); b6 += int((f - st[r, :, 0].cpu()).abs().max() > 1e-6)
                sr, dr = ref_sd(L, old, inp, r, t, ly, Hk); es = max(es, float((S - sr).abs().max() / sr.abs().max())); ed = max(ed, float((D - dr).abs().max() / dr.abs().max())); bi += int((rule(L, d, X, z_hx, r, t, ly, cod, sr, dr, EPS)[0] != zs).sum())
                for h, b in enumerate(L.bits): sh.setdefault(b, []).append(float(f[h]))
            st.zero_(); tt += 1
    check(b1 == 0, f'B1 eps_B = inf == deployed codes, aux, queue, output in every row: {b1} bytes differ'); check(b2 == 0 and min(chg) > 0, f'B2 HX rows, and aux / queue / output of BDR rows == deployed: {b2} bytes differ; {min(chg):.3f} to {max(chg):.3f} of the BDR rows\' code bytes change')
    check(b3 == 0, f'B3 codes == replay190b bdr(): {b3} of {n} differ; share switched by width {({b: round(float(np.mean(v)), 4) for b, v in sorted(sh.items())})}'); check(es < 1e-6 and ed < 1e-5 and bi <= 1e-5 * n, f'B4 s, d == replay190b expressions: largest relative difference {es:.1e}, {ed:.1e}; {bi} codes would differ with those s, d (sum order of k^T O; limit 1e-5 of the elements)'); check(b6 == 0, 'B3 the kernel\'s own count of switched codes is right')


def record_check(GS, GB, dev, rec, heads, T_, at):
    R = torch.load(rec, map_location='cpu', weights_only=False); Rt = dict(R, T=T_, inputs={k: v[:T_] for k, v in R['inputs'].items()}); cod = RB.CodecB(dev); log = []; oms = []; c0, b0 = R9.candidates, RB.bdr
    def cand(cod_, x, *a): oms.append(x.clone()); return c0(cod_, x, *a)
    def bd(dec, alt, ok, step, s, d, eps): o = b0(dec, alt, ok, step, s, d, eps); log.append([t.clone() for t in (s, d, torch.where(o[0], alt, dec), cod.sp)]); return o
    R9.candidates, RB.bdr = cand, bd
    try: _, arms = RB.run_chunk(Rt, heads, cod, dev, (EPS,), track=())
    finally: R9.candidates, RB.bdr = c0, b0
    na, ix = len(arms), arms.index(('BDR', EPS)); tt0 = R['init'][0]['TT0']; n = dq = nf = 0; assert len(log) == T_
    for i in at:
        for q, (j, h) in enumerate(heads):
            b = int(R['layers'][j]['bits'][h]); s, dl, On, sp = (t[q * na + ix].float() for t in log[i]); om = oms[i][q * na + ix].float(); sd = torch.zeros(2, 2, 32, K, V, device=dev); sd[0, :, h], sd[1, :, h] = s, dl
            G = types.SimpleNamespace(step=lambda L, d, X, mode, tt, ut, st, lam, ly, dm: GB.post(L, d, X, sd, torch.full_like(mode, 4), tt, st, EPS, ly, dm)); _, rf, c, dec = T1.enc_one(GS, G, om[None].repeat(2, 1, 1), b, R['layers'][j]['w'][h], j, h, tt0 + i, torch.zeros(2, K, 9), 0.0, dev)
            eq = torch.equal((rf * c)[0], sp.cpu()); nf += not eq; n += On.numel(); dq += int((dec[0] != On.cpu()).sum()) if eq else 0
    check(dq == 0 and nf <= 0.1 * len(heads) * len(at), f'B5 state after the write == replay190b BDR on {R["rid"]} (writes {list(at)}, {len(heads)} heads): {dq} of {n} values differ where the scales agree; {nf} of {len(heads) * len(at)} encodes have another scale')


def main():
    p = argparse.ArgumentParser(); p.add_argument('part', choices=['cpu', 'compile', 'gpu']); p.add_argument('--rec', default=''); a = p.parse_args()
    if a.part == 'cpu':
        import trishim190 as TS
        ms = TS.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190b')); ms.gdn126s._shim = dict(TS.fake(), gdn98k=ms.gdn98k, gdn126s=ms.gdn126s)
        kernel_checks(ms.gdn126s, ms.gdn190b, {3: [2, 3, 4, 6, 8, 2, 3, 2], 18: [8, 2, 2, 4, 6, 3, 2, 4]}, [1, 4, 4, 0], CPU, [3, 18], 3, 4, [1, 2])
        if a.rec: record_check(ms.gdn126s, ms.gdn190b, CPU, a.rec, T1.pick(a.rec, 6), 12, (0, 11))
    elif a.part == 'compile':
        import gdn190b as GB
        from triton.runtime.driver import driver
        from triton.backends.compiler import GPUTarget
        for cap in (120, 89):
            driver.set_active(types.SimpleNamespace(get_current_device=lambda c=cap: c, get_current_stream=lambda d: 0, get_current_target=lambda c=cap: GPUTarget('cuda', c, 32), get_device_capability=lambda d=0, c=cap: (c // 10, c % 10)))
            L, d = make_layer([2, 3, 4, 6, 8, 2, 2, 3], 2, CPU, 1); inp = inputs(2, 8, 4, CPU, 1); mode = torch.tensor([1, 4], dtype=torch.int32); sd = torch.zeros(2, 2, 8, K, V)
            for nm, f, la in (('_pre', GB._pre, GB.launches_pre(L, d, inp[1], inp[3], inp[4], sd, mode, mode, 3, 1, True, 4)), ('_post', GB._post, GB.launches_post(L, d, sd[0], sd, mode, mode, torch.zeros(2, 8, 3), EPS, 3, 1))):
                for g, args, kw in la: check('cubin' in f.warmup(*args, grid=g, **kw).asm, f'C4 sm_{cap} gdn190b {nm} BC {kw["BC"]} compiles')
    else:
        import gdn126s as GS, gdn190b as GB
        dev = torch.device('cuda'); PL = torch.load(os.environ['E168_PLAN'], map_location='cpu', weights_only=False)['plan']; bits = {j: [int(b) for b in PL[k][0]] for j, k in enumerate(sorted(PL))}; H = 32; m = 48; kernel_checks(GS, GB, bits, [1, 4, 4, 0] * 12, dev, [0, 11, 18], 3, 16, [1, 2, 45, 46])
        if a.rec: record_check(GS, GB, dev, a.rec, T1.pick(a.rec, 18), 100, (0, 11, 99))
        Ls = [make_layer(bits[j], m, dev, j) for j in bits]; X = torch.zeros(m, H, K, V, device=dev); sd = torch.zeros(2, m, H, K, V, device=dev); st = torch.zeros(m, H, 3, device=dev); tt = torch.full((m,), 50, dtype=torch.int32, device=dev); inp = inputs(m, H, 16, dev, 5); mode = torch.full((m,), 4, dtype=torch.int32, device=dev); tm = 0.0
        for rep in range(12):
            torch.cuda.synchronize(); t0 = time.time()
            for j, (L, d) in enumerate(Ls): GB.pre(L, d, inp[1], inp[3], inp[4], sd, mode, tt, j, 1, True, 16); GB.post(L, d, X, sd, mode, tt, st, EPS, j, 1)
            torch.cuda.synchronize(); tm += (time.time() - t0) * (rep >= 2)
        check(tm * 100 < 30, f'T2 BDR adds {tm * 100:.1f} ms per step at 48 rows, 24 layers (limit 30 ms)')
    print('ALL PASS' if not T1.fails else f'{len(T1.fails)} FAILED: {T1.fails}'); sys.exit(bool(T1.fails))


if __name__ == '__main__': main()
