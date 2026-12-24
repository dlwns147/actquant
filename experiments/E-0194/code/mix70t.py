"""mix70t.py (step 70, size-matched) = mix70.py (imported, not edited) with the residual taken from a TWIN.  In a freed (row, layer) the stored codec state of the row goes on as X_t: the deployed codec itself, fed with the k, v and
gates of the running row. R_t = codec(X_t) - law(X_t), matrix and queue. The running state is X' = law(X) + e R_t. So |R_t| depends on the inputs only, not on e: for equal inputs every mode injects errors of equal size.
Carried as X = X_t + D, D' = law(D) + (e - 1) R_t (mix70tk.py): the twin runs through the deployed kernels unedited, and at e = 1 D is exactly 0, the state and the output are the codec's own words.
E194_S = 0 | 1 | rand, E194_SEED, E194_SMAP (0 | 1 | 2 per head) as in mix70. E194_BLOCK = L: the random sign is held while (encode count of the row) // L is constant; L = 1 gives mix70's signs.
Entry by head as in mix70: e = 0 merges the queue into the matrix (= lin191 / mix68), e = 1 and random start from D = 0.
E194_SHADOW = 1 (check): the FP32 state of mix68 runs beside and supplies the output of the e = 0 heads; X against it, and the number of non-zero values of D in the e = 1 heads, are reported.
Output OUT.res.npz: st [row, layer, head, mix70tk.NAMES]; OUT.cmp.npz and OUT.rsr.npz count the twins too.    usage: mix70t.py --spec S --out O | test [writes] | compile"""
import os, sys, json, time, types
import numpy as np, torch
D0 = os.path.dirname(os.path.abspath(__file__)); TEST = len(sys.argv) > 1 and sys.argv[1] in ('test', 'compile'); BLOCK = int(os.environ.get('E194_BLOCK', '1')); assert BLOCK >= 1; CPU = torch.device('cpu'); QN = ('qp', 'qps', 'qv', 'qvs'); M_ = 8


def formulas():
    """mix70 up to its driver: signs, keys, the plain torch reference (no engine import)"""
    f = D0 + '/mix70.py'; s = open(f).read(); m = types.ModuleType('mix70_part'); m.__file__ = f; exec(compile(s[:s.rindex('# ---------------------------------------------------------------- driver')], f, 'exec'), m.__dict__); return m


def signs(X, key, t, ly, sm, L): return X.signs(key, torch.div(t, L, rounding_mode='floor'), ly, sm)
def new_buf(m, H, dev, slab):
    import mix70tk as K8; z = lambda *s: torch.zeros(*s, device=dev); return dict(D=slab, A=z(m, M_, H, 128), B=z(m, M_, H, 128), DV=z(m, M_, H, 128), s=z(m, H), ST=z(m, H, K8.NS), RP=z(m, H, K8.NR))
def f8(c, s): return c.view(torch.float8_e4m3fn).float() * s[..., None]
def total(M, d, b):
    """X = twin + D, matrix + queue; M = the twin's matrix"""
    return M + b['D'] + torch.einsum('mjhk,mjhv->mhkv', f8(d['qp'], d['qps']) + b['A'], f8(d['qv'], d['qvs'])) + torch.einsum('mjhk,mjhv->mhkv', b['B'], b['DV'])


def dev_write(K8, K9, L, d, old, b, Y, SS, inp, o, la, mode, tt, ly, l2, Hk):
    """after the deployed write of the twin (d, o; Y = M_t before): SS := M_t' (phase of this write), then D, the queue of D and the output of the freed rows"""
    K9.m0(L, d, SS, (mode == 0).int() * 2, tt + 1, ly, 1); g, a, k = K8.dev70_launch(L, d, old, b, Y, SS, inp, o, la, mode, l2, Hk); K8._dev70[g](*a, **k)


# ---------------------------------------------------------------- tests
def test(N=64):
    """rows, all from one start on the same inputs: 0 e = 0 | 1 e = 1 | 2 random | 3 random, blocks of 8 | 4 mixed by head 0 1 2. X against explicit float64 matrices (matrix + 8 full queue matrices) that take only R_t from the twin"""
    import trishim190 as TR; X = formulas(); f0 = TR.fake; TR.fake = lambda: X._more(f0()); ms = TR.load_mods(('gdn98k', 'gdn98x', 'gdn126s', 'gdn190r', 'cmp191k', 'mix70tk')); import test190s1 as TS, replay187 as RP; GS, G9, K9, K8 = ms.gdn126s, ms.gdn190r, ms.cmp191k, ms.mix70tk; LN = X.refs()[1]
    m, ly, Hk, bits = 5, 11, 2, [2, 3, 4, 6, 8, 2, 3, 2]; H = len(bits); L, d = TS.make_layer(bits, 1, CPU, 21); d = {n: t.repeat(m, *[1] * (t.dim() - 1)).contiguous() for n, t in d.items()}; tt = torch.full((m,), 37, dtype=torch.int32); gn = torch.Generator().manual_seed(4); rd = lambda *s: torch.rand(*s, generator=gn)
    co = torch.stack([.004 * rd(H), .5 * rd(H), .5 * rd(H)], 1).contiguous(); la = torch.stack([-.004 * rd(H), -.5 * rd(H), -.5 * rd(H)], 1).contiguous(); ut = TS.tables(None, ly + 1, H)[:, ly].contiguous(); os.environ.update(E163_RC0='1', E168_QUOT='1'); per = GS.per_from(json.load(open(os.environ['E126_AUTO'].rsplit(':', 1)[0]))['auto_max'])
    z = lambda *s: torch.zeros(*s); two = torch.full((m,), 2, dtype=torch.int32); mode = two * 0; Y, SS = z(m, H, 128, 128), z(m, H, 128, 128); b = new_buf(m, H, CPU, z(m, H, 128, 128)); cs, st = z(m, H, 5), z(m, H, 3); kind = torch.tensor([0, 1, 2, 2, 9])[:, None].expand(m, H).clone(); kind[4] = torch.arange(H) % 3; mg = kind == 0; one = kind == 1; LB = [1, 1, 1, 8, 1]
    key = X.row_keys(['a'] * m, 3); x_ = lambda t: t[..., None, None]; dbl = lambda t: t.double(); K9.m0(L, d, Y, two, tt, ly, 1); q8 = lambda: torch.einsum('mjhk,mjhv->mjhkv', dbl(f8(d['qp'], d['qps'])), dbl(f8(d['qv'], d['qvs'])))
    Mx, Qx = dbl(Y), q8(); QS = Qx.sum(1); Mx = torch.where(x_(mg), Mx + QS, Mx); Qx = torch.where(x_(mg)[:, None], 0., Qx); b['D'].copy_(torch.where(x_(mg), QS.float(), 0.)); b['A'].copy_(torch.where(mg[:, None, :, None], -f8(d['qp'], d['qps']), 0.)); F = (Mx + Qx.sum(1)).float().view(m * H, 128, 128).clone(); FP, FV = z(m * H, 8, 128), z(m * H, 8, 128)
    e_ = el = 0.; eo = torch.zeros(2, m, dtype=torch.float64); nz = no = nr = 0; sg = []; grow = []
    for i in range(N):
        inp = tuple(t.repeat(m, *[1] * (t.dim() - 1)).contiguous() for t in TS.inputs(1, H, Hk, CPU, 5000 + i)); s = torch.stack([signs(X, key[r:r + 1], tt[r:r + 1], ly, kind[r:r + 1], LB[r])[0] for r in range(m)]); b['s'].copy_(s); sg.append(s); old = {n: d[n].clone() for n in QN}; o = z(m * H, 128).bfloat16(); Qt = q8()
        K9.m0(L, d, Y, two, tt, ly, 1); GS.step(*inp, o, L, d, SS, L.xcls, True, m, H, Hk, 128, 128, 8, NW=4, per=per, mode=two.clamp(max=1), msel=1, chk=True, dm=1, tt=tt, sb=tt, ly=ly); K9.comp(L, d, SS, Y, inp[1], inp[3], inp[4], co, cs, two, tt, .5, .05, ly, 1, True, Hk); G9.step(L, d, SS, two, tt, ut, st, 32., ly, 1); ot = o.clone(); st0 = b['ST'][..., 1].clone()
        dev_write(K8, K9, L, d, old, b, Y, SS, inp, o, la, mode, tt, ly, True, Hk); dR = b['ST'][..., 1] - st0; nr += int((dR != dR[:1]).sum()); no += int((o != ot).view(m, H, -1)[one].sum()); nz += sum(int((b[n].transpose(1, 2) if n != 'D' else b[n])[one].count_nonzero()) for n in ('D', 'A', 'B'))
        q, k = (dbl(RP.l2n(t.view(m, Hk, 128).float())).repeat_interleave(H // Hk, 1) for t in inp[:2]); v, g, be = dbl(inp[2]).view(m, H, 128), dbl(inp[3].float().exp()).view(m, H), dbl(inp[4]).view(m, H); q = q * 128 ** -.5; lw = lambda j: x_(dbl(la[:, j])[None].expand(m, H))
        def hh(T): u = T.dim() == 5; G, B_ = (x_(t)[:, None] if u else x_(t) for t in (g, be)); K_ = k[:, None] if u else k; return G * (T - B_ * K_[..., None] * (K_[..., None, :] @ T))
        def law(M, Q): A = hh(M); Q = hh(Q); E = Q[:, 0]; return A + E + lw(0) * M + lw(1) * (A - M) + lw(2) * E, torch.cat([Q[:, 1:], x_(be)[:, None] * (k[..., None] * v[..., None, :])[:, None]], 1)
        lM, lQ = law(dbl(Y), Qt); RM, RQ = dbl(SS) - lM, q8() - lQ; HQ = hh(Qt); r0 = dbl(RP.fp8_rows((g[..., None] * (dbl(f8(old['qp'], old['qps']))[:, 0] - (be[..., None] * k) * (k * dbl(f8(old['qp'], old['qps']))[:, 0]).sum(-1, keepdim=True))).float()))
        dq0 = r0[..., None] * dbl(f8(old['qv'], old['qvs']))[:, 0][..., None, :] - HQ[:, 0]; hS = hh(Mx + Qx.sum(1)) + x_(be) * k[..., None] * v[..., None, :]; rd_ = (q[..., None, :] @ (hS + x_(dbl(s)) * (dq0 + RQ[:, :7].sum(1))))[..., 0, :]
        rt = (q[..., None, :] @ (hh(dbl(Y) + Qt.sum(1)) + x_(be) * k[..., None] * v[..., None, :] + dq0 + RQ[:, :7].sum(1)))[..., 0, :]; dT = (dbl(ot).view(m, H, 128) - rt).abs().amax(-1) / rt.abs().amax(-1); dv = dbl(ot).view(m, H, 128) + rd_ - rt; eo = torch.maximum(eo, torch.stack([dT, (dv - dbl(o).view(m, H, 128)).abs().amax(-1) / dv.abs().amax(-1)]).amax(-1)); nM, nQ = law(Mx, Qx); Mx, Qx = nM + x_(dbl(s)) * RM, nQ + x_(dbl(s))[:, None] * RQ
        tot = total(SS, d, b); w = Mx + Qx.sum(1); e_ = max(e_, float(((tot - w).abs().amax((-1, -2)) / w.abs().amax((-1, -2))).max()))
        kf, gf, bf, vf = k.float().reshape(m * H, 128), g.float().view(-1), be.float().view(-1), v.float().reshape(m * H, 128); Sb = F.clone(); F = gf[:, None, None] * (F - bf[:, None, None] * kf[:, :, None] * (kf[:, None] @ F)) + bf[:, None, None] * kf[:, :, None] * vf[:, None]; LN.law(Sb, F, FP, FV, kf, gf, bf, vf, *(la[:, j].repeat(m) for j in range(3)), torch.ones(m * H)); FF = F.view_as(tot); el = max(el, float(((tot - FF).abs().amax((-1, -2)) / FF.abs().amax((-1, -2)))[mg].max())); grow = [(tot[r] - FF[r]).norm() / FF[r].norm() for r in range(m)]; tt += 1
    sg = torch.stack(sg); n8 = int((sg[1:, 3] != sg[:-1, 3]).any(-1).sum()); print(f"[test] {N} writes, widths {bits}, rows e = 0 / 1 / random / random in blocks of 8 / mixed by head\n  X = twin + D against explicit float64 matrices: state within {e_:.1e}, output = the twin's word + the reference's difference within {[f'{x:.1e}' for x in eo[1].tolist()]} by row, relative to the head's largest element (one bf16 rounding, 2^-8: 3.9e-03); the deployed kernel's own output against a float64 read of its state (it rounds twice) {[f'{x:.1e}' for x in eo[0].tolist()]}\n  e = 0 heads against lin191.law: {el:.1e}\n  e = 1 heads: non-zero values in D {nz}, output words that differ from the twin {no}\n  |R|^2 per write and head: {nr} of {N * m * H} differ between the modes\n  |X - law state| / |law state| at the end by row {[round(float(x), 4) for x in grow]}; writes at which row 3 changes a sign {n8}; mean sign {float(sg[:, 2].mean()):+.3f}")
    i = {n: j for j, n in enumerate(K8.NAMES)}; S = b['ST']; print(f"  statistics: writes {sorted(set(S[..., 0].flatten().tolist()))}, |R| / |M_t| by head {[round(float(x), 4) for x in S[0, :, 3] / N]}, |D| / |M_t| by row {[round(float(x), 4) for x in S[..., i['D_over_M']].mean(1) / N]}")
    assert e_ < 2e-6 and float(eo[1].max()) < 3.95e-3 and el < 2e-6 and nz == no == nr == 0 and n8 <= N // 8 + 1 and bool(torch.isfinite(S).all())


def compile_all():
    import mix70tk as K8, test190s1 as TS; from triton.runtime.driver import driver; from triton.backends.compiler import GPUTarget
    for cap in (120, 89):
        driver.set_active(types.SimpleNamespace(get_current_device=lambda c=cap: c, get_current_stream=lambda d: 0, get_current_target=lambda c=cap: GPUTarget('cuda', c, 32), get_device_capability=lambda d=0, c=cap: (c // 10, c % 10)))
        for H, Hk in ((8, 4), (32, 16)): m = 2; L, d = TS.make_layer(([2, 3, 4, 6, 8, 2, 2, 3] * 4)[:H], m, CPU, 1); x = lambda: torch.zeros(m, H, 128, 128); g, a, kw = K8.dev70_launch(L, d, {n: d[n].clone() for n in QN}, new_buf(m, H, CPU, x()), x(), x(), TS.inputs(m, H, Hk, CPU, 1), torch.zeros(m * H, 128, dtype=torch.bfloat16), torch.zeros(H, 3), torch.tensor([0, 2], dtype=torch.int32), True, Hk); k = K8._dev70.warmup(*a, grid=g, **kw); assert 'cubin' in k.asm; print(f'[compile] sm_{cap} _dev70 H {H}: shared {k.metadata.shared} B', flush=True)


if __name__ == '__main__' and TEST:
    a = sys.argv[1:]; sys.argv = sys.argv[:1]; (test(*map(int, a[1:])) if a[0] == 'test' else compile_all()); print(f'[{a[0]}] ALL PASS'); sys.exit()

# ---------------------------------------------------------------- driver
import mix70 as X, mix70tk as K8
CP, LN, BN, K9, d170, ls126 = X.CP, X.LN, X.BN, X.K9, X.d170, X.ls126; FREE, LA, SG, SH, KEY, DIFF, SHADOW = X.FREE, X.LA, X.SG, X.SH, X.KEY, X.DIFF, X.SHADOW


def bufs(j, d):
    m, H = d['f32'].shape[:2]; dev = d['f32'].device
    if j not in FREE:
        assert len(KEY[0]) == m, (len(KEY[0]), m); KEY[0] = KEY[0].to(dev); FREE[j] = new_buf(m, H, dev, d['f32']); SG[j] = X.SM[j, :H].to(dev); LA[j] = torch.tensor(np.stack([LN.CO[x][j] for x in 'abc'], -1), device=dev).contiguous()
        if SHADOW: SH[j] = dict(d, f32=torch.zeros_like(d['f32'])); LN.ORD[j] = j; DIFF or DIFF.extend((torch.zeros(24, device=dev), torch.zeros(24, 2, dtype=torch.long, device=dev)))
    return FREE[j]


def step70t(GS, s, j, qc, kc, vc, gc, bc, o, L, d, SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER):
    mode = d['mode']; b = bufs(j, d); assert d['f32'] is b['D'] and SS.shape == (m, L.H, 128, 128); inp = (qc, kc, vc, gc, bc)
    if 'Y' not in CP.BUF: CP.BUF['Y'] = torch.zeros_like(SS)
    if j not in CP.CS: CP.CS[j] = (torch.tensor(CP.CO[j], device=SS.device).contiguous(), torch.zeros(m, L.H, 5, device=SS.device))
    Y = CP.BUF['Y']; me = torch.where(mode == 0, 2, mode).contiguous(); old = {n: d[n].clone() for n in QN}; b['s'].copy_(signs(X, KEY[0], d170.TT, j, SG[j], BLOCK))
    # cmp191.step_cmp for every row, the freed ones included (their twin), without its FP32 launch
    K9.m0(L, d, Y, me, d170.TT, j, d170.DM); GS.step(*inp, o, L, d, SS, L.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=PER, mode=me.clamp(max=1), msel=1, chk=True, **d170.kw(j, d))
    K9.comp(L, d, SS, Y, kc, gc, bc, *CP.CS[j], me, d170.TT, CP.KAP, CP.TAU, j, d170.DM, l2, Hk); BN.G9.step(L, d, SS, me, d170.TT, BN.S.ut[j], BN.S.st[j], BN.LAM, j, d170.DM)
    dev_write(K8, K9, L, d, old, b, Y, SS, inp, o, LA[j], mode, d170.TT, j, l2, Hk)
    if SHADOW:
        fr = (mode == 0)[:, None]; z, one = fr & (SG[j] == 0), fr & (SG[j] == 1); tot = total(SS, d, b); DIFF[1][j] += torch.stack([((b['D'] != 0).flatten(2).sum(-1) * one).sum() + sum(((b[n] != 0).sum((1, 3)) * one).sum() for n in 'AB'), one.sum()])
        def law32(GS, s, j, qc, kc, vc, gc, bc, o, L, d, *a): L32, d32 = ls126.lay32(L, d, m); GS.step(qc, kc, vc, gc, bc, o, L32, d32, SS, L32.xcls, l2, m, Hh, Hk, DK, DV, MM, NW=NW, nw=NWC, per=None, mode=mode, msel=0, qsh=0)
        o0 = o.clone(); LN.s0 = law32; LN.step_lin(GS, s, j, *inp, o0, L, SH[j], SS, l2, m, Hh, Hk, DK, DV, MM, NW, NWC, PER); F = SH[j]['f32']; o.copy_(torch.where(z[..., None], o0.view(m, Hh, DV), o.view(m, Hh, DV)).view_as(o)); DIFF[0][j] = torch.maximum(DIFF[0][j], ((tot - F).abs().amax((-1, -2)) / F.abs().amax((-1, -2)).clamp_min(1e-30) * z).max())
    d170.after(j)


def apply70t(eng, sl, todo, rid2row, hook):
    stA = sl.state['S']; new = []
    for r, ac in todo:
        assert len(ac) == 1 and ac[0].split('@')[0] == 'stopq', ('mix70t rows take rsr and stopq@layers only', ac)
        for j in BN.BR.B._sel(ac[0], stA)[1]: d = stA[j]; assert int(d['mode'][r]) == 2, ('a freed layer must be in the rsr state', r, j); bufs(j, d); new.append((r, j, {n: d[n][r].clone() for n in QN}))
    X._a0(eng, sl, todo, rid2row, hook)                     # slab := M0 + queue, stored queue := 0, mode 0; codes and scales stay
    for r, j, old in new:
        d = stA[j]; b = FREE[j]; [d[n][r].copy_(t) for n, t in old.items()]; P, V = f8(old['qp'], old['qps']), f8(old['qv'], old['qvs']); z = SG[j] == 0
        if SHADOW: SH[j]['f32'][r].copy_(d['f32'][r])
        b['D'][r].copy_(torch.einsum('jhk,jhv->hkv', P, V) * z[:, None, None]); b['A'][r].copy_(-P * z[None, :, None]); b['B'][r] = 0; b['DV'][r] = 0; b['RP'][r] = 0
    print(f'[mix70t] {len(new)} (row, layer) pairs freed with a twin, e = {X.SMAP or X.MODE_S}, sign blocks of {BLOCK}', flush=True)


def install(): X.i0(); assert ls126.step_ls is CP.step_cmp; ls126.step_ls = step70t; BN._apply = apply70t


def main():
    arg = lambda n: sys.argv[sys.argv.index(n) + 1]; rows = json.load(open(arg('--spec')))['rows']; out = arg('--out'); assert all(['rsr'] in [a for _, a in x.get('sched', [])] for x in rows), 'every row needs rsr'; KEY.append(X.row_keys([x['rid'] for x in rows], X.SEED))
    BN.install = install; BN.main(); CP.finish(out); st = torch.stack([FREE[j]['ST'] for j in range(24)], 1).cpu().numpy(); np.savez(out + '.res.npz', st=st, names=np.array(K8.NAMES), rids=np.array([x['rid'] for x in rows]), s=X.MODE_S, smap=X.SM.numpy(), smap_file=X.SMAP, seed=X.SEED, block=BLOCK, law=LN.PLAN, comp=CP.NAME, twin=1)
    w = st[..., 0]; f = w > 0; i = {x: n for n, x in enumerate(K8.NAMES)}; q = lambda n, c=None: np.percentile((st[..., i[n]] / np.maximum(w if c is None else st[..., i[c]], 1))[f], (5, 50, 95)).round(4).tolist() if f.any() else None
    print(f"[mix70t] e {X.SMAP or X.MODE_S} (heads law / codec / random of all 24 layers: {[int((X.SM == n).sum()) for n in range(3)]}) seed {X.SEED} block {BLOCK} law {LN.PLAN}: freed head-writes {w.sum():.0f}, mean e {st[..., i['sum_e']].sum() / max(w.sum(), 1):+.4f}; percentiles 5 50 95 over row-heads: |R_t| / |M_t| {q('R_over_M')}, |D| / |M_t| {q('D_over_M')}, cos(R_t, M_t) {q('cos_R_M')}, cos(R_t, R_t before) {q('lag1_cos', 'lag1_pairs')}", flush=True)
    if SHADOW: t = DIFF[1].sum(0).tolist(); print(f'[mix70t] shadow: e = 0 heads, largest relative difference to the state of mix68 {float(DIFF[0].max()):.2e}; e = 1 heads, non-zero values of D {t[0]} in {t[1]} head-writes', flush=True)


if __name__ == '__main__': main()
