"""replay70t.py OUTDIR FIRST:LAST:STEP BITS LAYERS [PLAN] : CPU, no model. The error a twin leaves in the running state, on RECORDED inputs q, k, v, gates (E-0187 rec, the files sorted, R0 records first).
X_t = the deployed codec closed loop (mix70's plain torch reference), R_t = codec(X_t) - law(X_t); G = X - (law state), G' = law(G) + e_t R_t: linear, so ONE twin gives every arm. Arms: e = 1; random signs, one per head and block of L = 1 (8 seeds), 8 (6), 64 (6) writes.
PLAN F1 (default: F1 widths, F1u command, FU law; the inputs come from runs with HX1017, heads whose width differs start from a state on HX1017's grid) | HX (its own widths, HX1017_u2, HU: as recorded).
BITS e.g. 23, LAYERS e.g. 8-15. One npz per history: g2 [arm, head, time] = |G|^2 (seeds averaged), s2 = |law state|^2, r2 [head] mean |R|^2 / |X|^2 .., rd2 [arm, head, block of time] = |q (H G)|^2 of the reads, o2 = |q (H S)|^2, rp2 = rd2 for the matrix and the queue part alone, pj = <G, S> of e = 1.  Queue included in G, S."""
import os, sys, types, glob, time
a = sys.argv[1:]; sys.argv = sys.argv[:1]; D0 = os.path.dirname(os.path.abspath(__file__)); src = open(D0 + '/mix70.py').read(); X = types.ModuleType('mix70_ref'); X.__file__ = D0 + '/mix70.py'; exec(compile(src[:src.rindex('# ---------------------------------------------------------------- driver')], X.__file__, 'exec'), X.__dict__)
import numpy as np, torch, calw190, replay190, replay187 as RP, replay187d as RD
torch.set_grad_enabled(False); CPU = torch.device('cpu'); A = '/SSD/actquant_rloop/'; C = A + 'E-0191/out/coef/'; out = A + 'E-0194/' + a[0]; os.makedirs(out, exist_ok=True); PLAN = a[4] if len(a) > 4 else 'F1'
fs = sorted(glob.glob(A + 'E-0187/out/rec/*.pt'), key=lambda f: ('_R0' not in f, f)); i0, i1, st = map(int, a[1].split(':')); fs = fs[i0:i1:st]; BS = [int(c) for c in a[2]]; l0, l1 = map(int, a[3].split('-')); L_ = [1, 8, 64]; NS = [8, 6, 6]; T_AT = [16, 32, 64, 128, 192, 256]
F1 = torch.load(A + 'E-0194/F1.pt', map_location='cpu', weights_only=False)['plan']; UT = torch.tensor(np.load(A + 'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]); ZC = np.load(X.refs()[0].coef_path('F1u' if PLAN == 'F1' else 'HX1017_u2')); ZL = np.load(C + ('FU_lin.npz' if PLAN == 'F1' else 'HU_lin.npz')); LN = X.refs()[1]; cod = RD.CodecD(CPU)
f8 = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; x_ = lambda t: t[..., None, None]; n2 = lambda t: t.square().flatten(-2).sum(-1)
for f in fs:
    of = f"{out}/{os.path.basename(f)[:-3]}_{PLAN}_{a[2]}_{a[3]}.npz"
    if os.path.exists(of): continue
    t0 = time.time(); R = torch.load(f, map_location='cpu', weights_only=False, mmap=True); N = min(R['T'], T_AT[-1]); wd = lambda j: [int(b) for b in (F1[j][0] if PLAN == 'F1' else R['layers'][j]['bits'])]; hs = [(j, h) for j in range(l0, l1 + 1) for h, b in enumerate(wd(j)) if b in BS]; H = len(hs); bits = torch.tensor([wd(j)[h] for j, h in hs])
    w = torch.stack([(F1[j][1] if PLAN == 'F1' else R['layers'][j]['w'])[h] for j, h in hs]).float(); g_ = lambda z, ks: torch.tensor(np.array([[z[k][j, h] for k in ks] for j, h in hs]), dtype=torch.float32); co, la = g_(ZC, ('ah', 'bh', 'ch')), g_(ZL, 'abc'); U = torch.stack([UT[j, h, :, :8] for j, h in hs]); I = RP.prep(R['inputs'], hs, R['Hk'], R['H'], CPU, R['layers'][0]['l2']); psi = cod.psi(hs, CPU)
    I0 = R['init']; M = torch.stack([I0[j]['O0'][x] for j, x in hs]).float(); P = torch.stack([f8(I0[j]['qp'][:, x], I0[j]['qps'][:, x]) for j, x in hs]); V = torch.stack([f8(I0[j]['qv'][:, x], I0[j]['qvs'][:, x]) for j, x in hs]); F = M + torch.einsum('njk,njv->nkv', P, V); FP, FV = P.clone(), V.clone(); one = torch.ones(H)
    gn = torch.Generator().manual_seed(sum(map(ord, os.path.basename(f)))); arm = [0] + [i + 1 for i, n in enumerate(NS) for _ in range(n)]; na = len(arm); arm = torch.tensor(arm); e = torch.ones(na, H)
    G = torch.zeros(na, H, 128, 128); GA, GB = torch.zeros(na, H, 8, 128), torch.zeros(na, H, 8, 128); GD = torch.zeros(H, 8, 128)      # items of G: GA_j vh_j' + GB_j GD_j', vh = the twin's V
    av = lambda t: torch.stack([t[arm == i].mean(0) for i in range(4)]); g2, s2, pj, rd, o2 = [], [], [], torch.zeros(4, H, 4), torch.zeros(H, 4); rp = torch.zeros(2, 4, H, 4); r2 = torch.zeros(H); x2 = torch.zeros(H); q2 = torch.zeros(H); cs = torch.zeros(H, 2); prev = None; TT = I0[0]['TT0']; chk = 0.
    for i in range(N):
        k, v, g, be, q = (I[z][i] for z in 'kvabq')
        for n, L in enumerate(L_):
            if i % L == 0: e[arm == n + 1] = torch.randint(0, 2, (NS[n], H), generator=gn).float() * 2 - 1
        hh = lambda T: g[:, None, None] * (T - be[:, None, None] * k[:, :, None] * (k[:, None] @ T))
        hv = lambda Q: g[:, None, None] * (Q - be[:, None, None] * (Q @ k[..., None]) * k[:, None])          # queue vectors [.., H, 8, K]
        A_ = hh(G); GA, GB = hv(GA), hv(GB); HP = hv(P); m0, V0 = M, V
        M, P, V, _, _, RM, _ = X.ref_write(M, P, V, k, v, g, be, bits, w, torch.full((H,), TT + i), psi, U, co, la, one, float(ZC['kap']), float(ZC['tau']), cod); bk = be[:, None] * k; dv = V[:, 7] - v; dq = P[:, :7] - HP[:, 1:]; r0 = RP.fp8_rows(HP)[:, 0] - HP[:, 0]
        # error the read of this write sees: q (H G) + e x re-rounding of the queue items
        rm = (q[:, None] @ A_)[:, :, 0]; rq = rm + (((GA @ q[..., None])[..., 0][..., None, :] @ V0) + ((GB @ q[..., None])[..., 0][..., None, :] @ GD))[:, :, 0] + e[..., None] * ((torch.cat([r0[:, None], dq], 1) @ q[..., None])[..., 0][:, None] @ V0)[:, 0]
        Sb = F.clone(); F = hh(F); oS = (q[:, None] @ F)[:, 0] + (q * bk).sum(1, keepdim=True) * v; F = F + bk[..., None] * v[:, None]; LN.law(Sb, F, FP, FV, k, g, be, v, la[:, 0], la[:, 1], la[:, 2], one)
        E = GA[:, :, 0, :, None] * V0[:, 0, None] + GB[:, :, 0, :, None] * GD[:, 0, None]; G = (1 + x_(la[:, 1])) * A_ + (1 + x_(la[:, 2])) * E + x_(la[:, 0] - la[:, 1]) * G + x_(e) * RM
        GA = torch.cat([GA[:, :, 1:] + x_(e) * dq, (e[..., None] * (P[:, 7] - bk))[:, :, None]], 2); GB = torch.cat([GB[:, :, 1:], (e[..., None] * bk)[:, :, None]], 2); GD = torch.cat([GD[:, 1:], dv[:, None]], 1)
        b = min(3, i * 4 // N); rd[:, :, b] += av(rq.square().sum(-1)); rp[..., b] += torch.stack([av(rm.square().sum(-1)), av((rq - rm).square().sum(-1))]); o2[:, b] += oS.square().sum(-1); nr = n2(RM); r2 += nr / N; x2 += n2(m0) / N; q2 += (RM * m0).sum((1, 2)) / (nr * n2(m0)).sqrt().clamp_min(1e-20) / N
        if prev is not None: cs[:, 0] += (RM * prev).sum((1, 2)) / (nr * n2(prev)).sqrt().clamp_min(1e-20) / (N - 1)
        prev = RM
        if i + 1 in T_AT:
            Gt = G + torch.einsum('ahjk,hjv->ahkv', GA, V) + torch.einsum('ahjk,hjv->ahkv', GB, GD); g2.append(av(n2(Gt))); s2.append(n2(F)); pj.append((Gt[0] * F).sum((1, 2))); S = M + torch.einsum('njk,njv->nkv', P, V); chk = max(chk, float(((S - F - Gt[0]).abs().amax((1, 2)) / F.abs().amax((1, 2))).max()))
    np.savez(of, heads=np.array(hs), bits=bits.numpy(), at=np.array(T_AT), g2=torch.stack(g2, -1), s2=torch.stack(s2, -1), pj=torch.stack(pj, -1), rd2=rd, rp2=rp, o2=o2, r2=r2, x2=x2, cosRM=q2, lag1=cs[:, 0], chk=chk, plan=PLAN, L=np.array(L_), rec=os.path.basename(f)); print(os.path.basename(f), PLAN, H, 'heads', N, f'writes; e = 1 arm against codec - law run apart {chk:.1e}; {time.time() - t0:.0f} s', flush=True)
