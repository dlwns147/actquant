"""replay70.py REC.pt [heads per width] [writes]: CPU, no model. mix70's plain torch reference of the write, closed loop on RECORDED q, k, v, gates of one history (plan HX1017, its real constants HU law, HX1017_u2
command), arms s = 1 | 0 | rand from the same start on the same inputs. Asks: do the residuals of the modes have the same size, and does the state stay bounded?"""
import os, sys, types
a = sys.argv[1:]; sys.argv = sys.argv[:1]; D0 = os.path.dirname(os.path.abspath(__file__)); src = open(D0 + '/mix70.py').read(); X = types.ModuleType('mix70_ref'); X.__file__ = D0 + '/mix70.py'; exec(compile(src[:src.rindex('# ---------------------------------------------------------------- driver')], X.__file__, 'exec'), X.__dict__)
import numpy as np, torch, calw190, replay190, replay187 as RP, replay187d as RD
torch.set_grad_enabled(False); n = int(a[1]) if len(a) > 1 else 4; CPU = torch.device('cpu'); R = torch.load(a[0], map_location='cpu', weights_only=False, mmap=True); N = min(R['T'], int(a[2]) if len(a) > 2 else 10 ** 9); by = {}; C = '/SSD/actquant_rloop/E-0191/out/coef/'
for j in range(R['NL']):
    for h in range(R['H']): by.setdefault(int(R['layers'][j]['bits'][h]), []).append((j, h))
hs = [x for b in sorted(by) for x in by[b][len(by[b]) // (2 * n)::max(1, len(by[b]) // n)][:n]]; H = len(hs); g_ = lambda z, ks: torch.tensor(np.array([[z[k][j, h] for k in ks] for j, h in hs]), dtype=torch.float32); ZC = np.load(X.refs()[0].coef_path('HX1017_u2')); co = g_(ZC, ('ah', 'bh', 'ch')); la = g_(np.load(C + 'HU_lin.npz'), 'abc')
UT = torch.tensor(np.load('/SSD/actquant_rloop/E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]); U = torch.stack([UT[j, h, :, :8] for j, h in hs]); I = RP.prep(R['inputs'], hs, R['Hk'], R['H'], CPU, R['layers'][0]['l2']); bits = torch.tensor([int(R['layers'][j]['bits'][h]) for j, h in hs]); w = torch.stack([R['layers'][j]['w'][h] for j, h in hs]); cod = RD.CodecD(CPU); psi = cod.psi(hs, CPU)
f8 = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; I0 = R['init']; M0 = torch.stack([I0[j]['O0'][x] for j, x in hs]).float(); P0 = torch.stack([f8(I0[j]['qp'][:, x], I0[j]['qps'][:, x]) for j, x in hs]); V0 = torch.stack([f8(I0[j]['qv'][:, x], I0[j]['qvs'][:, x]) for j, x in hs]); S0 = M0 + torch.einsum('njk,njv->nkv', P0, V0); nm = lambda x: x.flatten(1).norm(dim=1)
print(R['rid'], H, 'heads,', N, 'writes; median gate by width', {b: round(float(I['a'][:, bits == b].median()), 4) for b in by}); rg = torch.Generator().manual_seed(1); at = [x for x in (16, 64, 256, 512, 1024, 2048) if x < N] + [N]; res = {}
for arm in ('1', '0', 'rand'):
    M, P, V = (S0.clone(), P0 * 0, V0 * 0) if arm == '0' else (M0.clone(), P0.clone(), V0.clone()); E = S0.clone(); rr = torch.zeros(H); r2 = []; prev = None; lag = torch.zeros(H); al = torch.zeros(H)
    for i in range(N):
        k, v, g, be = (I[z][i] for z in 'kvab'); s = torch.randint(0, 2, (H,), generator=rg).float() * 2 - 1 if arm == 'rand' else torch.full((H,), float(arm)); E, _ = RP.gdn(E, k, v, g, be); m0 = M; M, P, V, _, _, Rr, _ = X.ref_write(M, P, V, k, v, g, be, bits, w, torch.full((H,), I0[0]['TT0'] + i), psi, U, co, la, s, float(ZC['kap']), float(ZC['tau']), cod)
        x = nm(Rr) / nm(E); rr += x / N; r2.append(x); al += (Rr * m0).sum((1, 2)) / nm(Rr) / nm(m0) / N; lag += 0 if prev is None else (Rr * prev).sum((1, 2)) / nm(Rr) / nm(prev) / (N - 1); prev = Rr
        if i + 1 in at: S = M + torch.einsum('njk,njv->nkv', P, V); res[arm, i + 1] = (nm(S) / nm(E), nm(S - E) / nm(E))
    res[arm] = rr, al, lag
md = lambda x, b: f'{float(x[bits == b].median()):.4f}'
for b in sorted(by):
    print(f'== {b} bit, {int((bits == b).sum())} heads: medians over heads')
    for arm in ('1', '0', 'rand'): print(f'  s = {arm:4s} |R| / |exact state| per write {md(res[arm][0], b)}  cos(R, M0) {md(res[arm][1], b)}  cos(R, R before) {md(res[arm][2], b)} | |state| / |exact| at {at}: {[md(res[arm, t][0], b) for t in at]} (largest {float(res[arm, N][0][bits == b].max()):.3g}) | state error {[md(res[arm, t][1], b) for t in at]}')
