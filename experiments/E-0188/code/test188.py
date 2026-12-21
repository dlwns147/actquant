"""E-0188 CPU unit tests (no GPU; container, CUDA_VISIBLE_DEVICES= , PYTHONPATH with E-0185/code and E-0188/code).
T1 QERA optimality: objective of D* == Eckart-Young bound sum_{i>r} sigma_i^2(L^T E) and <= every rank-r competitor (random, perturbed D*,
   multi-start gradient descent on factors); rank-deficient Omega; Omega = I gives SVD_r(E); subspace-iteration path == exact path.
T2 sidecar recurrence == post-hoc projection on a replay: toy GDN with a codec residual injected at every write; D-channel arm with
   dE = E U U^T vs sidecar M (init S_eff U) read correction U (M^T q - U^T o): every read equal (fp64); and M == (S_codec + D) U.
T3 no future read leaks into a write-time arm: perturb record entries after the write (q, k, a, b at indices > n) -> every write-time basis
   and dE (Vn, Vs, OBn, CpQ, ObQ, ES, CR, Rn, Lc, Lw, Lrand) bitwise unchanged; the oracle (Xn, XQ) changes (the perturbation reaches it).
T4 energy matching: mk set (X, R, V, OB, ES ordered bases + capped QERA) and mv set (value side) remove the shared target per head.
T5 8-bit sidecar storage: |q8(M) - M| <= scale / 2 per column, bytes = K m + 2 m.
T6 NNLS (all active sets) == fine projected-gradient optimum.
T7 V-scale: s* = <GE,GD>/||GD||^2 maximises g(s) = ||GE||^2 - ||G(E - s D)||^2 and equals (a + b) / (2 a).
T8 H3 corrections: par + perp == c; par is the projection of c on z; gamma arms linear in z."""
import os, sys, math, torch
os.environ['E188_EXACT'] = os.environ.get('E188_EXACT', '1')
torch.manual_seed(0)
import lib188 as L8, hook188 as H8, hook185 as H5
ok = []


def check(name, cond, info=''):
    ok.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


def obj(Om, E, D): return float(L8.wnorm2(Om, E - D).sum())


# ---------------- T1
for trial, (Kk, Vv, r, rankdef) in enumerate([(6, 5, 2, False), (8, 7, 3, True), (10, 4, 2, False)]):
    E = torch.randn(1, Kk, Vv, dtype=torch.float64)
    A = torch.randn(1, Kk, 3 if rankdef else Kk, dtype=torch.float64); Om = A @ A.transpose(-1, -2)
    D, (P, C) = L8.qera(E, Om, r, ridge=0.0 if not rankdef else 1e-9, exact=True)
    Omr = Om + (0.0 if not rankdef else 1e-9) * Om.diagonal(dim1=-2, dim2=-1).sum(-1)[..., None, None] / Kk * torch.eye(Kk, dtype=torch.float64)
    Lc = torch.linalg.cholesky(Omr); sv = torch.linalg.svdvals(Lc.transpose(-1, -2) @ E)[0]
    bound = float((sv[r:] ** 2).sum()); f0 = obj(Omr, E, D)
    best = math.inf
    for _ in range(3000):
        Dr = torch.randn(1, Kk, r, dtype=torch.float64) @ torch.randn(1, r, Vv, dtype=torch.float64); best = min(best, obj(Omr, E, Dr))
    for _ in range(200):
        best = min(best, obj(Omr, E, (P + 1e-3 * torch.randn_like(P)) @ (C + 1e-3 * torch.randn_like(C))))
    for st in range(10):        # gradient descent on factors from random starts
        Pa = torch.randn(1, Kk, r, dtype=torch.float64, requires_grad=True); Ca = torch.randn(1, r, Vv, dtype=torch.float64, requires_grad=True)
        opt = torch.optim.Adam([Pa, Ca], lr=0.05)
        for it in range(1500):
            opt.zero_grad(); l = L8.wnorm2(Omr, E - Pa @ Ca).sum(); l.backward(); opt.step()
        best = min(best, float(l.detach()))
    check(f'T1.{trial} QERA == Eckart-Young bound', abs(f0 - bound) <= 1e-9 * max(1, bound), f'f {f0:.6e} bound {bound:.6e}')
    check(f'T1.{trial} QERA <= all competitors', f0 <= best + 1e-9 * max(1, abs(best)), f'f {f0:.6e} best other {best:.6e}')
    check(f'T1.{trial} stored factors rank r, D = P C', torch.allclose(D, P @ C) and int(torch.linalg.matrix_rank(D[0])) <= r)
E = torch.randn(3, 128, 128, dtype=torch.float64); I = torch.eye(128, dtype=torch.float64).expand(3, 128, 128)
D, _ = L8.qera(E, I, 8, 0.0, exact=True); U, S, Vh = torch.linalg.svd(E); Dsvd = U[..., :8] @ torch.diag_embed(S[..., :8]) @ Vh[..., :8, :]
check('T1 Omega = I -> SVD_8(E)', torch.allclose(D, Dsvd, atol=1e-9), f'{float((D - Dsvd).abs().max()):.2e}')
A = torch.randn(3, 128, 64, dtype=torch.float64); Om = A @ A.transpose(-1, -2)
De, _ = L8.qera(E, Om, 8, 1e-6, exact=True); Ds, _ = L8.qera(E, Om, 8, 1e-6, exact=False, gen=torch.Generator().manual_seed(1), iters=40)
fe, fs = obj(Om, E, De), obj(Om, E, Ds)
check('T1 subspace-iteration QERA objective == exact (rank-deficient Omega, ridge 1e-6)', abs(fs - fe) <= 1e-5 * fe, f'exact {fe:.6e} subspace {fs:.6e}')

# ---------------- T2
Kk, Vv, m, T = 16, 12, 3, 60
U = torch.linalg.qr(torch.randn(Vv, m, dtype=torch.float64))[0]
Sc = torch.randn(Kk, Vv, dtype=torch.float64)          # codec state before t0 (carries pre-window error)
D = torch.zeros(Kk, Vv, dtype=torch.float64); M = Sc @ U
mx = 0.0; mxM = 0.0; nrm = 0.0
for t in range(T):
    k = torch.nn.functional.normalize(torch.randn(Kk, dtype=torch.float64), dim=0); q = torch.randn(Kk, dtype=torch.float64) / 4
    a = torch.rand((), dtype=torch.float64) * 0.5 + 0.5; be = torch.rand((), dtype=torch.float64); v = torch.randn(Vv, dtype=torch.float64)
    A = a * (torch.eye(Kk, dtype=torch.float64) - be * torch.outer(k, k))
    st = A @ Sc + be * torch.outer(k, v)               # kernel: pre-store state, read o = st^T q
    o = st.T @ q
    o_proj = o + (A @ D).T @ q                         # D-channel read (D before this write's removal)
    M = L8.sidecar_step(M, k, a, be, v, U)
    o_sc = o + L8.sidecar_corr(M, U, q, o)
    mx = max(mx, float((o_sc - o_proj).abs().max())); nrm = max(nrm, float((o_proj - o).abs().max()))
    mxM = max(mxM, float((M - (st + A @ D) @ U).abs().max()))
    Et = 0.3 * torch.randn(Kk, Vv, dtype=torch.float64)  # codec residual of write t
    Sc = st + Et; D = A @ D - L8.vproj(Et, U)
check('T2 sidecar read == post-hoc value-projection read (every step)', mx < 1e-10 and nrm > 1e-3, f'max diff {mx:.2e} (correction size {nrm:.2e})')
check('T2 sidecar M == (pre-store S_codec + A D) U', mxM < 1e-10, f'max {mxM:.2e}')

# ---------------- T3
NL, Hk, Hh, Tn = 2, 2, 4, 200
F = dict(n0=900, q=torch.randn(Tn, NL, Hk, 128).half(), k=torch.nn.functional.normalize(torch.randn(Tn, NL, Hk, 128), dim=-1).half(),
         a=torch.rand(Tn, NL, Hh) * 0.3 + 0.7, b=torch.rand(Tn, NL, Hh))
G0 = torch.randn(NL, Hh, 128, 128); C = dict(Opool=G0 @ G0.transpose(-1, -2), nnls=torch.rand(NL, Hh, 3),
                                             Lc=torch.linalg.qr(torch.randn(NL, Hh, 128, 8))[0], Lw=torch.linalg.qr(torch.randn(NL, Hh, 128, 8))[0], s_V=0.6)
lor = torch.linalg.qr(torch.randn(NL, Hh, 128, 8))[0]
n = 1000; j = 1; i0 = n + 1 - F['n0']
E = torch.randn(Hh, 128, 128, dtype=torch.float64)
WT = ('Vn', 'Vs', 'OBn', 'CpQ', 'ObQ', 'ES', 'CR', 'Rn')


def run(Fx):
    B = H8.hist_bases(Fx, j, n, Hh, Hh // Hk, 8, 4, C, lor, 188, 7, 'cpu')
    dE = {kd: H8.arm_dE(kd, E, B, 8, s_V=C['s_V'], gen=torch.Generator().manual_seed(3)) for kd in WT + ('Xn', 'XQ')}
    return B, dE
B1, d1 = run(F)
F2 = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in F.items()}
F2['q'][i0:] = torch.randn_like(F2['q'][i0:].float()).half(); F2['k'][i0:] = torch.nn.functional.normalize(torch.randn_like(F2['k'][i0:].float()), dim=-1).half()
F2['a'][i0:] = torch.rand_like(F2['a'][i0:]); F2['b'][i0:] = torch.rand_like(F2['b'][i0:])
B2, d2 = run(F2)
same = all(torch.equal(B1[kk], B2[kk]) for kk in ('Cp', 'V', 'OB', 'OBt', 'R', 'Lrand', 'qn', 'Lc', 'Lw'))
check('T3 write-time bases unchanged under future perturbation', same)
check('T3 write-time arms dE bitwise unchanged', all(torch.equal(d1[kd], d2[kd]) for kd in WT), str({kd: float((d1[kd] - d2[kd]).abs().max()) for kd in WT}))
check('T3 oracle arms do change (perturbation reaches the oracle)', all(not torch.allclose(d1[kd], d2[kd]) for kd in ('Xn', 'XQ')))
F3 = {kk: (vv.clone() if torch.is_tensor(vv) else vv) for kk, vv in F.items()}; F3['q'][i0 - 1] = F3['q'][i0 - 1] * 0 + 1
B3, d3 = run(F3)
check('T3 control: perturbing the CURRENT query (index n) changes V / CR (the test can see a change)', not torch.equal(d1['Vn'], d3['Vn']) and not torch.equal(d1['CR'], d3['CR']))

# ---------------- T4
Es = [torch.randn(Hh, 128, 128, dtype=torch.float64) * (1 + i) for i in range(3)]
Bs = [dict(X=B1['X'], R=B1['R'], V=B1['V'], OB=B1['OBt'], ES=H8.es_basis(Ei, 8)) for Ei in Es]
Tt = H8.mk_target(Es, Bs, 8); perm = torch.randperm(128)
errs = []
for Ei, bb in zip(Es, Bs):
    for nm, Bk in bb.items():
        dE, att = H5.matched_removal(Ei[None], Bk[None], Tt[None], perm); rem = (dE[0] ** 2).sum((-2, -1))
        errs.append(max(float((rem.sum() / Tt.sum() - 1).abs()) / 0.01, float((rem / Tt - 1).abs().max()) / 0.05))
    Dq = H8.cap_energy(L8.qera(Ei, B1['OB'], 8, 1e-6, True)[0], Tt); errs.append(float((((Dq ** 2).sum((-2, -1)) / Tt) - 1).clamp_min(0).max()))
check('T4 mk set: removed energy == shared target (pooled <= 1 %, per head <= 5 %: one-column granularity)', max(errs) < 1, f'max err / tol {max(errs):.3f}')
Us = dict(Lor=lor[j].double(), Lc=C['Lc'][j].double()[..., :4], Lw=C['Lw'][j].double()[..., :4], Lrand=B1['Lrand'])
Us['Lor'] = Us['Lor'][..., :4]
Tv = H8.mv_target(Es, [Us] * 3, 4); errs = []
for Ei in Es:
    for nm, Uk in Us.items():
        dE, att = L8.vmatched(Ei[None], Uk[None], Tv[None], perm); rem = (dE[0] ** 2).sum((-2, -1))
        errs.append(max(float((rem.sum() / Tv.sum() - 1).abs()) / 0.02, float((rem / Tv - 1).abs().max()) / 0.05))
        resid = dE[0] - L8.vproj(dE[0], Uk); errs.append(float(resid.abs().max() / dE[0].abs().max()) / 1e-5)
check('T4 mv set: value-side removal == shared target (pooled over the 4 toy heads 2 %, head 5 %: one-row granularity) and lies in span(U)', max(errs) < 1, f'max err / tol {max(errs):.3f}')

# ---------------- T5
Mt = torch.randn(4, 128, 4, dtype=torch.float64) * torch.tensor([1e-3, 1.0, 30.0, 0.0], dtype=torch.float64)
Mq = L8.q8(Mt); sc = (Mt.abs().amax(-2, keepdim=True) / 127).half().float()
check('T5 q8 error <= scale/2 per column (+fp16 scale rounding)', bool(((Mq - Mt).abs() <= sc / 2 * 1.001 + 1e-12 + (Mt.abs() * 2 ** -10)).all()), f'bytes/head {L8.sidecar_bytes(4)}')

# ---------------- T6
errs = []
for _ in range(50):
    A = torch.randn(3, 3, dtype=torch.float64); G = A @ A.T + 0.01 * torch.eye(3, dtype=torch.float64); b = torch.randn(3, dtype=torch.float64)
    w = L8.nnls_small(G[None], b[None])[0]
    x = torch.zeros(3, dtype=torch.float64); lr = 1 / float(torch.linalg.eigvalsh(G).max())
    for _ in range(20000): x = (x - lr * (G @ x - b)).clamp_min(0)
    f = lambda z: float(z @ G @ z - 2 * b @ z); errs.append(f(w) - f(x))
check('T6 NNLS exact <= projected gradient (all 50)', max(errs) < 1e-8, f'max {max(errs):.2e}')

# ---------------- T7
Gm = torch.randn(64, 32, dtype=torch.float64); E7 = torch.randn(32, 20, dtype=torch.float64); Bv = torch.linalg.qr(torch.randn(32, 8, dtype=torch.float64))[0]; D7 = Bv @ Bv.T @ E7
GE, GD = Gm @ E7, Gm @ D7; s = float(L8.vscale_opt((GE * GD).sum(), (GD * GD).sum()))
g = lambda x: float((GE ** 2).sum() - ((GE - x * GD) ** 2).sum())
a_ = float((GD ** 2).sum() / (GE ** 2).sum()); b_ = 1 - float(((GE - GD) ** 2).sum() / (GE ** 2).sum())
check('T7 s* maximises g and == (a+b)/(2a)', all(g(s) >= g(s + d) for d in (-0.1, -0.01, 0.01, 0.1)) and abs(s - (a_ + b_) / (2 * a_)) < 1e-12, f's* {s:.4f}')

# ---------------- T8
z = torch.randn(5, 128); c = torch.randn(5, 128)
par = L8.h3_corr('H3par', z, c); perp = L8.h3_corr('H3perp', z, c)
check('T8 par + perp == c, par parallel to z', torch.allclose(par + perp, c, atol=1e-6) and float((perp * z).sum(-1).abs().max()) < 1e-3)
check('T8 gamma arm', torch.allclose(L8.h3_corr('H3g', z, c, torch.full((5,), -0.1)), -0.1 * z))

print(f'{sum(x for _, x in ok)}/{len(ok)} passed')
sys.exit(0 if all(x for _, x in ok) else 1)
