"""E-0185 CPU unit tests for hook185 (no GPU): run in the container with env185.sh sourced and CUDA_VISIBLE_DEVICES= .
T1 quad phase == dithlib170.dither_quad;  T2 dec_O (2-bit) == d170._dec_codes (the oracle decode fixed in E-0184), other widths == the
engine98y._dec_torch formula;  T3 removal arms (equal energy, subspaces);  T4 linear superposition (o and state of S + D vs S, D through the
channel, incl. the FQ output form);  T5 causal read subspace;  T6 toy engine end to end through Hook.layer: F-to-end == exact-from-t0, V with
r = K == F, G (dinit) == perturbed state, probe read-visible statistic == direct computation;  T7 spec builders (if present)."""
import os, sys, math, torch
os.environ.setdefault('E170_DM', '1')
torch.manual_seed(0)
import hook185 as HK
K = V = 128
ok = []


def check(name, cond, info=''):
    ok.append((name, bool(cond))); print(('PASS ' if cond else 'FAIL ') + name, info, flush=True)


# ---------------- T1
import dithlib170 as D
key = D.keys(7, torch.tensor([5]), K, V, 'cpu')[0]; psi = D.psi32(key)
ts = [0, 1, 2, 3, 77, 1023, 4097, 16383, 20000, 65535, 70001]
ref = torch.stack([D.dither_quad(t, psi) for t in ts]); got = HK.quad_dither(torch.tensor(ts), psi)
check('T1 quad phase bitwise', torch.equal(ref, got), f'max {float((ref - got).abs().max())}')

# ---------------- T2
import packed98 as P, d170
assert d170.DM == 1


class FakeL:
    def __init__(s, bits):
        s.H = len(bits); s.bits = list(bits); s.heads = []; co = ao = 0
        for b in bits:
            if b == 2: nb, na = K * V * 2 // 8, K * V // 32 + V
            elif b < 16: nb, na = K * V * b // 8, K + V
            elif b == 16: nb, na = 0, K * V
            else: nb, na = 0, K * V * 2
            s.heads.append((b, co, ao, nb, na)); co += nb; ao += na
        s.NB, s.NA = co, ao


bits = [2, 3, 4, 6, 8, 16, 32, 2]; L = FakeL(bits); n = 3; j = 11
d = dict(codes=torch.zeros(n, L.NB, dtype=torch.uint8), aux=torch.zeros(n, L.NA, dtype=torch.float16))
for h, (b, co, ao, nb, na) in enumerate(L.heads):
    if b < 16:
        c = torch.randint(0, 2 ** b, (n, K, V)); d['codes'][:, co:co + nb] = P.pack_codes(c.reshape(n * K, V), b).reshape(n, -1)
        d['aux'][:, ao:ao + na] = (torch.rand(n, na) * 0.5 + 0.01).half()
    elif b == 16: d['aux'][:, ao:ao + na] = torch.randn(n, na).half()
    else: d['aux'][:, ao:ao + na] = torch.randn(n, K * V).contiguous().view(torch.float16)
ia = torch.arange(n); te = torch.tensor([5, 900, 16001])
out = HK.dec_O(L, d, ia, te, j)
for h, b in enumerate(bits):
    if b == 2:
        r_ = d170._dec_codes(L, d, ia, h, [int(t) for t in te], [0] * n, j)[0]
        check(f'T2 2-bit head {h} == d170._dec_codes (phase te)', torch.equal(out[:, h], r_), f'max {float((out[:, h] - r_).abs().max())}')
        r1 = d170._dec_codes(L, d, ia, h, [int(t) - 1 for t in te], [0] * n, j)[0]
        check(f'T2 2-bit head {h} differs from phase te-1 (phase matters)', not torch.equal(out[:, h], r1))
    elif b < 16:     # engine98y._dec_torch formula
        b_, co, ao, nb, na = L.heads[h]
        code = P.unpack_codes(d['codes'][ia, co:co + nb].reshape(n, K, -1), b).float(); z = code - (2 ** (b - 1) - 1)
        rr = d['aux'][ia, ao:ao + K].float().reshape(n, K, -1).repeat_interleave(V, -1); cc = d['aux'][ia, ao + K:ao + na].float()[:, None, :]
        check(f'T2 {b}-bit head {h} == _dec_torch formula', torch.equal(out[:, h], (rr * cc) * z))
check('T2 16/32-bit pass-through', torch.equal(out[:, 5], d['aux'][:, L.heads[5][2]:L.heads[5][2] + K * V].float().reshape(n, K, V)) and
      torch.equal(out[:, 6], d['aux'][:, L.heads[6][2]:L.heads[6][2] + 2 * K * V].contiguous().view(torch.float32).reshape(n, K, V)))

# ---------------- T3 matched-energy orthogonal-projection removal + oracle Omega
nH, r = 4, 8
E = torch.randn(2, nH, K, V)
Q = torch.randn(2, nH, 64, K); U = HK.subspace(Q, r)
check('T3 U orthonormal', torch.allclose(U.transpose(-1, -2) @ U, torch.eye(r).expand(2, nH, r, r), atol=1e-5))
g = torch.Generator().manual_seed(1); perm = torch.randperm(V, generator=g)
e2 = (E * E).sum((-2, -1)); target = e2 * (r / K)
bases = dict(V=U, O=HK.rand_basis(2, nH, K - r, g, 'cpu', exclude=U), R=HK.rand_basis(2, nH, K, g, 'cpu'))
check('T3 O basis orthogonal to U', float((U.transpose(-1, -2) @ bases['O']).abs().max()) < 1e-5)
for kind, B in bases.items():
    dE, att = HK.matched_removal(E, B, target, perm)
    Rm = E - dE; cross = float(((Rm * dE).sum((-2, -1)) / e2).abs().max())
    inside = float((B @ (B.transpose(-1, -2) @ dE) - dE).abs().max())
    benergy = ((B.transpose(-1, -2) @ E) ** 2).sum((-2, -1))
    ok_t = torch.where(benergy >= target, (att - target).abs() / target < 0.02, (att - benergy).abs() / benergy < 1e-4)
    check(f'T3 {kind}: removal is an orthogonal projection of E (remaining = e2 - removed)', cross < 1e-5 and torch.allclose((Rm * Rm).sum((-2, -1)), e2 - att, rtol=1e-4), f'cross {cross:.1e}')
    check(f'T3 {kind}: removal inside its basis span', inside < 1e-4, f'{inside:.1e}')
    check(f'T3 {kind}: removed energy == target (2 %) or the whole basis energy (shortfall)', bool(ok_t.all()), f"rel {float(((att - target) / target).abs().max()):.3e}, shortfall heads {int((benergy < target).sum())}")
dO, _ = HK.matched_removal(E, bases['O'], target, perm); check('T3 O removal invisible to U reads', float((U.transpose(-1, -2) @ dO).abs().max()) < 1e-4)
Ec = torch.zeros_like(E); Ec[..., :2, :] = E[..., :2, :]          # energy only in 2 K-rows: a rank-8 random basis cannot reach the target
Bc = torch.eye(K)[:, 2:10].expand(2, nH, K, 8)
dc_, ac_ = HK.matched_removal(Ec, Bc, (Ec * Ec).sum((-2, -1)) * 0.5, perm); check('T3 shortfall: basis without energy removes ~0', float(ac_.max()) < 1e-6)
# oracle Omega == brute force sum of g_s g_s^T with g_s = A_1 ... A_s q_s
Hs, nn_ = 6, 3
qf = torch.randn(Hs, nn_, K, dtype=torch.float64); kf = HK.l2n(torch.randn(Hs, nn_, K, dtype=torch.float64)); af = torch.rand(Hs, nn_, dtype=torch.float64); bf = torch.rand(Hs, nn_, dtype=torch.float64)
Om = HK.oracle_omega(qf, kf, af, bf)
bf_ = torch.zeros(nn_, K, K, dtype=torch.float64)
for s_ in range(Hs):
    gv = qf[s_].clone()
    for u in range(s_, -1, -1): gv = af[u][:, None] * (gv - bf[u][:, None] * kf[u] * (kf[u] * gv).sum(-1, keepdim=True))
    bf_ += gv[:, :, None] * gv[:, None, :]
check('T3 oracle Omega == brute force', torch.allclose(Om, bf_, atol=1e-10), f'{float((Om - bf_).abs().max()):.1e}')
Gm_ = HK.oracle_reads(qf, kf, af, bf).double(); Om2 = Gm_.transpose(-1, -2) @ Gm_
check('T3 oracle_reads (vector recursion, fp32) Gm^T Gm == brute-force Omega', torch.allclose(Om2, bf_, rtol=1e-4, atol=1e-5 * float(bf_.abs().max())), f'{float((Om2 - bf_).abs().max() / bf_.abs().max()):.1e}')
# GPU-path linear algebra (batched CholQR + subspace iteration) vs exact
Yt = torch.randn(6, K, 40, dtype=torch.float64); Qt = HK.cholqr(Yt)
check('T3 cholqr orthonormal + same span', torch.allclose(Qt.transpose(-1, -2) @ Qt, torch.eye(40, dtype=torch.float64).expand(6, 40, 40), atol=1e-10)
      and torch.allclose(Qt @ (Qt.transpose(-1, -2) @ Yt), Yt, atol=1e-8))
Gd = torch.randn(6, 64, K, dtype=torch.float64) * torch.logspace(0, -4, 64, dtype=torch.float64)[None, :, None]; Md = Gd.transpose(-1, -2) @ Gd
Ue = torch.linalg.eigh(Md)[1].flip(-1)[..., :8]; Ui = HK.top_eig_sub(Md, 8).double()
check('T3 top_eig_sub == exact top-8 eigenspace (projector)', float((Ui @ Ui.transpose(-1, -2) - Ue @ Ue.transpose(-1, -2)).abs().max()) < 1e-3, f'{float((Ui @ Ui.transpose(-1, -2) - Ue @ Ue.transpose(-1, -2)).abs().max()):.1e}')
Rb = HK.rand_basis(2, 3, 120, torch.Generator().manual_seed(1), 'cpu', exclude=HK.rand_basis(2, 3, 8, torch.Generator().manual_seed(2), 'cpu'))
check('T3 rand_basis (CholQR) orthonormal', torch.allclose(Rb.transpose(-1, -2) @ Rb, torch.eye(120).expand(2, 3, 120, 120), atol=1e-5))

# ---------------- T4 linear superposition (fp64)
def gdn(S, q, k, v, a, be, fq=False):
    st = a[..., None, None] * S
    kv = torch.einsum('nhk,nhkv->nhv', k, st); delta = (v - kv) * be[..., None]
    st = st + k[..., :, None] * delta[..., None, :]
    if fq:
        o = a[..., None] * torch.einsum('nhk,nhkv->nhv', q, S) + delta * (k * q).sum(-1, keepdim=True)
    else:
        o = torch.einsum('nhk,nhkv->nhv', q, st)
    return st, o


n4 = 2; S = torch.randn(n4, nH, K, V, dtype=torch.float64); Dd = torch.randn_like(S) * 0.1
q = HK.l2n(torch.randn(n4, nH, K, dtype=torch.float64)) * K ** -0.5; k = HK.l2n(torch.randn(n4, nH, K, dtype=torch.float64))
v = torch.randn(n4, nH, V, dtype=torch.float64); a = torch.rand(n4, nH, dtype=torch.float64) * 0.5 + 0.5; be = torch.rand(n4, nH, dtype=torch.float64)
for fq in (False, True):
    s1, o1 = gdn(S + Dd, q, k, v, a, be, fq); s0, o0 = gdn(S, q, k, v, a, be, fq)
    AD = HK.apply_A(Dd, k, a, be)
    check(f'T4 state(S+D) - state(S) == A D (fq={fq})', torch.allclose(s1 - s0, AD, atol=1e-10))
    check(f'T4 o(S+D) - o(S) == (A D)^T q (fq={fq})', torch.allclose(o1 - o0, HK.read_out(AD, q), atol=1e-10))
    check(f'T4 == E^T r with r = A q (fq={fq})', torch.allclose(o1 - o0, torch.einsum('nhk,nhkv->nhv', HK.read_vec(q, k, a, be), Dd), atol=1e-10))

# ---------------- T5 causal subspace: spans exactly the queries in the ring when rank >= queries
Qs = torch.zeros(1, 2, 64, K); Qs[:, :, -8:] = torch.randn(1, 2, 8, K)
U8 = HK.subspace(Qs, 8); qq = Qs[:, :, -1]
check('T5 last query inside U (rank = #queries)', torch.allclose((U8 @ (U8.transpose(-1, -2) @ qq[..., None]))[..., 0], qq, atol=1e-5))

# ---------------- T6 toy engine through Hook.layer (fp16 'codec' on 16-bit heads, no PW queue): channel algebra end to end
Hh, Hk = 4, 2; REP = Hh // Hk; m = 10; NL = 1
Lt = FakeL([16] * Hh); dev = 'cpu'
dt = dict(codes=torch.zeros(m, 0, dtype=torch.uint8), aux=torch.zeros(m, Lt.NA, dtype=torch.float16), mode=torch.ones(m, dtype=torch.int32))
S0 = torch.randn(Hh, K, V) * 0.3
for rr_ in range(m): dt['aux'][rr_] = S0.half().reshape(-1)
SS = torch.zeros(m, Hh, K, V)   # engine scratch layout [MF, H, K, V]
hk = HK.Hook(NL=NL, H=Hh, Hk=Hk, dev=dev, seed=3)
t0, T = 20, 60
# rows: 0 deployed (probe), 1 F to end, 2 X oracle to end (futures from pass 1), 3 V window 16, 4 G (dinit) channel, 5 perturbed state
HK.HOR = 8; HK.SW = 4; HK.PSUB = 1
import numpy as np
inputs = []                     # pass 1: record row 0's reads (q, k, a, beta) -> future file for the X arm
hk0 = HK.Hook(NL=NL, H=Hh, Hk=Hk, dev=dev, seed=3); hk0.add_record(0, 10); hk0.finalize(m); hk0._L = {0: Lt}
gq0 = torch.Generator().manual_seed(5)
dt0 = dict(codes=torch.zeros(m, 0, dtype=torch.uint8), aux=torch.zeros(m, Lt.NA, dtype=torch.float16), mode=torch.ones(m, dtype=torch.int32))
for rr_ in range(m): dt0['aux'][rr_] = S0.half().reshape(-1)
SS0 = torch.zeros(m, Hh, K, V)
def toy_inputs(gq):
    qc = torch.randn(m * Hk, K, generator=gq); kc = torch.randn(m * Hk, K, generator=gq); vc = torch.randn(m * Hh, V, generator=gq)
    gc = -torch.rand(m * Hh, generator=gq) * 0.2; bc = torch.rand(m * Hh, generator=gq)
    qc = qc.view(m, Hk, K)[:1].expand(m, Hk, K).reshape(m * Hk, K).contiguous(); kc = kc.view(m, Hk, K)[:1].expand(m, Hk, K).reshape(m * Hk, K).contiguous()
    vc = vc.view(m, Hh, V)[:1].expand(m, Hh, V).reshape(m * Hh, V).contiguous(); gc = gc.view(m, Hh)[:1].expand(m, Hh).reshape(-1).contiguous(); bc = bc.view(m, Hh)[:1].expand(m, Hh).reshape(-1).contiguous()
    return qc, kc, vc, gc, bc
for t in range(T + 10):
    qc, kc, vc, gc, bc = toy_inputs(gq0); o = torch.zeros(m * Hh, V)
    def run0():
        q_ = HK.l2n(qc.view(m, Hk, K).float()).repeat_interleave(REP, 1) * K ** -0.5; k_ = HK.l2n(kc.view(m, Hk, K).float()).repeat_interleave(REP, 1)
        st, o_ = gdn(dt0['aux'].float().reshape(m, Hh, K, V), q_, k_, vc.view(m, Hh, V), gc.view(m, Hh).exp(), bc.view(m, Hh))
        o.view(m, Hh, V)[:] = o_; SS0[:] = st; dt0['aux'][:] = st.half().reshape(m, -1)
    hk0.live = set(range(m)); hk0.n = {r_: t for r_ in range(m)}
    hk0.layer(0, qc, kc, gc, bc, o, dt0, SS0, True, m, run0, torch.zeros(m, dtype=torch.long)); hk0.step_no += 1
ra = hk0.record_arrays(0); check('T6 record arrays cover n0 .. n0+T-1', ra['n0'] == 10 and ra['q'].shape == (T, 1, Hk, K))
np.savez(f'{os.environ.get("TMPD", "/tmp")}/fut185_test.npz', **ra)
hk = HK.Hook(NL=NL, H=Hh, Hk=Hk, dev=dev, seed=3)
hk.add_arm(1, dict(kind='F', layers=[0], t0=t0, nw=10 ** 9))
hk.add_arm(2, dict(kind='X', layers=[0], t0=t0, nw=16, fut=f'{os.environ.get("TMPD", "/tmp")}/fut185_test.npz'))
hk.add_arm(3, dict(kind='V', layers=[0], t0=t0, nw=16))
hk.add_arm(4, dict(kind='G', layers=[0], t0=10 ** 9, nw=0))
FUT = f'{os.environ.get("TMPD", "/tmp")}/fut185_test.npz'
hk.add_arm(6, dict(kind='X', layers=[0], t0=t0, nw=16, fut=FUT, common=True))      # common attainable target (review v2)
hk.add_arm(7, dict(kind='R', layers=[0], t0=t0, nw=16, fut=FUT, common=True))
hk.add_arm(8, dict(kind='Z', layers=[0], t0=t0, nw=30, fold=True))                 # in-codec fold path, zero correction
hk.add_arm(9, dict(kind='F', layers=[0], t0=t0, nw=30, fold=True))                 # in-codec full error feedback
def toy_reenc(j, L, d, ro, Xp, te): d['aux'][ro] = Xp.half().reshape(ro.numel(), -1)
hk.reenc = toy_reenc
def toy_cgain(j, L, X, te):
    dl = 0.01 * torch.randn(X.shape); return {'0.01': ((X + dl).half().float() - X.half().float()).pow(2).sum((-2, -1)).sqrt() / dl.pow(2).sum((-2, -1)).sqrt()}
hk.cgain = toy_cgain
hk.wq = 32; hk.add_probe(0); hk.finalize(m); hk._L = {0: Lt}
GS_ = torch.randn(1, 2, T, NL, Hh, V) * 0.1; hk.G = GS_; hk.Gn0 = 0
gq = torch.Generator().manual_seed(5)
Sref = None; outs = {r_: [] for r_ in range(m)}; refo = []; exp_vis = []; Eprev = [None]; Elist = []
for t in range(T):
    qc, kc, vc, gc, bc = toy_inputs(gq); inputs.append((qc, kc, vc, gc, bc))
    o = torch.zeros(m * Hh, V, dtype=torch.float32)
    if t == t0:     # G row 4 and perturbed row 5 (same tensor)
        hk.init_D(4, {0: 0.05 * HK.gauss_D(77, 0, Hh, dt['aux'][4].float().reshape(Hh, K, V))})
        dt['aux'][5] = (dt['aux'][5].float().reshape(Hh, K, V) + 0.05 * HK.gauss_D(77, 0, Hh, dt['aux'][5].float().reshape(Hh, K, V))).half().reshape(-1)
        Sref = dt['aux'][1].float().reshape(Hh, K, V).double()      # exact-from-t0 reference starts from the codec state at t0
        Sref5 = dt['aux'][5].float().reshape(Hh, K, V).double()

    def run():
        q_ = HK.l2n(qc.view(m, Hk, K).float()).repeat_interleave(REP, 1) * K ** -0.5; k_ = HK.l2n(kc.view(m, Hk, K).float()).repeat_interleave(REP, 1)
        a_ = gc.view(m, Hh).exp(); b_ = bc.view(m, Hh)
        x = dt['aux'].float().reshape(m, Hh, K, V)
        st, o_ = gdn(x, q_, k_, vc.view(m, Hh, V), a_, b_)
        o.view(m, Hh, V)[:] = o_
        SS[:] = st; dt['aux'][:] = st.half().reshape(m, -1)
        rv = HK.read_vec(q_[:1], k_[:1], a_[:1], b_[:1])
        exp_vis.append(None if Eprev[0] is None else (torch.einsum('nhk,nhkv->nhv', rv, Eprev[0]) ** 2).sum(-1)[0])
        Eprev[0] = (st.half().float() - st)[:1]; Elist.append(Eprev[0][0].clone())
    hk.live = set(range(m)); hk.n = {r_: t for r_ in range(m)}
    hk.layer(0, qc, kc, gc, bc, o, dt, SS, True, m, run, torch.zeros(m, dtype=torch.long)); hk.step_no += 1
    for r_ in range(m): outs[r_].append(o.view(m, Hh, V)[r_].clone())
    if Sref is not None:
        q_ = HK.l2n(qc.view(m, Hk, K)[:1].double()).repeat_interleave(REP, 1) * K ** -0.5; k_ = HK.l2n(kc.view(m, Hk, K)[:1].double()).repeat_interleave(REP, 1)
        a_ = gc.view(m, Hh)[:1].double().exp(); b_ = bc.view(m, Hh)[:1].double()
        if t > t0 or True:
            Sref_n, oref = gdn(Sref[None], q_, k_, vc.view(m, Hh, V)[:1].double(), a_, b_); Sref = Sref_n[0]; refo.append(oref[0])
A6, A7 = hk.astats[6], hk.astats[7]
check('T6 common target: X and R rows remove the same energy (identical residuals), <= r/K e2, rem == target',
      abs(A6['target'] / A7['target'] - 1) < 1e-4 and A6['target'] <= A6['e2'] * 8 / K * (1 + 1e-6) and abs(A6['rem'] / A6['target'] - 1) < 0.02 and abs(A7['rem'] / A7['target'] - 1) < 0.02,
      f"target X {A6['target']:.4e} R {A7['target']:.4e} rho*e2 {A6['e2'] * 8 / K:.4e} rem/target {A6['rem'] / A6['target']:.4f} {A7['rem'] / A7['target']:.4f}")
check('T6 manipulation check: X removes a larger share of the future-read energy than R', A6['read_rem'] / A6['read_e'] > 2 * A7['read_rem'] / A7['read_e'],
      f"X {A6['read_rem'] / A6['read_e']:.4f} R {A7['read_rem'] / A7['read_e']:.4f}")
o_Z = torch.stack(outs[8]); check('T6 fold Z (re-encode, zero correction) == deployed bitwise', torch.equal(o_Z, torch.stack(outs[0])) and hk.astats[8]['reenc_differ'] == 0, f"bytes differ {hk.astats[8].get('reenc_differ')}")
o_dep = torch.stack(outs[0][t0:]); o_F = torch.stack(outs[1][t0:]); o_ref = torch.stack(refo).float()
eF = float((o_F - o_ref).abs().max()); eD = float((o_dep - o_ref).abs().max())
o_FB = torch.stack(outs[9][t0 + 5:t0 + 30]); o_rf = o_ref[5:30]; o_dp = torch.stack(outs[0][t0 + 5:t0 + 30])
eFB, eDP = float((o_FB - o_rf).pow(2).mean().sqrt()), float((o_dp - o_rf).pow(2).mean().sqrt())
check('T6 fold F (error feedback, re-quantised) tracks exact-from-t0 better than deployed', eFB < 0.7 * eDP and torch.equal(torch.stack(outs[9][:t0 + 1]), torch.stack(outs[0][:t0 + 1])), f'rms FB {eFB:.2e} deployed {eDP:.2e}')
check('T6 F to end == exact from t0 (channel algebra, fp32)', eF < 2e-4 and eD > 20 * eF, f'F {eF:.2e} deployed {eD:.2e}')
o_W = torch.stack(outs[3]); check('T6 V window rows equal deployed before t0', torch.equal(o_W[:t0], torch.stack(outs[0][:t0])))
eG = float((torch.stack(outs[4][t0:]) - torch.stack(outs[5][t0:])).abs().max()); eG0 = float((torch.stack(outs[4][t0:]) - o_dep).abs().max())
check('T6 G (dinit channel) == perturbed state', eG < 0.05 * eG0, f'{eG:.2e} vs effect {eG0:.2e}')
for rr_ in (2, 3):
    A_ = hk.astats[rr_]; check(f'T6 arm {rr_} removed energy == attainable min(r/K e2, basis energy), target == r/K e2', A_['writes'] == 16 and abs(A_['rem'] / A_['avail'] - 1) < 0.02 and abs(A_['target'] / A_['e2'] - 8 / K) < 1e-3, f"rem/attainable {A_['rem'] / A_['avail']:.4f}, rem/target {A_['rem'] / A_['target']:.4f}, shortfall heads {A_['shortfall_heads']}")
# oracle basis of the X arm == top-8 eigenvectors of the brute-force Omega from the actual future reads (write n = t0)
nX = t0; Om_b = torch.zeros(Hh, K, K, dtype=torch.float64)
for s_ in range(1, HK.HOR + 1):
    gv = None
    qc_, kc_, vc_, gc_, bc_ = inputs[nX + s_]
    qv_ = HK.l2n(qc_.view(m, Hk, K)[0].double()).repeat_interleave(REP, 0) * K ** -0.5
    gv = qv_
    for u in range(nX + s_, nX, -1):
        qcu, kcu, vcu, gcu, bcu = inputs[u]
        ku = HK.l2n(kcu.view(m, Hk, K)[0].double()).repeat_interleave(REP, 0); au = gcu.view(m, Hh)[0].double().exp(); bu = bcu.view(m, Hh)[0].double()
        gv = au[:, None] * (gv - bu[:, None] * ku * (ku * gv).sum(-1, keepdim=True))
    Om_b += gv[:, :, None] * gv[:, None, :]
hk.n = {r_: nX for r_ in range(m)}
Ux = hk._omega([2], 0, hk.n)[0]; evb, Ub = torch.linalg.eigh(Om_b); Ub = Ub.flip(-1)[..., :8].float()
check('T6 X oracle subspace == brute-force top-8 eigenspace (from recorded futures)', float((Ux @ Ux.transpose(-1, -2) - Ub @ Ub.transpose(-1, -2)).abs().max()) < 1e-3)
Bh_, _ = hk._hist_bases([FUT], 0, nX, torch.Generator().manual_seed(9)); Uxg = Bh_['X'][0].double(); Uwg = Bh_['Xw'][0].double()
check('T6 GPU-path oracle X == exact top-8 eigenspace', float((Uxg @ Uxg.transpose(-1, -2) - Ub.double() @ Ub.double().transpose(-1, -2)).abs().max()) < 1e-2,
      f'{float((Uxg @ Uxg.transpose(-1, -2) - Ub.double() @ Ub.double().transpose(-1, -2)).abs().max()):.1e}')
rwg = float(torch.diagonal(Uwg.transpose(-1, -2) @ Om_b @ Uwg, dim1=-2, dim2=-1).sum(-1).max() / evb[..., -1].min())
check('T6 GPU-path Xw (null space of the reads) unread', rwg < 1e-4, f'{rwg:.1e}')
Uw = hk._omega([2], 0, hk.n, low=True)[0].double(); rw = float(torch.diagonal(Uw.transpose(-1, -2) @ Om_b @ Uw, dim1=-2, dim2=-1).sum(-1).max() / evb[..., -1].min())
check('T6 Xw basis is (numerically) unread by the recorded futures', rw < 1e-4, f'{rw:.1e}')
# probe oracle slot == brute force: sum over HOR reads of ||(A..A E_n)^T q_s||^2 and the G-weighted version
sl0 = hk.orec[0][0]; n0_ = sl0['n']; En = Elist[n0_]
Pb = En.clone().double(); orc = torch.zeros(Hh, dtype=torch.float64); orw = torch.zeros(Hh, dtype=torch.float64)
for s_ in range(1, HK.HOR + 1):
    qcu, kcu, vcu, gcu, bcu = inputs[n0_ + s_]
    ku = HK.l2n(kcu.view(m, Hk, K)[0].float()).repeat_interleave(REP, 0).double(); qu = (HK.l2n(qcu.view(m, Hk, K)[0].float()) * K ** -0.5).repeat_interleave(REP, 0).double()
    au = gcu.view(m, Hh)[0].float().exp().double(); bu = bcu.view(m, Hh)[0].double()
    Pb = HK.apply_A(Pb[None], ku[None], au[None], bu[None])[0]; c = torch.einsum('hk,hkv->hv', qu, Pb)
    orc += (c * c).sum(-1); orw += ((GS_[0, :, n0_ + s_, 0].double() * c[None]).sum(-1) ** 2).mean(0)
check('T6 probe oracle slot == brute force', torch.allclose(sl0['oracle'][0].double(), orc, rtol=1e-3), f"{float(((sl0['oracle'][0].double() - orc) / orc).abs().max()):.1e}")
check('T6 probe Fisher-weighted oracle == brute force', torch.allclose(sl0['oraclew'][0].double(), orw, rtol=1e-3), f"{float(((sl0['oraclew'][0].double() - orw) / orw).abs().max()):.1e}")
check('T6 probe codec gain recorded per slot (toy fp16 codec: ~1)', 'cg0.01' in sl0 and 0.8 < float(sl0['cg0.01'].mean()) < 1.2, f"{float(sl0['cg0.01'].mean()):.3f}")
check('T6 probe series recorded', len(hk.ser[0]) == T and hk.ser[0][-1].shape == (len(HK.SER_KEYS), 1, Hh))
# probe: vis2 at step t = ||E_{t-1}^T r_t||^2 with E = fp16(st) - st of row 0 -> recompute on the fly is hard after the fact; check internal consistency
last = hk.ser[0][-1].float(); kx = {kk: i for i, kk in enumerate(HK.SER_KEYS)}
got_vis = torch.stack([hk.ser[0][t][kx['vis2'], 0].float() for t in range(34, T)]); want = torch.stack([exp_vis[t] for t in range(34, T)]).float()
check('T6 probe vis2 == ||E_t^T r_{t+1}||^2 recomputed (fp16 storage)', torch.allclose(got_vis, want, rtol=2e-2, atol=1e-12), f'{float(((got_vis - want).abs() / want.abs().clamp_min(1e-30)).max()):.2e}')
check('T6 probe has=0 before the ring is full', bool((hk.ser[0][5][kx['has']] == 0).all()) and bool((hk.ser[0][-1][kx['has']] == 1).all()))
check('T6 probe vis2 <= e2 * r2 (Cauchy-Schwarz)', bool((last[kx['vis2']] <= last[kx['e2']] * last[kx['r2']] * 1.01 + 1e-12).all()))
check('T6 probe full-rank capture of r == 1 at rank 32? (r in K=128: rcap32 <= 1)', bool((last[kx['rcap32']] <= 1.001).all()))
# ---------------- T7 oracle circularity test (consult 1221-2330): half-masked oracle bases XA / XB
HK.HOR = 64                                                             # T6 set HOR = 8; the deployed horizon is 64
def _t7(seed_pert=None):
    h7 = HK.Hook(NL=1, H=4, Hk=2, dev=dev, seed=7); h7.need_half = True; h7.wq = 8
    g7 = torch.Generator().manual_seed(11); Tn = HK.HOR + 20
    F = dict(n0=0, q=HK.l2n(torch.randn(Tn, 1, 2, K, generator=g7)) * K ** -0.5, k=HK.l2n(torch.randn(Tn, 1, 2, K, generator=g7)),
             a=torch.rand(Tn, 1, 4, generator=g7) * 0.2 + 0.8, b=torch.rand(Tn, 1, 4, generator=g7))
    if seed_pert is not None:   # perturb only the queries at half-B positions of the reads of write n = 9
        p = torch.arange(Tn); mB = ((p // 2) % 2 == 1) & (p >= 10)
        F['q'][mB] = HK.l2n(torch.randn(int(mB.sum()), 1, 2, K, generator=torch.Generator().manual_seed(seed_pert))) * K ** -0.5
    h7.fut = {'f': {k_: (v.to(dev) if torch.is_tensor(v) else v) for k_, v in F.items()}}
    gg = torch.Generator(device=dev); gg.manual_seed(1)
    Bh, _ = h7._hist_bases(['f'], 0, 9, gg); return Bh
B7 = _t7(); Gm7 = B7['Gm'][0].double()                                   # [H, HOR, K], reads at positions 10 .. 10 + HOR - 1
pA = ((9 + 1 + torch.arange(HK.HOR, device=dev)) // 2) % 2 == 0
OmA = Gm7[:, pA].transpose(-1, -2) @ Gm7[:, pA]; UA = torch.linalg.eigh(OmA)[1].flip(-1)[..., :8]
XA = B7['XA'][0].double(); dA = float((XA @ XA.transpose(-1, -2) - UA @ UA.transpose(-1, -2)).abs().max())
check('T7 XA == exact top-8 of Omega over half-A reads only', dA < 1e-3, f'{dA:.1e}')
check('T7 mask halves are alternating pairs of absolute positions, equal size', int(pA.sum()) == HK.HOR // 2 and bool(pA[0::4].eq(pA[0]).all()) and bool(pA[0] == pA[1]) and bool(pA[1] != pA[2]))
B7p = _t7(seed_pert=99); XAp = B7p['XA'][0].double(); XBp = B7p['XB'][0].double(); XB = B7['XB'][0].double()
dP = float((XAp @ XAp.transpose(-1, -2) - XA @ XA.transpose(-1, -2)).abs().max()); dB = float((XBp @ XBp.transpose(-1, -2) - XB @ XB.transpose(-1, -2)).abs().max())
check('T7 XA unchanged when only half-B queries change (no scored query enters the basis); XB changes', dP < 1e-3 and dB > 1e-2, f'XA {dP:.1e} XB {dB:.1e}')
print(f'{sum(c for _, c in ok)}/{len(ok)} passed', flush=True)
sys.exit(0 if all(c for _, c in ok) else 1)
