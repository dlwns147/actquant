"""loss3b.py REC n: step 3 pre-check with the codec's own step. Closed-loop replay of the deployed write (quad + RSR) on recorded inputs, n heads per width of each plan; the lost update predicted WITHOUT running the
rounding of the state: old value taken to sit on the grid, so a change d passes as s round(d / s), s = the codec's step for that row. Predicted error regressed on (old, decay change, entering write) like the measured one.
gauss: the same from two numbers per write only, rms change and rms step"""
import sys, os, numpy as np, torch
rec, n = sys.argv[1], int(sys.argv[2]); sys.argv = ['x']; A = '/SSD/actquant_rloop/'; W = A + 'work/rloop/experiments/'; sys.path[:0] = [W + 'E-0191/code', W + 'E-0190/code', W + 'E-0190/codeq']; torch.set_num_threads(8); torch.set_grad_enabled(False)
import types, mkcmp, replay190 as R9, replay187 as RP, replay187d as RD
C = types.SimpleNamespace(CPU=torch.device('cpu'), erase=lambda M0, k, g, be: g[:, None, None] * (M0 - be[:, None, None] * k[:, :, None] * torch.einsum('nk,nkv->nv', k, M0)[:, None]))
def _gram(*L): F = torch.stack([x.flatten(1) for x in L], 1).double(); return F @ F.transpose(1, 2)
C.gram = _gram      # both as in cmp191.py (importing it starts its driver)
J = torch.arange(-60, 60) + .5
def L(x): return 1 - (torch.exp(-(J[None] * x[:, None]) ** 2 / 2).sum(1) * x / (2 * np.pi) ** .5)
R = torch.load(rec, map_location='cpu', weights_only=False, mmap=True); Hk, H = R['Hk'], R['H']; hs, bw, pn = [], [], []; rng = np.random.default_rng(0)
for p, f in dict(W5S='E-0190/plans/W5S.pt', HX1017='E-0183/plans/HX1017.pt', DB7='E-0189/plans/DB7.pt').items():
    P = torch.load(A + f, map_location='cpu', weights_only=False)['plan']; w = np.array([[int(x) for x in P[k][0]] for k in sorted(P)])
    for b in (2, 3, 4):
        c = np.argwhere(w == b); c = c[rng.permutation(len(c))[:n]]; hs += [tuple(map(int, x)) for x in c]; bw += [b] * len(c); pn += [p] * len(c)
nh = len(hs); bits = torch.tensor(bw); UT = torch.tensor(np.load(A + 'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]); U = torch.stack([UT[j, h, :, :8] for j, h in hs]); I = RP.prep(R['inputs'], hs, Hk, H, C.CPU, R['layers'][0]['l2']); w = torch.stack([R['layers'][j]['w'][h] for j, h in hs]); cod = RD.CodecD(C.CPU); psi = cod.psi(hs, C.CPU)
deq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; g_ = lambda k: torch.stack([R['init'][j][k][:, x] for j, x in hs]); O = torch.stack([R['init'][j]['O0'][x] for j, x in hs]).float(); P = deq(g_('qp'), g_('qps')); Q = deq(g_('qv'), g_('qvs')); T0 = R['init'][0]['TT0']
G = torch.zeros(nh, 4, 4, dtype=torch.float64); Gp = G.clone(); num = torch.zeros(nh, dtype=torch.float64); den = num.clone(); xs = []
for i in range(min(R['T'], int(os.environ.get('NT', 10**9)))):
    q, k, v, g, be = (I[z][i] for z in ('q', 'k', 'v', 'a', 'b')); bk = be[:, None] * k; Rv = RP.fp8_rows(g[:, None, None] * (P - bk[:, None] * (k[:, None] * P).sum(-1, keepdim=True))); Ad = C.erase(O, k, g, be); T = Ad + Rv[:, 0, :, None] * Q[:, 0, None]; t = torch.full((nh,), T0 + i)
    dec, z0, rf, c = cod.q(T, bits, w, t, psi); ph = RP.quad(t, psi) * (bits == 2)[:, None, None]; qm, u = RD.levels(bits); sp = rf * c; e0 = dec - T; za = z0 + u * torch.where((e0 < 0) == (sp > 0), 1., -1.); ok = (za.abs() <= qm) & (sp != 0) & (e0 != 0); alt = torch.where((bits == 2)[:, None, None], cod.D.dec_mode(1, sp, za, ph), sp * za); On = torch.where(R9.rsr(e0, alt - T, ok, U, torch.full((nh,), 32.)), alt, dec)
    if i >= 16:
        s = (u * sp).abs().expand_as(T).clamp_min(1e-30); d = T - O; G += C.gram(O, Ad - O, T - Ad, On - T); Gp += C.gram(O, Ad - O, T - Ad, s * torch.round(d / s) - d); r = d.pow(2).mean((1, 2)); x = (s.pow(2).mean((1, 2)) / r.clamp_min(1e-30)).sqrt(); xs.append(x); num += (L(x.clamp(.05, 60)) * r).double(); den += r.double()
    P = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Q = torch.cat([Q[:, 1:], RP.fp8_rows(v)[:, None]], 1); O = On
m, o1 = mkcmp.fit(G.numpy()); p_, o2 = mkcmp.fit(Gp.numpy()); ga = -(num / den).numpy(); x = torch.stack(xs).median(0).values.numpy(); np.savez(W + 'E-0192/loss3b_' + os.path.basename(rec).split('rec_')[-1][:5] + '.npz', G=G.numpy(), Gp=Gp.numpy(), ga=ga, x=x, hs=np.array(hs), bits=np.array(bw), plan=np.array(pn)); rk = lambda v: np.argsort(np.argsort(v)); cr = lambda a, b: round(float(np.corrcoef(rk(a), rk(b))[0, 1]), 2)
print(os.path.basename(rec), 'writes', R['T'])
for p in ('W5S', 'HX1017', 'DB7'):
    for b in (2, 3, 4):
        i = (np.array(pn) == p) & (np.array(bw) == b) & o1 & o2; print(p, b, 'bit n', int(i.sum()), 'step / rms change', np.percentile(x[i], (10, 50, 90)).round(1), *[f'| {nm} measured {np.median(m[i, k]).round(3)} predicted {np.median(p_[i, k]).round(3)} med |err| {np.median(abs(m[i, k] - p_[i, k])).round(3)} rank r {cr(m[i, k], p_[i, k])}' for k, nm in ((1, 'b'), (2, 'c'))], '| gauss', np.median(ga[i]).round(3), 'a', np.median(m[i, 0]).round(4), 'pred', np.median(p_[i, 0]).round(4))
