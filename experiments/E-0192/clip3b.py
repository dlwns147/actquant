"""clip3b.py REC n (from loss3b.py): 2-bit heads, where the loss of old content sits. loss3b.py REC n: step 3 pre-check with the codec's own step. Closed-loop replay of the deployed write (quad + RSR) on recorded inputs, n heads per width of each plan; the lost update predicted WITHOUT running the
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
    for b in (2,):
        c = np.argwhere(w == b); c = c[rng.permutation(len(c))[:n]]; hs += [tuple(map(int, x)) for x in c]; bw += [b] * len(c); pn += [p] * len(c)
nh = len(hs); bits = torch.tensor(bw); UT = torch.tensor(np.load(A + 'E-0190/out/basis_all/rsr_table_all.npz')['UT'][0]); U = torch.stack([UT[j, h, :, :8] for j, h in hs]); I = RP.prep(R['inputs'], hs, Hk, H, C.CPU, R['layers'][0]['l2']); w = torch.stack([R['layers'][j]['w'][h] for j, h in hs]); cod = RD.CodecD(C.CPU); psi = cod.psi(hs, C.CPU)
deq = lambda c, s: c.view(torch.float8_e4m3fn).float() * s[..., None]; g_ = lambda k: torch.stack([R['init'][j][k][:, x] for j, x in hs]); O = torch.stack([R['init'][j]['O0'][x] for j, x in hs]).float(); P = deq(g_('qp'), g_('qps')); Q = deq(g_('qv'), g_('qvs')); T0 = R['init'][0]['TT0']
G = torch.zeros(nh, 4, 4, dtype=torch.float64); Gp = G.clone(); Zd = torch.zeros(nh, 3, 2, dtype=torch.float64); Ne = torch.zeros(nh, 3, dtype=torch.float64); TT = torch.zeros(nh, dtype=torch.float64); sc = []; num = torch.zeros(nh, dtype=torch.float64); den = num.clone(); xs = []
for i in range(min(R['T'], int(os.environ.get('NT', 10**9)))):
    q, k, v, g, be = (I[z][i] for z in ('q', 'k', 'v', 'a', 'b')); bk = be[:, None] * k; Rv = RP.fp8_rows(g[:, None, None] * (P - bk[:, None] * (k[:, None] * P).sum(-1, keepdim=True))); Ad = C.erase(O, k, g, be); T = Ad + Rv[:, 0, :, None] * Q[:, 0, None]; t = torch.full((nh,), T0 + i)
    dec, z0, rf, c = cod.q(T, bits, w, t, psi); ph = RP.quad(t, psi) * (bits == 2)[:, None, None]; qm, u = RD.levels(bits); sp = rf * c; e0 = dec - T; za = z0 + u * torch.where((e0 < 0) == (sp > 0), 1., -1.); ok = (za.abs() <= qm) & (sp != 0) & (e0 != 0); alt = torch.where((bits == 2)[:, None, None], cod.D.dec_mode(1, sp, za, ph), sp * za); On = torch.where(R9.rsr(e0, alt - T, ok, U, torch.full((nh,), 32.)), alt, dec)
    if i >= 16:
        y = (T / sp).abs(); Zs = (y < 2, (y >= 2) & (y <= 3), y > 3); TT += T.pow(2).sum((1, 2)).double(); G += C.gram(O, Ad - O, T - Ad, On - T); sc.append((sp.abs().pow(2).mean((1, 2)) / T.pow(2).mean((1, 2))).sqrt())
        for n_, z_ in enumerate(Zs): Ne[:, n_] += z_.double().mean((1, 2)); Zd[:, n_, 0] += ((dec - T) * T * z_).sum((1, 2)).double(); Zd[:, n_, 1] += ((On - T) * T * z_).sum((1, 2)).double()
    P = torch.cat([Rv[:, 1:], RP.fp8_rows(bk)[:, None]], 1); Q = torch.cat([Q[:, 1:], RP.fp8_rows(v)[:, None]], 1); O = On
m, o1 = mkcmp.fit(G.numpy()); Z = (Zd / TT[:, None, None]).numpy(); Ne = Ne.numpy() / (R['T'] - 16); print(os.path.basename(rec))
for p in ('W5S', 'HX1017', 'DB7'):
    i = (np.array(pn) == p) & o1; print(p, 'n', int(i.sum()), 'a', np.median(m[i, 0]).round(4), '| <e,T>/|T|^2 by |T/s| <2, 2-3, >3: codec', Z[i, :, 0].mean(0).round(4), 'after RSR', Z[i, :, 1].mean(0).round(4), 'sum', Z[i, :, 1].sum(1).mean().round(4), '| share of |y|>2', (Z[i, 1:, 1].sum() / Z[i, :, 1].sum()).round(3), '| entries', Ne[i].mean(0).round(3), '| s / rms', torch.stack(sc).median(0).values.numpy()[i].mean().round(3))
